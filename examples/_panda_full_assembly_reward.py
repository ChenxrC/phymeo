"""Phase-independent sparse assembly reward on accepted physics-input samples."""

import math

import numpy as np

from _panda_grasp_insert_scene import PAD_NAMES, TIP_Z
from _panda_pickup_loads import PickupLoads
from _panda_pickup_rl_evaluate import _check_motor_model


LOAD_KEYS = ("seat_up_n", "other_board_up_n", "foreign_normal_n", "foreign_abs_up_n",
             "hand_normal_n", "pad_peak_n", "hole_gap_m", "part_noncontact_max_abs")
SEAT, BOARD, LEFT_PAD, RIGHT_PAD, HAND, OTHER = range(1, 7)


class NativeAssemblyLoads:
    """Classify contact partners and sample a native solve at its input pose."""

    def __init__(self, model):
        self.model = model
        part = PickupLoads(model)
        _check_motor_model(model, part)
        self.part_ids, self.body, self.dof = part.part_ids, part.part_body, part.part_dof
        self.weight_n, self.up = part.weight_n, part.up
        self.shoulder = model.geom("part_shoulder").id
        self.walls = {model.geom(f"board_wall_{i}").id for i in range(4)}
        self.pads = {model.geom(n).id: group for n, group in zip(PAD_NAMES, (LEFT_PAD, RIGHT_PAD), strict=True)}
        hand = model.body("right_panda_hand").id
        self.hand_geoms = set()
        for geom, body in enumerate(model.geom_bodyid):
            while body != 0 and body != hand:
                body = model.body_parentid[body]
            if body == hand:
                self.hand_geoms.add(geom)

    def _group(self, a, b):
        if (a in self.part_ids) == (b in self.part_ids):
            return 0, 0
        part, other, sign = (b, a, 1) if b in self.part_ids else (a, b, -1)
        if other in self.walls:
            return (SEAT if part == self.shoulder else BOARD), sign
        return self.pads.get(other, HAND if other in self.hand_geoms else OTHER), sign

    def sample(self, data):
        """Return scalar loads from solved mjData before advancing the input pose."""
        import mujoco as mj

        out = dict.fromkeys(LOAD_KEYS, 0.)
        pad = [0., 0.]
        wrench = np.empty(6)
        for i in range(data.ncon):
            contact = data.contact[i]
            group, sign = self._group(*map(int, contact.geom))
            if group == 0:
                continue
            if group in (SEAT, BOARD):
                out["hole_gap_m"] = np.minimum(out["hole_gap_m"], contact.dist)
            if contact.efc_address < 0:
                continue
            mj.mj_contactForce(self.model, data, i, wrench)
            vertical = sign * (wrench[:3] @ (contact.frame.reshape(3, 3) @ self.up))
            if not np.all(np.isfinite(wrench[:3])) or wrench[0] < 0 or not np.isfinite(vertical):
                raise ValueError("invalid native solved part contact")
            if group == SEAT:
                out["seat_up_n"] += vertical
            elif group == BOARD:
                out["other_board_up_n"] += vertical
            else:
                out["foreign_normal_n"] += wrench[0]
                out["foreign_abs_up_n"] += abs(vertical)
                if group in (LEFT_PAD, RIGHT_PAD, HAND):
                    out["hand_normal_n"] += wrench[0]
                if group in (LEFT_PAD, RIGHT_PAD):
                    pad[group-LEFT_PAD] += wrench[0]
        out["pad_peak_n"] = max(pad)
        dofs = slice(self.dof, self.dof + 6)
        out["part_noncontact_max_abs"] = np.abs(np.r_[
            data.xfrc_applied[self.body], data.qfrc_applied[dofs], data.qfrc_actuator[dofs]]).max()
        return out


class ResidentAssemblyLoads(NativeAssemblyLoads):
    """Read the accepted resident contact solve. All per-world reductions stay on device."""

    def __init__(self, torch, model, bank, device):
        super().__init__(model)
        self.t, self.bank, self.device = torch, bank, device
        self.buffers = None

    def _allocate(self, views):
        t = self.t
        slots = np.asarray(views["slot_ids"])
        worlds, capacity, _ = views["contact_map"].shape
        if slots.ndim != 2 or slots.shape[1] != 4 or slots.dtype.kind not in "iu" or min(len(slots), worlds, capacity) < 1:
            raise ValueError("expected compiled mixed contact slots")
        specs = dict(counts=((worlds, 3), t.int32), contact_map=((worlds, capacity, 3), t.int32),
                     contact_wrench=((worlds, capacity, 6), t.float32),
                     normal_rows=((worlds, len(slots), 32), t.float32))
        for name, (shape, dtype) in specs.items():
            expected = np.int32 if dtype == t.int32 else np.float32
            if tuple(views[name].shape) != shape or np.dtype(views[name].dtype) != np.dtype(expected):
                raise ValueError(f"invalid resident contact field {name}")
        self.buffers = {n: t.empty(shape, device=self.device, dtype=dtype) for n, (shape, dtype) in specs.items()}
        groups, signs = zip(*(self._group(a, b) for _, _, a, b in slots), strict=True)
        self.groups = t.tensor(groups, device=self.device, dtype=t.int32)
        self.signs = t.tensor(signs, device=self.device, dtype=t.float32)
        self.columns = t.arange(capacity, device=self.device, dtype=t.int32)[None]
        self.up_axes = [(i, float(x)) for i, x in enumerate(self.up) if x != 0.]
        # MusaResidentSession exposes only motor controls. Its generalized and
        # body applied-force banks start at zero, and _check_motor_model above
        # proves that none of these controls commands the free pin.
        self.no_external = t.zeros(worlds, device=self.device, dtype=t.float32)

    def read(self):
        views = self.bank.contact_buffers()
        if self.buffers is None:
            self._allocate(views)
        for name, buf in self.buffers.items():
            views[name].copy_to_torch(buf)
        t = self.t
        counts, mapping = self.buffers["counts"], self.buffers["contact_map"]
        rows, wrench = self.buffers["normal_rows"], self.buffers["contact_wrench"]
        detected = self.columns < counts[:, :1]
        slot = mapping[:, :, 0]
        active = detected & (mapping[:, :, 2] > 0)
        invalid = ((counts[:, 0] < 0) | (counts[:, 0] > mapping.shape[1]) | (active.sum(1) != counts[:, 1])
                   | (detected & ((slot < 0) | (slot >= len(self.groups)) | (mapping[:, :, 2] < 0))).any(1))
        slot = slot.long().clamp(0, len(self.groups)-1)
        group = self.groups[slot]
        used = active & (group != 0)
        # The contact frame has row axes, with wrench acting on geom2.
        # The usual vertical-gravity scene needs just one three-column slice.
        axis, coeff = self.up_axes[0]
        up_frame = rows[:, :, 12+axis:21:3] * coeff
        for axis, coeff in self.up_axes[1:]:
            up_frame = up_frame + rows[:, :, 12+axis:21:3] * coeff
        up_contact = t.gather(up_frame, 1, slot.unsqueeze(-1).expand(-1, -1, 3))
        vertical = self.signs[slot] * (up_contact * wrench[:, :, :3]).sum(-1)
        normal = wrench[:, :, 0]
        invalid |= (used & (~t.isfinite(vertical) | ~t.isfinite(normal) | (normal < 0))).any(1)
        seat, board = group == SEAT, group == BOARD
        foreign = used & ~(seat | board)
        gap = t.gather(rows[:, :, 2], 1, slot)
        wall = detected & (seat | board)
        invalid |= (wall & ~t.isfinite(gap)).any(1)
        def total(mask, value):
            return t.where(mask, value, 0.).sum(1)
        out = dict(seat_up_n=total(used & seat, vertical), other_board_up_n=total(used & board, vertical),
                   foreign_normal_n=total(foreign, normal), foreign_abs_up_n=total(foreign, vertical.abs()),
                   hand_normal_n=total(used & (group >= LEFT_PAD) & (group <= HAND), normal),
                   pad_peak_n=t.maximum(total(used & (group == LEFT_PAD), normal),
                                        total(used & (group == RIGHT_PAD), normal)),
                   hole_gap_m=t.where(wall, gap, 0.).amin(1).clamp_max(0.), part_noncontact_max_abs=self.no_external)
        return {key: value.masked_fill(invalid, float("nan")) for key, value in out.items()}


class FullAssemblyReward:
    """Sparse terminal reward for a free shouldered pin in the dual Panda scene.

    Call step once per accepted solve at consecutive episode ticks starting at
    zero. All positions, rotations, q/v, action and applied motor controls must
    belong to that solve's input. The first pose is the *entry* site on the
    working face. The other two are the right-hand and part grasp centers.
    Optional coefficients price the per-second mean squares of normalized
    motor action, 16 actual driven joint velocities and 16 submitted efforts.
    """

    def __init__(self, torch, weight_n, dt, *, action_cost=0., velocity_cost=0., effort_cost=0.):
        self.t, self.weight_n, self.dt = torch, float(weight_n), float(dt)
        self.costs = tuple(float(x) for x in (action_cost, velocity_cost, effort_cost))
        if (not all(math.isfinite(x) and x > 0 for x in (self.weight_n, self.dt))
                or not all(math.isfinite(x) and x >= 0 for x in self.costs)):
            raise ValueError("positive finite weight and timestep and nonnegative finite cost rates required")
        self.intervals_needed = math.ceil(.100 / self.dt - 1e-10)
        self.worlds = 0

    def reset(self, worlds, device):
        if type(worlds) is not int or worlds < 1:
            raise ValueError("expected positive world count")
        t = self.t
        self.worlds, self.device, self.tick = worlds, t.device(device), 0
        self.succeeded = t.zeros(worlds, dtype=t.bool, device=device)
        self.safe = ~self.succeeded
        self.witness = self.succeeded.clone()
        self.hand_contact_seen = self.succeeded.clone()
        self.previous_hold = self.succeeded.clone()
        self.intervals = t.zeros(worlds, dtype=t.int32, device=device)
        self.seat_hand = t.zeros((worlds, 3), dtype=t.float32, device=device)
        self.seat_part = t.zeros_like(self.seat_hand)

    def _input(self, x, shape):
        x = self.t.as_tensor(x, device=self.device, dtype=self.t.float32).detach()
        if tuple(x.shape) != (self.worlds, *shape):
            raise ValueError(f"expected assembly measurement shape {(self.worlds, *shape)}, got {tuple(x.shape)}")
        return x

    def step(self, *, poses, qpos, qvel, action, ctrl, loads, tick):
        if self.worlds == 0 or type(tick) is not int or tick != self.tick:
            raise ValueError("reset before sampling contiguous physics ticks from zero")
        t, weight = self.t, self.weight_n
        (entry, er), (hand, hr), (part, pr) = [(self._input(p, (3,)), self._input(r, (3, 3))) for p, r in poses]
        q, v = self._input(qpos, (23,)), self._input(qvel, (22,))
        act, effort = self._input(action, (16,)), self._input(ctrl, (16,))
        measured = {key: self._input(loads[key], ()) for key in LOAD_KEYS}
        channels = (entry, er, hand, hr, part, pr, q, v, act, effort, *measured.values())
        valid = t.isfinite(t.cat([x.reshape(self.worlds, -1) for x in channels], dim=1)).all(1)
        for key in ("foreign_normal_n", "foreign_abs_up_n", "hand_normal_n", "pad_peak_n"):
            valid = valid & (measured[key] >= 0.)
        self.safe = self.safe & valid & (measured["hole_gap_m"] >= -.0007) & (measured["part_noncontact_max_abs"] == 0)
        tip = part + TIP_Z * pr[:, :, 2]
        local_tip = (er * (tip - entry).unsqueeze(-1)).sum(1)
        depth = local_tip[:, 2]
        lateral = local_tip[:, :2].abs().amax(1)
        cos_tilt = (pr[:, :, 2] * er[:, :, 2]).sum(1)
        geometry = ((depth >= .008) & (depth <= .012) & (lateral <= .0009)
                    & (cos_tilt >= math.cos(math.radians(2.))))
        seated = self.safe & geometry & (measured["seat_up_n"] >= .02 * weight)
        separation = (hand - part).square().sum(1).sqrt()
        # Bind the withdrawal reference on actual shoulder load. During
        # release the shoulder can briefly unload while the pin stays seated.
        # That interrupts the support dwell. Leaving the seating geometry
        # also discards the reference and requires another observed seat.
        self.hand_contact_seen = self.hand_contact_seen | (self.safe & (measured["hand_normal_n"] >= .02 * weight))
        take = seated & self.hand_contact_seen & ~self.witness & (separation <= .020)
        self.seat_hand = t.where(take[:, None], hand, self.seat_hand)
        self.seat_part = t.where(take[:, None], part, self.seat_part)
        self.witness = (self.witness | take) & self.safe & geometry
        initial_distance = (self.seat_hand - self.seat_part).square().sum(1).sqrt()
        separation_gain = separation - initial_distance
        hand_gain = (hand - self.seat_part).square().sum(1).sqrt() - initial_distance
        withdrawn = self.witness & (separation_gain >= .040) & (hand_gain >= .040)
        released = ((q[:, 14:16].amin(1) > .01202) & (measured["pad_peak_n"] <= .02 * weight)
                    & (measured["hand_normal_n"] <= .02 * weight)
                    & (measured["foreign_normal_n"] <= .05 * weight)
                    & (measured["foreign_abs_up_n"] <= .05 * weight))
        bearing = ((measured["seat_up_n"] >= .80 * weight) & (measured["other_board_up_n"].abs() <= .05 * weight))
        speed = v[:, 16:19].square().sum(1).sqrt()
        hold = withdrawn & released & bearing & (speed <= .008)
        self.intervals = t.where(hold & self.previous_hold, self.intervals + 1, 0)
        self.previous_hold = hold
        was_done = self.succeeded
        new_success = hold & (self.intervals >= self.intervals_needed) & ~was_done
        self.succeeded = self.succeeded | new_success
        reward = new_success.to(q.dtype)
        for coeff, sample in zip(self.costs, (act, v[:, :16], effort), strict=True):
            if coeff:
                reward = reward - t.where(~was_done & valid, self.dt * coeff * sample.square().mean(1), 0.)
        self.tick += 1
        return reward, dict(new_success=new_success, success=self.succeeded, safe=self.safe, valid=valid,
                            seated=seated, seat_witness=self.witness, hand_contact_seen=self.hand_contact_seen,
                            released=released, withdrawn=withdrawn,
                            board_bearing=bearing, holding=hold, dwell_s=self.intervals.to(q.dtype) * self.dt,
                            depth_m=depth, lateral_m=lateral, tilt_rad=cos_tilt.clamp(-1., 1.).acos(),
                            separation_gain_m=separation_gain, hand_gain_m=hand_gain, part_speed_m_s=speed)
