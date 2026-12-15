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
        finger_min = q[:, 14:16].amin(1)
        opened = finger_min > .01202
        pad_unloaded = measured["pad_peak_n"] <= .02 * weight
        hand_unloaded = measured["hand_normal_n"] <= .02 * weight
        foreign_normal_clear = measured["foreign_normal_n"] <= .05 * weight
        released = (opened & pad_unloaded & hand_unloaded & foreign_normal_clear
                    & (measured["foreign_abs_up_n"] <= .05 * weight))
        shoulder_bearing = measured["seat_up_n"] >= .80 * weight
        bearing = shoulder_bearing & (measured["other_board_up_n"].abs() <= .05 * weight)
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
                            opened=opened, finger_min_m=finger_min, pad_unloaded=pad_unloaded,
                            hand_unloaded=hand_unloaded, foreign_normal_clear=foreign_normal_clear,
                            released=released, withdrawn=withdrawn,
                            shoulder_bearing=shoulder_bearing,
                            board_bearing=bearing, holding=hold, dwell_s=self.intervals.to(q.dtype) * self.dt,
                            depth_m=depth, lateral_m=lateral, tilt_rad=cos_tilt.clamp(-1., 1.).acos(),
                            separation_gain_m=separation_gain, hand_gain_m=hand_gain, part_speed_m_s=speed)


class ReleaseDiagnostics:
    """Ordered same-solve milestones at accepted input ticks. Retain O(worlds) device state."""

    gates = ("hand_contact_seen", "seat_witness", "opened", "pad_unloaded", "hand_unloaded", "foreign_normal_clear",
             "released", "withdrawn_from_pin", "withdrawn", "shoulder_bearing", "board_bearing", "holding",
             "bearing_dwell_started", "success")

    def __init__(self, torch, worlds, device):
        self.t = torch
        # The final two columns retain the timing of withdrawal and shoulder
        # support even if either occurred before the preceding release gate.
        self.first = torch.full((worlds, len(self.gates)+2), -1, dtype=torch.int32, device=device)
        self.max_dwell = torch.zeros(worlds, device=device, dtype=torch.float32)

    def observe(self, active, info, tick):
        # Every gate from "opened" onwards requires the earlier gates of this
        # same seat witness at this input. A lost witness cannot join two attempts.
        opened = info["seat_witness"] & info["opened"]
        pad = opened & info["pad_unloaded"]
        hand = pad & info["hand_unloaded"]
        normal = hand & info["foreign_normal_clear"]
        released = info["seat_witness"] & info["released"]
        from_pin = released & (info["separation_gain_m"] >= .040)
        withdrawn = released & info["withdrawn"]
        shoulder = withdrawn & info["shoulder_bearing"]
        bearing = withdrawn & info["board_bearing"]
        gates = self.t.stack((info["hand_contact_seen"], info["seat_witness"], opened, pad, hand, normal, released,
                              from_pin, withdrawn, shoulder, bearing, info["holding"], info["dwell_s"] > 0.,
                              info["success"], info["withdrawn"], info["seat_witness"] & info["board_bearing"]), dim=1)
        self.first = self.t.where((self.first < 0) & active[:, None] & gates, tick, self.first)
        self.max_dwell = self.t.maximum(self.max_dwell, self.t.where(active, info["dwell_s"], 0.))

    def report(self, batch, outcomes, *, include_worlds):
        observations = self.first.cpu().numpy()
        first, unconstrained = observations[:, :len(self.gates)], observations[:, len(self.gates):]
        dwell = self.max_dwell.cpu().numpy()
        passed = first >= 0
        if not np.array_equal(passed[:, -1], [outcome is True for outcome in outcomes]):
            raise RuntimeError("accepted release diagnostics disagree with measured terminal successes")

        def summary(indices):
            missing = {}
            for i in indices:
                if outcomes[i] is False:
                    gate = self.gates[int(np.flatnonzero(~passed[i])[0])]
                    missing[gate] = missing.get(gate, 0) + 1
            ordered = dict(sorted(missing.items(), key=lambda pair: -pair[1]))
            return dict(attempts=len(indices), numerical_interruptions=sum(outcomes[i] is None for i in indices),
                        worlds_ever=dict(zip(self.gates, passed[indices].sum(0).tolist(), strict=True)),
                        first_missing_completed_failures=ordered,
                        max_bearing_dwell_s=float(dwell[indices].max()))

        groups = {}
        for i, row in enumerate(batch.rows):
            groups.setdefault(row.stage, []).append(i)
        result = summary(list(range(len(batch.rows))))
        release_tick = first[:, self.gates.index("released")]
        withdrawal_tick = first[:, self.gates.index("withdrawn")]
        def before(first_event, other):
            return int(((first_event >= 0) & ((other < 0) | (first_event < other))).sum())

        result.update(gates=list(self.gates), basis="coincident gates on accepted inputs; first ticks are zero-based",
                      first_missing_definition="Earliest ordered milestone never observed in a completed non-success.",
                      bearing_dwell_started_definition="Hold passed at both ends of at least one physics interval.",
                      withdrawn_before_first_release=before(unconstrained[:, 0], release_tick),
                      board_bearing_before_first_released_withdrawal=before(unconstrained[:, 1], withdrawal_tick),
                      by_start={stage: summary(ids) for stage, ids in groups.items()})
        result["first_tick_p10_p50_p90"] = {}
        for j, key in enumerate(self.gates):
            ticks = first[passed[:, j], j]
            result["first_tick_p10_p50_p90"][key] = (np.quantile(ticks, [.1, .5, .9], method="nearest").tolist()
                                                     if ticks.size else None)
        if include_worlds:
            result["worlds"] = [dict(world=i, episode_id=batch.episode_ids[i], state_id=row.state_id, stage=row.stage,
                                     outcome=outcomes[i], first_ticks=first[i].tolist(), max_bearing_dwell_s=float(dwell[i]),
                                     first_witnessed_withdrawn_tick=int(unconstrained[i, 0]),
                                     first_witnessed_board_bearing_tick=int(unconstrained[i, 1]))
                                for i, row in enumerate(batch.rows)]
        return result


class ReleaseProgress:
    """Bounded auxiliary return for a loaded, stationary seat at the end of training.

    Bind one physical seat per episode. Pay improvements above the world's best
    score, revoke its credit on loss of geometry, safety, or reference pose, and
    never rearm. The original terminal award and success gates are independent.
    """

    contract = dict(finger_gain_m=.006, pose_drift_m=.002, rotation_drift_deg=2., pin_speed_m_s=.008,
                    pin_angular_speed_rad_s=.50, board_speed_m_s=.015, board_angular_speed_rad_s=.35,
                    opening_reward=.08, unloading_reward=.08, withdrawal_reward=.10, dwell_reward=.04)

    def __init__(self, torch, worlds, device, weight_n, dt):
        self.t, self.weight, self.dt = torch, weight_n, dt
        self.credit = torch.zeros(worlds, dtype=torch.float32, device=device)
        self.bound = torch.zeros_like(self.credit, dtype=torch.bool)
        self.revoked = self.bound.clone()
        self.reference = torch.zeros((worlds, 24), dtype=torch.float32, device=device)
        self.finger0, self.hand_load0 = self.credit.clone(), self.credit.clone()
        self.hand_distance0 = self.credit.clone()
        self.previous_board = None

    def observe(self, active, info, poses, loads, qvel):
        t, cfg = self.t, self.contract
        (entry, er), (hand, _), (part, pr) = poses
        n = len(entry)
        pose = t.cat((entry, part, er.reshape(n, 9), pr.reshape(n, 9)), dim=1)
        slow = ((info["part_speed_m_s"] <= cfg["pin_speed_m_s"])
                & (qvel[:, 19:22].square().sum(1) <= cfg["pin_angular_speed_rad_s"]**2))
        board = t.cat((entry, er.reshape(n, 9)), 1)
        if self.previous_board is not None:
            delta = board - self.previous_board
            # Squared Frobenius distance on SO(3) is 8*sin(angle/2)^2.
            slow = (slow & (delta[:, :3].square().sum(1) <= (cfg["board_speed_m_s"]*self.dt)**2)
                    & (delta[:, 3:].square().sum(1) <= 8.*math.sin(.5*cfg["board_angular_speed_rad_s"]*self.dt)**2))
        self.previous_board = board
        real_grip = (loads["pad_peak_n"] >= .02*self.weight) & (loads["hand_normal_n"] >= .02*self.weight)
        separation = (hand-part).square().sum(1).sqrt()
        bind = active & ~self.bound & info["seat_witness"] & info["seated"] & slow & real_grip & (separation <= .020)
        self.reference = t.where(bind[:, None], pose, self.reference)
        self.finger0 = t.where(bind, info["finger_min_m"], self.finger0)
        self.hand_load0 = t.where(bind, loads["hand_normal_n"], self.hand_load0)
        self.hand_distance0 = t.where(bind, separation, self.hand_distance0)
        self.bound |= bind
        translation = (pose[:, :6] - self.reference[:, :6]).reshape(n, 2, 3)
        rotation_trace = (pose[:, 6:]*self.reference[:, 6:]).reshape(n, 2, 9).sum(2)
        near = ((translation.square().sum(2).amax(1) <= cfg["pose_drift_m"]**2)
                & (rotation_trace.amin(1) >= 1.+2.*math.cos(math.radians(cfg["rotation_drift_deg"]))))
        self.revoked |= active & self.bound & (~info["seat_witness"] | ~info["safe"] | ~near)
        eligible = active & self.bound & ~self.revoked & info["seated"] & slow
        opening = ((info["finger_min_m"]-self.finger0)/cfg["finger_gain_m"]).clamp(0., 1.)
        # Unloading and withdrawal need a released hand and independently loaded seat.
        unload = (1.-loads["hand_normal_n"]/self.hand_load0.clamp_min(.02*self.weight)).clamp(0., 1.)
        anchor_distance = (hand-self.reference[:, 3:6]).square().sum(1).sqrt()
        withdraw = ((t.minimum(anchor_distance, separation)-self.hand_distance0)/.040).clamp(0., 1.)
        supported_release = info["released"] & info["board_bearing"]
        score = (cfg["opening_reward"]*opening
                 + cfg["unloading_reward"]*t.where(supported_release, opening*unload, 0.)
                 + cfg["withdrawal_reward"]*t.where(supported_release, withdraw, 0.)
                 + cfg["dwell_reward"]*(info["dwell_s"]/.100).clamp(0., 1.))
        new_credit = t.maximum(self.credit, t.where(eligible, score, 0.))
        new_credit = t.where(self.revoked, 0., new_credit)
        increment = new_credit - self.credit
        self.credit = new_credit
        return increment
