"""Sparse-goal rollouts for the engaged two-axis screw on one resident S4000.

The 85 measured features have screw-task semantics. The network and masked
PPO update are shared with full assembly. Only target attainment pays reward.
"""
import math
from collections import Counter

import mujoco as mj
import numpy as np
import torch
from _panda_multiturn_scene import (
    ANGLE,
    DEPTH,
    PAD_NAMES,
    _motor_indices,
    passive_thread_forces,
    servo_parameters,
)
from _panda_pickup_rl_actor import _rotvec
from _panda_ppo_reach import _mm, _mv, _pose
from _panda_thread_guide import LEAD_M_PER_RAD, PITCH_M_PER_TURN

from phymeo.backends.mujoco_runtime import MuJoCoInitialState, MuJoCoRuntime

SCHEMA = "dual-panda-engaged-screw-sparse-ppo-v1"
GOAL_RAD = 2.*math.tau
GOAL_M = 2.*PITCH_M_PER_TURN
DT = .002
CRITERIA = dict(target_rad=GOAL_RAD, target_depth_m=GOAL_M, angle_tolerance_turns=.025,
                depth_tolerance_m=.00015, minimum_initial_remaining_turns=.11, dwell_s=.100,
                max_dwell_turn_rate_s=.10, max_dwell_depth_rate_m_s=.0005,
                safety_slide_range_slack_m=.001)


class ScrewFrames:
    """Product of exponentials compiled once at qpos0 for both native seven-hinge TCPs."""
    def __init__(self, model, device):
        m = model
        if (m.nq, m.nv, m.nu) != (18, 18, 16):
            raise ValueError("expected sixteen motor coordinates and two passive screw coordinates")
        qa, va = _motor_indices(m)
        self.aq, self.av = int(m.joint(ANGLE).qposadr[0]), int(m.joint(ANGLE).dofadr[0])
        self.zq, self.zv = int(m.joint(DEPTH).qposadr[0]), int(m.joint(DEPTH).dofadr[0])
        if sorted([*va, self.av, self.zv]) != list(range(m.nv)):
            raise ValueError("passive screw coordinates must have no transmitted actuator")
        self.qa, self.va = [torch.tensor(x, device=device, dtype=torch.long) for x in (qa, va)]
        d = mj.MjData(m)
        mj.mj_kinematics(m, d)
        ids = [m.site(n).id for n in ("assembly_entry", "right_grasp_center", "part_grasp_center")]
        entry, hand, part = [_pose(d, s) for s in ids]
        g = np.zeros((2, 7, 4, 4))
        for arm, side in enumerate(("left", "right")):
            joints = [m.joint(f"{side}_panda_joint{j}").id for j in range(1, 8)]
            chain = []
            body = int(m.site_bodyid[ids[arm]])
            while body:
                first, count = int(m.body_jntadr[body]), int(m.body_jntnum[body])
                chain.extend(reversed(range(first, first+count)))
                body = int(m.body_parentid[body])
            if chain[::-1] != joints or np.any(m.jnt_type[joints] != mj.mjtJoint.mjJNT_HINGE):
                raise ValueError("unexpected native screw TCP joint ancestry")
            for j, jid in enumerate(joints):
                x, y, z = d.xaxis[jid]
                skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
                g[arm, j, :3, :3] = skew
                g[arm, j, :3, 3] = -skew @ d.xanchor[jid]
        angle, slide = m.joint(ANGLE).id, m.joint(DEPTH).id
        if (m.jnt_type[angle] != mj.mjtJoint.mjJNT_HINGE or m.jnt_type[slide] != mj.mjtJoint.mjJNT_SLIDE
                or m.site_bodyid[ids[2]] != m.jnt_bodyid[angle]
                or m.body_parentid[m.jnt_bodyid[angle]] != m.jnt_bodyid[slide]
                or m.body_parentid[m.jnt_bodyid[slide]] != m.site_bodyid[ids[0]]
                or not np.allclose(d.xaxis[[angle, slide]], entry[:3, 2], atol=1e-9)):
            raise ValueError("expected board +Z screw slide and hinge with the grasp site rigidly on the screw")
        def f(x):
            return torch.as_tensor(x, dtype=torch.float32, device=device)
        self.g, self.g2, self.eye = f(g), f(g @ g), f(np.eye(4))
        self.home, self.reference = f(np.stack((entry, hand))), f(m.qpos0[qa[:14]].reshape(2, 7))
        local = np.linalg.solve(entry, part)
        self.pivot = f(entry[:3, :3].T @ (d.xanchor[angle]-entry[:3, 3]))
        self.part_p, self.part_r = f(local[:3, 3]), f(local[:3, :3])
        self.angle_ref, self.slide_ref = float(m.qpos0[self.aq]), float(m.qpos0[self.zq])

    def read(self, q):
        a = (q[:, self.qa[:14]].reshape(-1, 2, 7)-self.reference)[..., None, None]
        transforms = self.eye+a.sin()*self.g+(1.-a.cos())*self.g2
        chain = torch.cat((transforms, self.home.expand(len(q), -1, -1, -1).unsqueeze(2)), 2)
        for _ in range(3):
            chain = _mm(chain[:, :, ::2], chain[:, :, 1::2])
        entry, hand = chain[:, 0, 0], chain[:, 1, 0]
        angle = q[:, self.aq]-self.angle_ref
        c, s = angle.cos(), angle.sin()
        zero, one = torch.zeros_like(c), torch.ones_like(c)
        rz = torch.stack((c,-s,zero,s,c,zero,zero,zero,one), -1).reshape(-1, 3, 3)
        ep, er = entry[:, :3, 3], entry[:, :3, :3]
        hp, hr = hand[:, :3, 3], hand[:, :3, :3]
        p_local = self.pivot+_mv(rz, self.part_p-self.pivot)
        p_local[:, 2] += q[:, self.zq]-self.slide_ref
        pp = ep+_mv(er, p_local)
        pr = _mm(er, _mm(rz, self.part_r))
        return (ep, er), (hp, hr), (pp, pr)


def screw_observation(qm, vm, target, angle, slide, spin, travel, poses, loads, moments, valid,
                      *, previous_relative=None, elapsed=None):
    """85 features. Loads/moments are from the preceding accepted input; reset validity is zero."""
    (ep, er), (hp, hr), (pp, pr) = poses
    ht, et = hr.transpose(-1,-2), er.transpose(-1,-2)
    local, rot = _mv(ht, pp-hp), _mm(ht, pr)
    err = target-qm
    scalar = torch.stack((angle/GOAL_RAD, angle.sin(), angle.cos(), slide/GOAL_M,
                          spin/4., travel/.01, (GOAL_RAD-angle)/math.tau,
                          (slide-angle*LEAD_M_PER_RAD)/.00015), 1)
    derivative = qm.new_zeros((len(qm), 6))
    if previous_relative is not None:
        p0, r0 = previous_relative
        derivative = torch.cat(((local-p0)/(.3*elapsed),
                                _rotvec(torch, _mm(rot, r0.transpose(-1,-2)))/(2.*elapsed)), 1)
    obs = torch.cat((qm[:, :14]/math.pi, qm[:, 14:]/.035, vm[:, :14]/2., vm[:, 14:]/.2,
                     err[:, :14]/.5, err[:, 14:]/.035, scalar, torch.tanh(loads/8.),
                     torch.tanh(moments/.10), valid[:, None].to(qm.dtype),
                     local/.1, rot[:, :, :2].reshape(-1, 6), _mv(et, hp-ep)/.1,
                     _mm(et, hr)[:, :, :2].reshape(-1, 6), derivative), 1)
    return obs, (local, rot)


def motor_targets(qm, previous, action, limits):
    arm = previous[:, :14]+.02*action[:, :14]
    arm[:, 13] = qm[:, 13]+.16*action[:, 13]
    return torch.cat((arm, .0175*(1.+action[:, 14:])), 1).clamp(limits[:, 0], limits[:, 1])


class ScrewCompletion:
    """One binary terminal award and a native slide-travel safety bound, independent of contact mode."""
    def __init__(self, start_angle, slide_range, dt=DT):
        self.start = start_angle.clone()
        self.eligible = (GOAL_RAD-start_angle)/math.tau >= CRITERIA["minimum_initial_remaining_turns"]-1e-6
        self.lo, self.hi = map(float, slide_range)
        self.dwell = torch.zeros_like(start_angle, dtype=torch.int32)
        self.won = torch.zeros_like(self.eligible)
        self.dt = dt

    def step(self, a0, z0, a1, z1, active):
        tol = CRITERIA["angle_tolerance_turns"]*math.tau
        ztol = CRITERIA["depth_tolerance_m"]
        slack = CRITERIA["safety_slide_range_slack_m"]
        safe = (z0 >= self.lo-slack) & (z0 <= self.hi+slack) & (z1 >= self.lo-slack) & (z1 <= self.hi+slack)
        held = ((a0-GOAL_RAD).abs() <= tol) & ((a1-GOAL_RAD).abs() <= tol)
        held &= ((z0-GOAL_M).abs() <= ztol) & ((z1-GOAL_M).abs() <= ztol)
        held &= (a1-a0).abs() <= math.tau*self.dt*CRITERIA["max_dwell_turn_rate_s"]
        held &= (z1-z0).abs() <= self.dt*CRITERIA["max_dwell_depth_rate_m_s"]
        self.dwell = torch.where(active & held & safe, self.dwell+1, 0)
        new = active & self.eligible & ~self.won & (self.dwell >= math.ceil(CRITERIA["dwell_s"]/self.dt-1e-9))
        self.won |= new
        return new, active & ~safe


class ScrewLoads:
    def __init__(self, model, device):
        self.device = device
        self.handle = model.geom("part_handle").id
        self.pads = [model.geom(n).id for n in PAD_NAMES]
        self.buffers = {}

    def read(self, bank, entry):
        views = bank.contact_buffers()
        if not self.buffers:
            slots = np.asarray(views["slot_ids"])
            if slots.ndim != 2 or slots.shape[1] != 4 or not len(slots):
                raise RuntimeError("missing native contact slot metadata")
            pairs = slots[:, 2:]
            groups, signs = np.zeros(len(slots), int), np.zeros(len(slots))
            for i, pad in enumerate(self.pads, start=1):
                left = (pairs[:, 0] == self.handle) & (pairs[:, 1] == pad)
                right = (pairs[:, 1] == self.handle) & (pairs[:, 0] == pad)
                if not np.any(left | right):
                    raise ValueError("handle and each pad must have native contact slots")
                groups[left | right], signs[left], signs[right] = i, -1., 1.
            self.group = torch.tensor(groups, device=self.device, dtype=torch.int32)
            self.sign = torch.tensor(signs, device=self.device, dtype=torch.float32)
            for k in ("counts", "contact_map", "contact_wrench", "normal_rows"):
                dtype = torch.int32 if k in ("counts", "contact_map") else torch.float32
                self.buffers[k] = torch.empty(views[k].shape, device=self.device, dtype=dtype)
            self.columns = torch.arange(views["contact_map"].shape[1], device=self.device)[None, :]
        for k, destination in self.buffers.items():
            views[k].copy_to_torch(destination)
        buf = self.buffers
        maps, counts, wrench = buf["contact_map"], buf["counts"], buf["contact_wrench"]
        slot = maps[:, :, 0].long()
        seen = self.columns < counts[:, :1]
        active = seen & (maps[:, :, 2] > 0)
        valid = ((counts[:, 0] >= 0) & (counts[:, 0] <= maps.shape[1]) & (active.sum(1) == counts[:, 1])
                 & ~(seen & ((slot < 0) | (slot >= len(self.group)) | (maps[:, :, 2] < 0))).any(1))
        slot = slot.clamp(0, len(self.group)-1)
        group, sign = self.group[slot], self.sign[slot]
        geom = torch.gather(buf["normal_rows"][:, :, 9:21], 1, slot[:, :, None].expand(-1,-1,12))
        point, frame = geom[:, :, :3], geom[:, :, 3:].reshape(*slot.shape, 3, 3)
        origin, er = entry
        ft = frame.transpose(-1,-2)
        force = _mv(ft, wrench[:, :, :3])
        moment = _mv(ft, wrench[:, :, 3:])+torch.cross(point-origin[:, None], force, dim=-1)
        axial = sign*(moment*er[:, None, :, 2]).sum(-1)
        n = wrench[:, :, 0]
        used = active & (group != 0)
        valid &= ~(used & ((n < 0) | ~torch.isfinite(n) | ~torch.isfinite(axial))).any(1)
        def sums(x):
            return torch.stack([torch.where(used & (group == i), x, 0.).sum(1) for i in (1, 2)], 1)
        return sums(n), sums(axial), valid


@torch.no_grad()
def rollout(compiled, batch, policy, *, decisions, repeat, cache, training, action_cost=0.,
            evaluation_control="policy"):
    """Return contiguous AssemblyActorCritic PPO records, tri-state outcomes and a physical report."""
    m = compiled.mj_model
    device = next(policy.parameters()).device
    if (device.type != "musa" or m.opt.timestep != DT or type(decisions) is not int or type(repeat) is not int
            or min(decisions, repeat) < 1 or not math.isfinite(action_cost) or action_cost < 0 or not len(batch.rows)):
        raise ValueError("expected a nonempty screw batch, MUSA policy, native 2 ms step and nonnegative action cost")
    if evaluation_control not in ("policy", "zero_action", "hold_reset") or (training and evaluation_control != "policy"):
        raise ValueError("fixed-command controls are evaluation-only")
    if training and getattr(batch, "split", "train") != "train":
        raise ValueError("screw SGD requires training reset rows")
    frames = ScrewFrames(m, device)
    starts = {}
    initial = {}
    for w, row in enumerate(batch.rows):
        # Repeated SGS selections can share the immutable reset declaration.
        if row.state_id not in starts:
            if (not np.isclose(getattr(row, "goal_angle_rad", GOAL_RAD), GOAL_RAD, atol=1e-8, rtol=0.)
                    or not np.isclose(getattr(row, "goal_slide_m", GOAL_M), GOAL_M, atol=1e-9, rtol=0.)):
                raise ValueError("reset bank has a different absolute screw goal")
            starts[row.state_id] = MuJoCoInitialState(row.qpos, row.qvel)
        initial[w] = starts[row.state_id]
    keys = tuple(initial)
    print(f"initializing resident screw physics: worlds={len(keys)} unique_resets={len(starts)} "
          f"decisions={decisions} repeat={repeat} device={device}", flush=True)
    with MuJoCoRuntime(compiled, mode="musa", world_keys=keys, initial_states=initial, cache_root=cache,
                       contact_capacity=64, constraint_capacity=256) as rt, rt.musa_resident() as bank:
        buffers = bank.reset()
        meta = bank.report()
        if "S4000" not in meta["device_name"] or meta["device_index"] != device.index or bank.world_keys != keys:
            raise RuntimeError("unexpected resident MUSA device or reordered world keys")
        return _collect(m, bank, buffers, batch, policy, frames, ScrewLoads(m, device),
                        decisions, repeat, training, action_cost, evaluation_control)


def _collect(m, bank, buffers, batch, policy, frames, reader, decisions, repeat, training, action_cost,
             evaluation_control="policy"):
    device = next(policy.parameters()).device
    rows, worlds = batch.rows, len(batch.rows)
    def tensor(value):
        return torch.as_tensor(np.asarray(value), device=device, dtype=torch.float32)
    target = tensor([r.target for r in rows])
    limits = tensor(m.jnt_range[m.actuator_trnid[:, 0]])
    kp, kd, effort_limits = (tensor(x) for x in servo_parameters(m))
    q, v = [torch.empty(buffers[k].shape, device=device, dtype=torch.float32) for k in ("qpos", "qvel")]
    bias, force = torch.zeros_like(v), torch.zeros((worlds, m.nv), device=device, dtype=q.dtype)
    oq, ov = torch.empty_like(q), torch.empty_like(v)
    buffers["qpos"].copy_to_torch(q)
    buffers["qvel"].copy_to_torch(v)
    bias[:, frames.va] = tensor([r.bias for r in rows])
    if (not torch.equal(q[:, :m.nq], tensor([r.qpos for r in rows]))
            or not torch.equal(v[:, :m.nv], tensor([r.qvel for r in rows]))
            or not torch.isfinite(target).all().item() or not torch.isfinite(bias).all().item()
            or ((target < limits[:, 0]) | (target > limits[:, 1])).any().item()):
        raise ValueError("resident reset or initial servo data disagree with the physical bank")
    s = ScrewCompletion(q[:, frames.aq], m.joint(DEPTH).range)
    start_z = q[:, frames.zq].clone()
    loads = q.new_zeros((worlds, 2))
    moments, work = torch.zeros_like(loads), torch.zeros_like(loads)
    peak_load = torch.zeros_like(loads)
    net_high = s.start.clone()
    has_load = torch.zeros(worlds, device=device, dtype=torch.bool)
    alive = ~has_load
    bad_tick = torch.full((worlds,), -1, device=device, dtype=torch.int32)
    terminal_tick = torch.full_like(bad_tick, -1)
    decisions_count, loaded_ticks = torch.zeros_like(bad_tick), torch.zeros_like(bad_tick)
    returns = torch.zeros_like(s.start)
    poses = frames.read(q)
    def observe(previous=None):
        return screw_observation(q[:, frames.qa], v[:, frames.va], target, q[:, frames.aq], q[:, frames.zq],
                                 v[:, frames.av], v[:, frames.zv], poses, loads, moments, has_load,
                                 previous_relative=previous, elapsed=repeat*DT)
    obs, relative = observe()
    records, failures = {}, {}
    accepted_count = np.zeros(worlds, np.int32)
    submitted = observed = 0
    begin = bank.report()
    for decision in range(decisions):
        active = alive
        dropped = torch.zeros_like(alive)
        if evaluation_control == "policy":
            action, raw, logp, value = policy.sample(obs, deterministic=not training)
        else:
            action = torch.zeros_like(target)
        if evaluation_control != "hold_reset":
            target = torch.where(active[:, None], motor_targets(q[:, frames.qa], target, action, limits), target)
        amount = torch.zeros_like(returns)
        cost = action.square().mean(1)*(action_cost*DT)
        for j in range(repeat):
            tick = decision*repeat+j
            a0, z0 = q[:, frames.aq], q[:, frames.zq]
            torque, axial = passive_thread_forces(a0, z0, v[:, frames.av], v[:, frames.zv])
            force[:, frames.av] = torch.where(alive, torque, 0.)
            force[:, frames.zv] = torch.where(alive, axial, 0.)
            pd = kp*(target-q[:, frames.qa])-kd*v[:, frames.va]+bias[:, frames.va]
            buffers["ctrl"].copy_from_torch(torch.where(alive[:, None], pd.clamp(*effort_limits.T), 0.))
            buffers, codes = bank.step_masked(alive, qfrc_applied=force)
            submitted += 1
            accepted = codes == 0
            rejected = (codes == 5) | (codes == 7)
            if codes.shape != (worlds,) or not (accepted | rejected | (codes == -1)).all():
                raise RuntimeError(f"unknown resident code at screw input {tick}")
            accepted_count += accepted
            if rejected.any():
                for w in np.flatnonzero(rejected):
                    if int(w) in failures:
                        raise RuntimeError("physically retired screw world was attempted again")
                    failures[int(w)] = dict(world=int(w), state_id=rows[w].state_id, input_tick=tick,
                                            decision=decision, substep=j, code=int(codes[w]))
                mask = torch.as_tensor(rejected, device=device)
                alive = alive & ~mask
                dropped |= mask
            if not accepted.any():
                if alive.any().item():
                    raise RuntimeError("resident skipped an active world")
                break
            observed += 1
            loads, moments, valid = reader.read(bank, poses[0])
            buffers["qpos"].copy_to_torch(oq)
            buffers["qvel"].copy_to_torch(ov)
            buffers["entry_bias"].copy_to_torch(bias)
            valid &= torch.isfinite(oq).all(1) & torch.isfinite(ov).all(1) & torch.isfinite(bias).all(1)
            bad = alive & ~valid
            bad_tick = torch.where(bad, tick, bad_tick)
            dropped |= bad
            alive = alive & valid
            a1, z1 = oq[:, frames.aq], oq[:, frames.zq]
            new, unsafe = s.step(a0, z0, a1, z1, alive)
            amount += torch.where(alive, new.to(q.dtype)-cost, 0.)
            bilateral = alive & (loads > 1e-4).all(1)
            advance = (a1-net_high).clamp_min(0.)
            net_high = torch.where(alive, torch.maximum(net_high, a1), net_high)
            work += torch.where(bilateral[:, None], advance[:, None]*moments, 0.)
            peak_load = torch.where(alive[:, None], torch.maximum(peak_load, loads), peak_load)
            loaded_ticks += bilateral.to(loaded_ticks.dtype)
            has_load = alive
            terminal_tick = torch.where(new | unsafe, tick, terminal_tick)
            alive = alive & ~(new | unsafe)
            q, oq, v, ov = oq, q, ov, v
            poses = frames.read(q)
        # Numerical failure anywhere in the repeat discards that incomplete
        # action and cuts the preceding record at its already observed successor.
        active = active & ~dropped
        amount = torch.where(active, amount, 0.)
        if training and decision:
            records["truncated"][decision-1] |= dropped & records["active"][decision-1]
        decisions_count += active.to(decisions_count.dtype)
        returns += amount
        next_obs, relative = observe(relative)
        next_obs = torch.where(alive[:, None], next_obs, 0.)
        if training:
            values = dict(obs=obs, raw=raw, logp=logp, value=value, reward=amount, active=active,
                          terminated=active & ~alive, truncated=alive & (decision == decisions-1),
                          next_value=torch.where(alive, policy.value(next_obs), 0.))
            if not records:
                records = {k: x.new_empty((decisions, *x.shape)) for k, x in values.items()}
            for k, x in values.items():
                records[k][decision].copy_(x)
        obs = next_obs
        if (decision+1) % 64 == 0:
            print(f"screw decision {decision+1}/{decisions} worlds={worlds} active={int(alive.sum().item())} "
                  f"accepted_world_steps={int(accepted_count.sum())} successes={int(s.won.sum().item())} "
                  f"device={device}", flush=True)
        if not alive.any().item():
            break
    end = bank.report()
    stats = ("resident_steps", "accepted_world_steps", "masked_steps", "isolated_world_steps",
             "inactive_world_steps", "failed_batches", "resident_resets", "qfrc_applied_submissions",
             "status_downloaded_bytes", "explicit_readback_bytes", "uploaded_bytes", "downloaded_bytes",
             "torch_to_tyx_bytes", "tyx_to_torch_bytes", "tyx_to_tyx_bytes", "device_to_device_bytes",
             "launched_kernels", "completed_kernels")
    transport = {k: int(end[k]-begin[k]) for k in stats}
    num_accepted = int(accepted_count.sum())
    expected = dict(resident_steps=submitted, masked_steps=submitted, accepted_world_steps=num_accepted,
                    qfrc_applied_submissions=submitted, isolated_world_steps=len(failures),
                    inactive_world_steps=submitted*worlds-num_accepted-len(failures),
                    explicit_readback_bytes=0, failed_batches=0, resident_resets=0, uploaded_bytes=0,
                    status_downloaded_bytes=4*submitted*worlds, downloaded_bytes=4*submitted*worlds,
                    torch_to_tyx_bytes=4*submitted*worlds*(m.nu+m.nv+1),
                    tyx_to_torch_bytes=observed*sum(x.numel()*x.element_size()
                                                  for x in (q, v, bias, *reader.buffers.values())))
    for key, wanted in expected.items():
        if transport[key] != wanted:
            raise RuntimeError(f"screw resident {key} differs: {transport[key]} vs {wanted}")
    if (transport["launched_kernels"] != transport["completed_kernels"] or not transport["completed_kernels"]
            or transport["device_to_device_bytes"] != sum(transport[k] for k in
                    ("torch_to_tyx_bytes", "tyx_to_torch_bytes", "tyx_to_tyx_bytes"))):
        raise RuntimeError("screw resident D2D or kernel completion mismatch")

    last = terminal_tick.cpu().numpy()
    expected_steps = np.where(last >= 0, last+1, decisions*repeat)
    expected_decisions = (expected_steps+repeat-1)//repeat
    outcomes = s.won.cpu().tolist()
    for w, tick in enumerate(bad_tick.cpu().tolist()):
        if tick >= 0:
            failures[w] = dict(world=w, state_id=rows[w].state_id, input_tick=tick, decision=tick//repeat,
                               substep=tick%repeat, code="invalid_accepted_measurement")
    for w, event in failures.items():
        tick = event["input_tick"]
        if hasattr(batch, "episode_ids"):
            event["episode_id"] = batch.episode_ids[w]
        expected_steps[w] = tick+int(event["code"] == "invalid_accepted_measurement")
        expected_decisions[w] = tick//repeat
        outcomes[w] = None
    if (not np.array_equal(expected_steps, accepted_count)
            or not np.array_equal(expected_decisions, decisions_count.cpu().numpy())):
        raise RuntimeError("screw physical prefixes or PPO sample counts disagree")
    stages = [getattr(r, "stage", "engaged") for r in rows]
    completed = np.array([x is not None for x in outcomes])
    kept = torch.as_tensor(completed, device=device)
    successes, n = outcomes.count(True), int(completed.sum())
    by_start = {}
    for stage in dict.fromkeys(stages):
        ids = [i for i, st in enumerate(stages) if st == stage]
        group = [outcomes[i] for i in ids]
        by_start[stage] = dict(attempts=len(ids), successes=group.count(True), episodes=len(ids)-group.count(None),
                               numerical_interruptions=group.count(None))
    def mean(x):
        return x[kept].mean(0).cpu().tolist() if n else None
    report = dict(schema=SCHEMA, worlds=worlds, successes=successes, completed_episodes=n,
                  success_rate=successes/n if n else None, safety_failures=int((last >= 0).sum())-successes,
                  timeouts=n-int((last >= 0).sum()), true_terminals=int((last >= 0).sum()),
                  numerical_interruptions=len(failures), numerical_events=list(failures.values()),
                  numerical_interruptions_by_code=dict(Counter(str(e["code"]) for e in failures.values())),
                  active_decisions=int(expected_decisions.sum()), decision_batches=decision+1,
                  accepted_world_steps=num_accepted, by_start=by_start,
                  device=end["device_name"], device_index=end["device_index"], policy_device=str(device),
                  resident_state_device=str(q.device), transport=transport, reward_mode="binary_absolute_goal",
                  controller=evaluation_control,
                  criteria=CRITERIA.copy(), action_cost_per_second=action_cost, mean_return=mean(returns),
                  start_eligible=int(s.eligible.sum().item()), mean_start_turns=mean(s.start/math.tau),
                  mean_terminal_turns=mean(q[:, frames.aq]/math.tau),
                  mean_produced_turns=mean((q[:, frames.aq]-s.start)/math.tau),
                  mean_produced_depth_m=mean(q[:, frames.zq]-start_z),
                  mean_peak_pad_normal_n=mean(peak_load), mean_bilateral_contact_s=mean(loaded_ticks*DT),
                  mean_signed_pad_work_on_new_progress_j=mean(work),
                  control="16 independent motor actions; initial reset bias then previous solved entry bias per substep",
                  observation="Current screw/motor state and FK; most recent solved pad normal/torque with validity")
    return {k: x[:decision+1] for k, x in records.items()}, outcomes, report
