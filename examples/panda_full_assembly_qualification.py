"""Qualify the sparse release objective using independent physical rollouts.

The recorded arm-target suffix is a diagnostic controller for this tool only.
The policy trainer samples initial snapshots and never imports this module.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from _panda_full_assembly_bank import build_bank
from _panda_full_assembly_reward import FullAssemblyReward, NativeAssemblyLoads
from _panda_grasp_insert_control import (ARM_KD, ARM_KP, MAX_FINGER_EFFORT_N, OPENING_PER_FINGER_M,
                                        _smooth, phase_at)
from _panda_grasp_insert_scene import build_scene


SITES = ("assembly_entry", "right_grasp_center", "part_grasp_center")
CASES = ("shallow_release", "seated_still_held", "tilted_across_hole", "dropped_onto_table")


def _initialize(model, data, row, trace, case):
    data.qpos[:], data.qvel[:] = row.qpos, row.qvel
    if case in CASES[2:]:
        # Park the arms in the measured, already withdrawn configuration.
        # Only initial states are assigned. The part is always free thereafter.
        data.qpos[:16] = trace["qpos"][-1, :16]
        data.qvel[:] = 0.
        mj.mj_kinematics(model, data)
        entry = data.site("assembly_entry")
        if case == "tilted_across_hole":
            angle = math.radians(80.)
            c, s = math.cos(angle), math.sin(angle)
            turn = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
            basis = entry.xmat.reshape(3, 3)
            data.qpos[16:19] = entry.xpos + basis @ [-.014, 0., -.03]
            mj.mju_mat2Quat(data.qpos[19:23], (basis @ turn).reshape(9))
        else:
            table = model.geom("assembly_table_visual")
            data.qpos[16:19] = [0., -.48, table.pos[2]+table.size[2]+.10]
    mj.mj_forward(model, data)


def _target_plan(row, trace, case, dt):
    target = row.target.copy() if case in CASES[:2] else np.r_[trace["arm_target_q"][-1], [.035]*2]
    first = row.source_tick
    count = len(trace["arm_target_q"])-1-first if case in CASES[:2] else math.ceil(.75/dt)
    targets = np.empty((count, 16))
    commands = np.empty_like(targets)
    for tick in range(count):
        previous = target.copy()
        if case in CASES[:2]:
            i = first+tick
            phase, u = phase_at(i*dt)
            if case == "shallow_release" or phase not in ("release", "clear", "complete"):
                target[:14] = trace["arm_target_q"][i+1]
            opening = 0.
            if case == "shallow_release" and phase == "release":
                opening = OPENING_PER_FINGER_M*_smooth(u)
            elif case == "shallow_release" and phase in ("clear", "complete"):
                opening = OPENING_PER_FINGER_M
            target[14:] = opening
        targets[tick] = target
        commands[tick] = np.r_[(target[:14]-previous[:14])/.02, target[14:]/.0175-1.]
    return targets, commands


def _witness(case, info, measured, z, weight):
    if case == "seated_still_held":
        return info["seated"] & (measured["hand_normal_n"] >= .02*weight)
    if case == "tilted_across_hole":
        plate_up = measured["seat_up_n"] + measured["other_board_up_n"]
        return (plate_up >= .50*weight) & (info["tilt_rad"] > math.radians(10.))
    if case == "dropped_onto_table":
        return ((measured["foreign_abs_up_n"] >= .8*weight) & (measured["hand_normal_n"] == 0.)
                & (z < .05) & (info["lateral_m"] > .05))
    return info["holding"]


def _passed(case, valid, safe, successes, total, longest, dt):
    if case == "shallow_release":
        return bool(valid and safe and len(successes) == 1 and total == 1.)
    return bool(valid and not successes and total == 0. and (longest-1)*dt >= .1-1.e-9)


def _run(model, row, trace, case):
    dt = float(model.opt.timestep)
    d = mj.MjData(model)
    _initialize(model, d, row, trace, case)
    loads = NativeAssemblyLoads(model)
    scorer = FullAssemblyReward(torch, loads.weight_n, dt)
    scorer.reset(1, "cpu")
    kp = np.r_[ARM_KP, 1400., 1400.]
    kd = np.r_[ARM_KD, 12., 12.]
    limits = model.actuator_ctrlrange.copy()
    limits[14:, 0] = np.maximum(limits[14:, 0], -MAX_FINGER_EFFORT_N)
    limits[14:, 1] = np.minimum(limits[14:, 1], MAX_FINGER_EFFORT_N)
    targets, commands = _target_plan(row, trace, case, dt)
    count = len(targets)
    total = 0.
    successes = []
    max_dwell = 0.
    valid = True
    safe = True
    peak_gap_depth = 0.
    run = longest = 0
    last = {}
    for tick in range(count):
        target = targets[tick]
        # Split Euler stepping exposes the current q/v, FK and bias before the
        # controller, then the *same* input's constraint solution after step2.
        mj.mj_step1(model, d)
        q, v = d.qpos.copy(), d.qvel.copy()
        poses = [(d.site(n).xpos[None].copy(), d.site(n).xmat.reshape(1,3,3).copy()) for n in SITES]
        d.ctrl[:] = np.clip(kp*(target-q[:16])-kd*v[:16]+d.qfrc_bias[:16], limits[:, 0], limits[:, 1])
        motor = d.ctrl.copy()
        mj.mj_step2(model, d)
        if abs(d.time-(tick+1)*dt) > 1e-9 or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise RuntimeError(f"{case}: invalid native state at step {tick}")
        measured = loads.sample(d)
        target_command = commands[tick]
        reward, info = scorer.step(poses=poses, qpos=q[None], qvel=v[None], action=target_command[None],
                                   ctrl=motor[None], loads={k:[x] for k, x in measured.items()}, tick=tick)
        if info["new_success"].item():
            successes.append(tick)
        total += float(reward.item())
        max_dwell = max(max_dwell, float(info["dwell_s"].item()))
        valid &= bool(info["valid"].item())
        safe &= bool(info["safe"].item())
        peak_gap_depth = max(peak_gap_depth, -float(measured["hole_gap_m"]))
        witnessed = _witness(case, {k:y.item() for k,y in info.items()}, measured, float(q[18]), loads.weight_n)
        run = run+1 if witnessed else 0
        longest = max(longest, run)
        if tick == count-1:
            last = {k:y.item() for k,y in info.items()}
            last.update(measured)
    passed = _passed(case, valid, safe, successes, total, longest, dt)
    return dict(case=case, passed=bool(passed), ticks=count, success_ticks=successes, reward_sum=total,
                maximum_release_dwell_s=max_dwell, longest_case_witness_s=max(0.,(longest-1)*dt),
                valid=valid, safe=safe, peak_hole_penetration_m=peak_gap_depth, final=last)


@torch.no_grad()
def _run_musa(compiled, row, trace, case, cache):
    """One independent resident world. Keep inputs and all contact measurements on MUSA."""
    from _panda_full_assembly_reward import ResidentAssemblyLoads
    from _panda_full_assembly_rollout import AssemblyFrames
    from _panda_pickup_rl_musa import _transport
    from panda_state_ppo import require_musa
    from phymeo.backends.mujoco_runtime import MuJoCoInitialState, MuJoCoRuntime

    require_musa()
    device = torch.device("musa", torch.musa.current_device())
    model = compiled.mj_model
    dt = float(model.opt.timestep)
    d = mj.MjData(model)
    # CPU initializes the state, and supplies just the first feedback bias.
    # Every subsequent motor update reads accepted q/v/bias from the device.
    _initialize(model, d, row, trace, case)
    q0 = d.qpos.copy()
    q0[19:23] /= np.linalg.norm(q0[19:23])
    initial = MuJoCoInitialState(q0, d.qvel.copy())
    def tensor(xs):
        return torch.as_tensor(np.ascontiguousarray(xs), dtype=torch.float32, device=device)
    targets, commands = map(tensor, _target_plan(row, trace, case, dt))
    count = len(targets)
    kp, kd = tensor(np.r_[ARM_KP, 1400., 1400.]), tensor(np.r_[ARM_KD, 12., 12.])
    limits = model.actuator_ctrlrange.copy()
    limits[14:] = np.clip(limits[14:], -MAX_FINGER_EFFORT_N, MAX_FINGER_EFFORT_N)
    lo, hi = map(tensor, limits.T)
    frames = AssemblyFrames(model, device)
    with MuJoCoRuntime(compiled, mode="musa", initial_states={0:initial}, world_keys=(0,),
                       cache_root=cache, contact_capacity=64, constraint_capacity=256) as rt, rt.musa_resident() as bank:
        buffers = bank.reset()
        meta = bank.report()
        if ("S4000" not in meta["device_name"] or meta["device_index"] != device.index
                or bank.world_keys != (0,) or bank.timestep != dt):
            raise RuntimeError("qualification requires the declared S4000 resident world")
        q, v, ctrl = [torch.empty(buffers[k].shape, dtype=torch.float32, device=device)
                      for k in ("qpos", "qvel", "ctrl")]
        bias = torch.zeros_like(v)
        bias[:, :16] = tensor(d.qfrc_bias[:16])
        buffers["qpos"].copy_to_torch(q)
        buffers["qvel"].copy_to_torch(v)
        if (not torch.equal(q[0,:23], tensor(initial.q)) or not torch.equal(v[0,:22], tensor(initial.v))):
            raise RuntimeError("qualification reset differs from declared initial state")
        reader = ResidentAssemblyLoads(torch, model, bank, device)
        scorer = FullAssemblyReward(torch, reader.weight_n, dt)
        scorer.reset(1, device)
        ticks = torch.empty((count, 8), dtype=torch.float32, device=device)
        begin = bank.report()
        for tick in range(count):
            poses, _ = frames.read(q[:, :23])
            ctrl.copy_((kp*(targets[tick]-q[:, :16])-kd*v[:, :16]+bias[:, :16]).clamp(lo, hi))
            buffers["ctrl"].copy_from_torch(ctrl)
            try:
                buffers = bank.step()
            except RuntimeError as exc:
                raise RuntimeError(f"{case}: resident physical solve failed at input tick {tick}: {exc}") from exc
            measured = reader.read()
            reward, info = scorer.step(poses=poses, qpos=q[:, :23], qvel=v[:, :22], action=commands[tick:tick+1],
                                       ctrl=ctrl, loads=measured, tick=tick)
            witnessed = _witness(case, info, measured, q[:, 18], reader.weight_n)
            ticks[tick] = torch.cat((reward, info["new_success"], info["dwell_s"], info["valid"],
                                     info["safe"], measured["hole_gap_m"], witnessed, info["holding"]))
            buffers["qpos"].copy_to_torch(q)
            buffers["qvel"].copy_to_torch(v)
            buffers["entry_bias"].copy_to_torch(bias)
        end = bank.report()
        byte_count = sum(x.numel()*x.element_size() for x in (q, v, bias, *reader.buffers.values()))
        transport = _transport(begin, end, count, 1, byte_count)
        final_state_finite = bool(torch.isfinite(q).all() & torch.isfinite(v).all())
        samples = ticks.cpu().numpy()
        last = {k:val.item() for k,val in {**measured, **info}.items()}
    successes = np.flatnonzero(samples[:, 1]).tolist()
    total = float(np.sum(samples[:, 0], dtype=np.float64))
    valid = bool(samples[:, 3].all() and final_state_finite)
    safe = bool(samples[:, 4].all())
    run = longest = 0
    for witness in samples[:, 6]:
        run = run+1 if witness else 0
        longest = max(longest, run)
    return dict(case=case, passed=_passed(case, valid, safe, successes, total, longest, dt),
                device=meta["device_name"], transport=transport, ticks=count, success_ticks=successes,
                reward_sum=total, maximum_release_dwell_s=float(samples[:, 2].max()),
                longest_case_witness_s=max(0., (longest-1)*dt), valid=valid, safe=safe,
                peak_hole_penetration_m=max(0., float(-samples[:, 5].min())), final=last)


def qualify(args):
    scene = args.scene or build_scene(urdf_path=args.urdf)
    bank = build_bank(scene, args.trace, summary=args.summary, per_stage=1)
    xml = scene.read_text(encoding="utf8") if isinstance(scene, Path) else scene.xml
    model = mj.MjModel.from_xml_string(xml)
    if model.opt.integrator != mj.mjtIntegrator.mjINT_EULER:
        raise ValueError("qualification requires the original Euler model")
    row = next(r for r in bank.train if r.stage == "shallow_insert")
    # Rehash the exact trace consumed below against the bank's admitted snapshot.
    with args.trace.open("rb") as source:
        digest = sha256()
        for block in iter(lambda: source.read(1<<20), b""):
            digest.update(block)
        if digest.hexdigest() != bank.manifest["trace_sha256"]:
            raise ValueError("closed trace changed during qualification")
        source.seek(0)
        with np.load(source, allow_pickle=False) as a:
            trace = {k:a[k] for k in ("arm_target_q", "qpos")}
    cases = tuple(args.case) if args.case else CASES
    if len(set(cases)) != len(cases):
        raise ValueError("duplicate qualification case")
    if args.backend == "musa":
        from phymeo.builders.mujoco_compiler import compile_mujoco_xml

        compiled = compile_mujoco_xml(xml, require_asset=False)
    results = []
    for case in cases:
        try:
            result = (_run_musa(compiled, row, trace, case, args.cache) if args.backend == "musa"
                      else _run(model, row, trace, case))
        except RuntimeError as exc:
            # Report the failed physical run, stop taking new GPU work, and
            # leave other cases explicitly pending for a fresh invocation.
            results.append(dict(case=case, passed=False, error=str(exc)))
            break
        results.append(result)
    return dict(schema="full-assembly-qualification-v1",
                backend="mujoco-tyx-musa-resident" if args.backend=="musa" else "native-mujoco",
                mujoco=mj.__version__, requested=list(cases), pending=list(cases[len(results):]),
                reset_id=row.state_id, source_tick=row.source_tick, scene_sha256=bank.manifest["scene_sha256"],
                source_trace_sha256=bank.manifest["trace_sha256"], bank_sha256=bank.digest,
                scope="Independent diagnostic arm-target replays under requested physical controls; zero control costs.",
                complete_suite=(set(cases)==set(CASES) and len(results)==len(cases)),
                passed=(len(results)==len(cases) and all(r["passed"] for r in results)), cases=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New JSON result path")
    parser.add_argument("--backend", choices=("native", "musa"), default="native")
    parser.add_argument("--case", action="append", choices=CASES, help="Repeat to select cases; default all four")
    parser.add_argument("--cache", type=Path, help="MUSA kernel cache")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--urdf", type=Path)
    source.add_argument("--scene", type=Path, help="Exact previously recorded scene XML")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    report = qualify(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps({"passed":report["passed"], "cases":{r["case"]:r["passed"] for r in report["cases"]}}))
    raise SystemExit(0 if report["passed"] else 1)
