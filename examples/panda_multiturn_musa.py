"""Run a measured, single-world multiturn rollout on an MTT S4000.

--steps counts physical integration steps including the initial sensed input.
Each policy decision reads one complete, previously solved MUSA input. Host
kinematics and bias use the current device state; the device solves contact
and integrates all motor and passive screw coordinates.
"""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from _panda_multiturn_metrics import score_multiturn
from _panda_multiturn_policy import load_policy, policy_action
from _panda_multiturn_scene import (
    ANGLE,
    DEPTH,
    PAD_NAMES,
    build_multiturn_scene,
    motor_effort,
    passive_thread_forces,
    servo_parameters,
)
from panda_multiturn_train import GOAL, REPEAT, _obs, target_from_action

from phymeo.backends.mujoco_runtime import MuJoCoControl, MuJoCoInitialState, MuJoCoRuntime
from phymeo.builders.mujoco_compiler import compile_mujoco_xml


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


class PhysicsInput:
    """Host measurements/efforts at a published device input, including native SI Jacobians."""

    def __init__(self, model, scene):
        self.m, self.d = model, mj.MjData(model)
        self.qa, self.va = np.asarray(scene.motor_qadr), np.asarray(scene.motor_dadr)
        self.aq, self.av = int(model.joint(ANGLE).qposadr[0]), int(model.joint(ANGLE).dofadr[0])
        self.zq, self.zv = int(model.joint(DEPTH).qposadr[0]), int(model.joint(DEPTH).dofadr[0])
        if (model.nu != 16 or model.nq != 18 or model.nv != 18
                or sorted([*self.va, self.av, self.zv]) != list(range(model.nv))):
            raise ValueError("expected sixteen motor DOFs and two passive screw DOFs")
        self.limits = tuple(model.joint("right_panda_joint7").range)
        self.kp, self.kd, self.effort = servo_parameters(model)
        self.sites = {name: model.site(site).id for name, site in
                      (("board", "assembly_entry"), ("part", "screw_axis"), ("right_hand", "right_grasp_center"))}
        self.handle, self.part = model.geom("part_handle").id, model.body("assembly_part").id
        self.pads = {model.geom(name).id: i for i, name in enumerate(PAD_NAMES)}
        self.jp, self.jr = np.empty((3, model.nv)), np.empty((3, model.nv))

    def commands(self, entry, target):
        m, d = self.m, self.d
        d.qpos[:], d.qvel[:], d.time = entry.q, entry.v, entry.time
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        ctrl = motor_effort(target, d.qpos[self.qa], d.qvel[self.va], d.qfrc_bias[self.va],
                            self.kp, self.kd, self.effort[:, 0], self.effort[:, 1])
        applied = np.zeros(m.nv)
        applied[self.av], applied[self.zv] = passive_thread_forces(
            d.qpos[self.aq], d.qpos[self.zq], d.qvel[self.av], d.qvel[self.zv])
        return ctrl, applied

    def solved(self, entry, post, target, ctrl, applied):
        r = post.last_step
        if (r is None or r.backend != "mujoco-tyx-musa" or r.world != entry.world or post.world != entry.world
                or r.tick != post.tick or post.tick != entry.tick + 1 or r.input_time != entry.time
                or r.contact_time != entry.time or r.output_time != post.time
                or r.contact_phase != "tyx-euler-input-constraint-evaluation"
                or not np.array_equal(r.input_q, entry.q) or not np.array_equal(r.input_v, entry.v)):
            raise RuntimeError("MUSA contacts and accepted input state have different clocks or states")
        packet = r.stored_control
        if (not np.array_equal(packet.ctrl, ctrl.astype(np.float32))
                or not np.array_equal(packet.qfrc_applied, applied.astype(np.float32))
                or np.any(packet.xfrc_applied) or np.any(r.qfrc_actuator[[self.av, self.zv]])):
            raise RuntimeError("MUSA stored inputs differ from PD effort and passive screw law")
        d, m = self.d, self.m
        q, v = r.input_q, r.input_v
        row = dict(time_s=r.contact_time, next_time_s=r.output_time, input_tick=entry.tick,
                   qpos=q, qvel=v, next_qpos=post.q, next_qvel=post.v,
                   target=target.copy(), ctrl=packet.ctrl, qfrc_applied=packet.qfrc_applied,
                   motor_q16=q[self.qa], motor_v16=v[self.va], jaw_m=q[self.qa[14:]],
                   wrist_rad=q[self.qa[13]], angle_rad=q[self.aq], slide_m=q[self.zq],
                   screw_speed_rad_s=v[self.av], screw_speed_m_s=v[self.zv],
                   opposing_torque_applied_nm=0., passive_lead_torque_nm=packet.qfrc_applied[self.av],
                   passive_axial_n=packet.qfrc_applied[self.zv])
        for name, site in self.sites.items():
            row[name + "_xyz"] = d.site_xpos[site].copy()
            row[name + "_rot"] = d.site_xmat[site].reshape(3, 3).copy()
        axis, origin = row["board_rot"][:, 2], row["board_xyz"]
        normal, torque, slip = np.zeros(2), np.zeros(2), np.zeros(2)
        counts, other = np.zeros(2, dtype=int), 0.
        for c in r.contacts:
            a, b = map(int, c.geometry_ids)
            if not c.active or (m.geom_bodyid[a] == self.part) == (m.geom_bodyid[b] == self.part):
                continue
            screw, peer, sign = (a, b, -1.) if m.geom_bodyid[a] == self.part else (b, a, 1.)
            point, frame = np.asarray(c.position), np.asarray(c.frame).reshape(3, 3)
            wrench = np.asarray(c.wrench_contact_frame)
            force = sign * (frame.T @ wrench[:3])
            published = c.force_on_geometry1_world if screw == a else c.force_on_geometry2_world
            if not np.allclose(force, published, rtol=2e-6, atol=1e-7):
                raise RuntimeError("signed force on screw disagrees with the device contact publication")
            moment = float(axis @ (sign * (frame.T @ wrench[3:]) + np.cross(point-origin, force)))
            if screw != self.handle or peer not in self.pads:
                other += moment
                continue
            i = self.pads[peer]
            counts[i] += 1
            normal[i] += wrench[0]
            torque[i] += moment
            mj.mj_jac(m, d, self.jp, self.jr, point, self.part)
            relative = self.jp @ v
            mj.mj_jac(m, d, self.jp, self.jr, point, int(m.geom_bodyid[peer]))
            relative -= self.jp @ v
            slip[i] = max(slip[i], np.linalg.norm(frame[1:] @ relative))
        if not np.isfinite(np.r_[normal, torque, slip, other]).all() or np.any(normal < 0.):
            raise RuntimeError("invalid solved screw contact measurement")
        row.update(pad_normal_n=normal, pad_torque_nm=torque, pad_slip_m_s=slip,
                   pad_contact_count=counts, other_contact_torque_nm=other)
        return row


def run(args):
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    if args.out.suffix.lower() == ".json":
        report_path, trace_path = args.out, args.out.with_suffix(".npz")
        report_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        report_path, trace_path = args.out / "report.json", args.out / "trace.npz"
    if report_path.exists() or trace_path.exists():
        raise FileExistsError("output would overwrite an existing trace or report")
    params = None
    if args.policy:
        policy_bytes = args.policy.read_bytes()
        params = load_policy(json.loads(policy_bytes))
    scene = build_multiturn_scene(args.scene, args.trace, args.summary, source_tick=args.source_tick,
                                  training_source=not args.eval_source)
    comp = compile_mujoco_xml(scene.xml, require_asset=False)
    measured = PhysicsInput(comp.mj_model, scene)
    home = np.asarray(scene.motor_target)
    target, previous = home.copy(), None
    rows, decision_ticks, observations, actions = [], [], [], []
    reset = MuJoCoInitialState(scene.initial_qpos, scene.initial_qvel)
    with MuJoCoRuntime(comp, mode="musa", world_keys=(0,), initial_states={0: reset},
                       cache_root=args.cache, contact_capacity=64, constraint_capacity=256) as rt:
        before = rt.musa_device_report()
        if "S4000" not in before["device_name"]:
            raise RuntimeError(f"expected S4000, got {before['device_name']}")
        state = rt.integration_snapshot()[0]
        if (state.tick != 0 or state.time != 0. or not np.array_equal(state.q, np.asarray(reset.q, np.float32))
                or not np.array_equal(state.v, np.asarray(reset.v, np.float32))):
            raise RuntimeError("published reset differs from the FP32 measured scene reset")
        start, start_depth = float(state.q[measured.aq]), float(state.q[measured.zq])
        for tick in range(args.steps):
            if tick and (tick-1) % REPEAT == 0:
                row = rows[-1]
                obs = _obs(row, start, measured.limits)
                u = np.array([.125, -1.]) if params is None else policy_action(params, obs, previous)
                target = target_from_action(home, row, u, measured.limits)
                previous = u.copy()
                decision_ticks.append(tick)
                observations.append(obs)
                actions.append(u)
            ctrl, applied = measured.commands(state, target)
            rt.set_controls({0: MuJoCoControl(ctrl, qfrc_applied=applied)})
            rt.step(scene.timestep)
            post = rt.integration_snapshot()[0]
            rows.append(measured.solved(state, post, target, ctrl, applied))
            state = post
        after = rt.musa_device_report()
    issued = after["launched_kernels"] - before["launched_kernels"]
    done = after["completed_kernels"] - before["completed_kernels"]
    if issued <= 0 or done != issued:
        raise RuntimeError("S4000 issued/completed kernel counts disagree")
    trace = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    trace.update(decision_input_tick=np.asarray(decision_ticks, dtype=int)-1,
                 decision_effective_tick=np.asarray(decision_ticks, dtype=int),
                 decision_observation=np.asarray(observations).reshape(len(actions), 12),
                 decision_action=np.asarray(actions).reshape(len(actions), 2))
    score = score_multiturn(trace, dt=scene.timestep) if len(rows) > 1 else None
    with trace_path.open("xb") as stream:
        np.savez_compressed(stream, **trace)
    end_angle, end_depth = float(state.q[measured.aq]), float(state.q[measured.zq])
    receipt = state.last_step
    report = dict(schema="panda-multiturn-musa-v1", device=after["device_name"],
                  launched_kernels=issued, completed_kernels=done, physical_steps=state.tick,
                  timestep_s=scene.timestep, final_time_s=state.time, decision_repeat=REPEAT,
                  decisions=len(actions), goal_turns=float(GOAL/(2*np.pi)),
                  mode="frozen_policy" if args.policy else "constant_small_wrist_closed_jaw_smoke",
                  policy_sha256=hashlib.sha256(policy_bytes).hexdigest() if args.policy else None,
                  scene_sha256=scene.xml_sha256, source=scene.provenance, source_role="evaluation" if args.eval_source else "training",
                  source_summary_sha256=_sha(args.summary), trace=trace_path.name, trace_sha256=_sha(trace_path),
                  contact_phase=receipt.contact_phase, numerical_solver=receipt.numerical_solver,
                  contact_law=receipt.contact_law, contact_source="MUSA integration_snapshot().last_step.contacts",
                  control="Host native FK and current-state bias, MUSA contact solve and integration. "
                          "Initial held target obtains the first solved bilateral load measurement.",
                  endpoint=dict(initial_angle_rad=start, final_angle_rad=end_angle, initial_slide_m=start_depth,
                                final_slide_m=end_depth, net_turns=(end_angle-start)/(2*np.pi),
                                axial_advance_m=end_depth-start_depth),
                  last_scored_input_time_s=float(rows[-1]["time_s"]),
                  peak_pad_normal_n=trace["pad_normal_n"].max(axis=0).tolist(),
                  bilateral_positive_physics_inputs=int(np.all(trace["pad_normal_n"] > 0., axis=1).sum()),
                  score=score)
    with report_path.open("x", encoding="utf8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    print(report_path, flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, required=True, help="recorded source scene XML")
    p.add_argument("--trace", type=Path, required=True, help="hash-bound seated source trace")
    p.add_argument("--summary", type=Path, required=True, help="source trace summary")
    p.add_argument("--cache", type=Path, required=True, help="MUSA compiler cache")
    p.add_argument("--steps", type=int, default=101, help="total physics steps including the initial sensing step")
    p.add_argument("--policy", type=Path, help="trained policy.json; omission runs the constant-command smoke")
    p.add_argument("--out", type=Path, required=True, help="new output directory or new .json report path")
    p.add_argument("--source-tick", type=int, help="eligible seated source input index")
    p.add_argument("--eval-source", action="store_true", help="use the separately pinned evaluation source")
    run(p.parse_args())


if __name__ == "__main__":
    main()
