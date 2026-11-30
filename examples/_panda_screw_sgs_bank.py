"""Episode-entry resets for SGS on the already engaged, passive two-turn screw.

The endpoint is fixed in the screw's absolute coordinates for every row. A
partial start shortens the remaining task; its initial angle and advance are
never evidence of motion produced by the policy. This module never integrates
physics or reads a demonstration action. Native solves here inspect the input
state, with fresh motor setpoints, before the first GPU policy decision.
"""

from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from _panda_full_assembly_bank import AssemblyBank
from _panda_multiturn_scene import NativeMultiTurn, motor_effort, passive_thread_forces
from _panda_release_curriculum import EVAL_SHA, TRAIN_SHA
from _panda_thread_guide import LEAD_M_PER_RAD, PITCH_M_PER_TURN


GOAL = 4.*np.pi
TRAIN_STARTS = (("early", (0., .08)), ("middle", (.92, 1.08)), ("near_goal", (1.84, 1.88)))
BLIND_WRIST_OFFSETS = (0., -.15, .15)


@dataclass(frozen=True)
class ScrewReset:
    state_id: str
    stage: str
    qpos: np.ndarray
    qvel: np.ndarray
    target: np.ndarray
    bias: np.ndarray
    start_angle_rad: float
    goal_angle_rad: float
    goal_slide_m: float
    source_tick: int | None


def _immutable(x):
    return np.frombuffer(np.asarray(x, dtype="<f8").tobytes(), dtype="<f8")


def _training_replay(scene, trace, report):
    if (trace is None) != (report is None):
        raise ValueError("a training GPU state archive requires its matching receipt")
    if trace is None:
        return None, None
    receipt = json.loads(Path(report).read_text(encoding="utf8"))
    # Check provenance BEFORE opening the archive. In particular a previously
    # trained policy replay on the blind CPU03 scene cannot populate this bank.
    if (receipt["schema"] != "panda-multiturn-musa-v1" or receipt["source_role"] != "training"
            or receipt["scene_sha256"] != scene.xml_sha256 or receipt["source"]["trace_sha256"] != TRAIN_SHA
            or receipt["source"]["source_tick"] != scene.provenance["source_tick"]
            or "S4000" not in receipt["device"] or receipt["contact_phase"] != "tyx-euler-input-constraint-evaluation"
            or receipt["launched_kernels"] <= 0 or receipt["launched_kernels"] != receipt["completed_kernels"]):
        raise ValueError("expected an accepted S4000 replay of the MUSA02 training scene")
    raw = Path(trace).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != receipt["trace_sha256"]:
        raise ValueError("GPU reset archive digest differs from receipt")
    n = receipt["physical_steps"]
    shapes = dict(input_tick=(), time_s=(), next_time_s=(), qpos=(18,), qvel=(18,), next_qpos=(18,),
                  next_qvel=(18,), pad_normal_n=(2,), pad_contact_count=(2,))
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        a = {name: archive[name] for name in shapes}
    if (not n or any(a[k].shape != (n, *shape) or not np.isfinite(a[k]).all() for k, shape in shapes.items())
            or not np.array_equal(a["input_tick"], np.arange(n))
            or not np.allclose(a["time_s"], np.arange(n)*scene.timestep, atol=2e-6, rtol=1e-6)
            or not np.allclose(a["next_time_s"]-a["time_s"], scene.timestep, atol=2e-6, rtol=0.)
            or not np.array_equal(a["qpos"][1:], a["next_qpos"][:-1])
            or not np.array_equal(a["qvel"][1:], a["next_qvel"][:-1])
            or not np.array_equal(a["qpos"][0], np.asarray(scene.initial_qpos, np.float32))
            or not np.array_equal(a["qvel"][0], np.asarray(scene.initial_qvel, np.float32))
            or np.any(a["pad_normal_n"] < 0.) or np.any(a["pad_contact_count"] < 0)):
        raise ValueError("invalid or discontinuous co-timed GPU state/contact archive")
    return a, sha


def _pose_for_progress(env, turns):
    """Move only the right arm in IK to maintain the measured hand-to-screw transform at reset."""
    m, d = env.model, env.data
    mj.mj_fwdPosition(m, d)
    hand0 = d.site_xpos[env.hand].copy()
    rot0 = d.site_xmat[env.hand].reshape(3,3).copy()
    shaft = d.site_xpos[env.part].copy()
    board = d.site_xmat[env.board].reshape(3,3).copy()
    yaw = math.remainder(2.*np.pi*turns, 2.*np.pi)
    slide = PITCH_M_PER_TURN*turns
    qa, va = env.qa[7:14], env.va[7:14]
    jp, jr = np.empty((3, m.nv)), np.empty((3, m.nv))
    steps = max(1, math.ceil(abs(yaw)/.07))
    for level in range(1, steps+1):
        f = level/steps
        c, s = math.cos(f*yaw), math.sin(f*yaw)
        spin = board @ np.array([[c,-s,0.], [s,c,0.], [0.,0.,1.]]) @ board.T
        position = shaft+f*slide*board[:,2]+spin@(hand0-shaft)
        rotation = spin@rot0
        for _ in range(65):
            mj.mj_fwdPosition(m,d)
            dp = position-d.site_xpos[env.hand]
            quat, dr = np.empty(4), np.empty(3)
            mj.mju_mat2Quat(quat,(rotation@d.site_xmat[env.hand].reshape(3,3).T).ravel())
            if quat[0] < 0.:
                quat *= -1.
            mj.mju_quat2Vel(dr,quat,1.)
            if np.linalg.norm(dp) < 1e-6 and np.linalg.norm(dr) < 1e-5:
                break
            mj.mj_jacSite(m,d,jp,jr,env.hand)
            jac = np.vstack((jp[:,va], .12*jr[:,va]))
            dq = jac.T@np.linalg.solve(jac@jac.T+1e-8*np.eye(6), np.r_[dp,.12*dr])
            dq *= min(1.,.06/max(1e-12,np.abs(dq).max()))
            d.qpos[qa] = np.clip(d.qpos[qa]+dq, *env.joints[7:14].T)
        else:
            raise ValueError(f"cannot preserve the measured screw grasp at reset {turns:g} turns")
    d.qpos[env.angle_q], d.qpos[env.slide_q] = 2.*np.pi*turns, slide


def _analytic(env, turns, grip, wrist):
    env.reset(wrist_offset_rad=wrist)
    d = env.data
    if turns:
        _pose_for_progress(env, turns)
    if grip == "open":
        d.qpos[env.qa[14:]] = .035
    if turns or wrist or grip == "open":
        d.qvel[:] = 0.  # constructed static initial configuration, never a recorded moving state
    return d.qpos.copy(), d.qvel.copy()


def _checked_row(env, split, stage, grip, q, v, origin, station, source_tick, archive_normal=None):
    m, d = env.model, env.data
    if q.shape != (18,) or v.shape != (18,) or not np.isfinite(q).all() or not np.isfinite(v).all():
        raise ValueError("expected finite native 18-coordinate screw q/v")
    limited = m.jnt_limited.astype(bool)
    actual = q[m.jnt_qposadr[limited]]
    if np.any(actual < m.jnt_range[limited,0]-1e-5) or np.any(actual > m.jnt_range[limited,1]+1e-5):
        raise ValueError("screw reset exceeds a physical joint limit")
    angle, slide = float(q[env.angle_q]), float(q[env.slide_q])
    residual = slide-LEAD_M_PER_RAD*angle
    if abs(residual) > .00015 or not -.001 <= angle <= GOAL-.11*2*np.pi+1e-6:
        raise ValueError("screw reset is outside the engaged, unfinished task")
    mj.mj_resetData(m,d)
    d.qpos[:], d.qvel[:] = q, v
    mj.mj_fwdPosition(m,d)
    mj.mj_fwdVelocity(m,d)
    bias = d.qfrc_bias[env.va].copy()
    target = np.clip(q[env.qa], *env.joints.T)
    target[14:] = 0. if grip == "loaded" else .035
    d.ctrl[:] = motor_effort(target,q[env.qa],v[env.va],bias,env.kp,env.kd,*env.effort.T)
    d.qfrc_applied[:] = 0.
    d.qfrc_applied[env.angle_v], d.qfrc_applied[env.slide_v] = passive_thread_forces(
        angle,slide,v[env.angle_v],v[env.slide_v])
    mj.mj_forward(m,d)
    loads, wrench = np.zeros(2), np.empty(6)
    deepest = 0.
    for i in range(d.ncon):
        c = d.contact[i]
        deepest = min(deepest, float(c.dist))
        a,b = map(int,c.geom)
        peer = b if a == env.handle else a if b == env.handle else -1
        if peer in env.pad_ids and c.efc_address >= 0:
            mj.mj_contactForce(m,d,i,wrench)
            loads[env.pad_ids[peer]] += wrench[0]
    if deepest < -.0015 or not np.isfinite(loads).all() or np.any(loads < 0.) or not np.isfinite(d.qacc).all():
        raise ValueError("deep initial penetration or nonfinite native reset solve")
    resolved = .02*sum(m.body(n).mass[0] for n in ("assembly_part","screw_axial_sleeve"))*np.linalg.norm(m.opt.gravity)
    for measured in [loads] if archive_normal is None else [loads, archive_normal]:
        if grip == "loaded" and np.min(measured) < resolved:
            raise ValueError("reset does not transmit measured load at both pads")
        if grip == "open" and (np.max(measured) > 1e-4 or np.min(q[env.qa[14:]]) < .0295):
            raise ValueError("open reset has insufficient jaw separation or resolved pad load")
    arrays = tuple(_immutable(x) for x in (q,v,target,bias))
    sha = hashlib.sha256(b"".join(x.tobytes() for x in arrays)).hexdigest()
    row = ScrewReset(f"{split}/{stage}/{sha}", stage, *arrays, angle, GOAL, 2.*PITCH_M_PER_TURN, source_tick)
    note = dict(id=row.state_id, stage=stage, state_sha256=sha,
                q_v_sha256=hashlib.sha256(arrays[0].tobytes()+arrays[1].tobytes()).hexdigest(),
                original_seat_tick=env.scene.provenance["source_tick"], origin=origin, station=station,
                source_tick=source_tick, initial_turns=angle/(2*np.pi), remaining_turns=(GOAL-angle)/(2*np.pi),
                initial_slide_m=slide, lead_error_m=residual, actual_jaw_m=q[env.qa[14:]].tolist(),
                wrist_rad=float(q[env.qa[13]]), native_pad_normal_n=loads.tolist(), minimum_gap_m=deepest,
                archived_pad_normal_n=None if archive_normal is None else archive_normal.tolist(),
                screw_speed_rad_s=float(v[env.angle_v]), slide_speed_m_s=float(v[env.slide_v]))
    return row, note


def _replay_candidates(env, history, station, grip, used, rng):
    angle = history["qpos"][:,env.angle_q]/(2.*np.pi)
    if station == 0.:
        eligible = (history["input_tick"] == 0) & (np.abs(angle) < 1e-6)
    else:
        bands = {.08:(.015,.4), .92:(.6,1.), 1.08:(1.,1.4), 1.84:(1.80,1.86), 1.88:(1.86,1.8900001)}
        lo, hi = bands[station]
        eligible = (angle >= lo) & (angle < hi)
    if grip == "loaded":
        eligible &= (history["pad_contact_count"] > 0).all(1) & (history["pad_normal_n"] > 0.).all(1)
    else:
        eligible &= ((history["qpos"][:,env.qa[14:]].min(1) >= .0295)
                     & (history["pad_normal_n"].max(1) <= 1e-4))
    ids = np.flatnonzero(eligible)
    if used:
        ids = ids[~np.isin(ids, list(used))]
    ids = ids[np.argsort(np.abs(angle[ids]-station), kind="stable")]
    # Examine near-target rows first, in seeded order within each 16-row group.
    return [int(i) for start in range(0,len(ids),16) for i in rng.permutation(ids[start:start+16])]


def _analytic_row(env, split, stage, grip, turns, wrist):
    q,v = _analytic(env,turns,grip,wrist)
    nominal = turns == 0. and wrist == 0. and grip == "loaded"
    origin = "measured_seat_mapped_to_engaged_scene" if nominal else "analytical_episode_reset"
    # A small static jaw trim can seat a remapped compliant pad. The new q
    # itself must pass the force and depth checks; nominal inputs are exact.
    offsets = (0., -.00005, .00005, -.00010, .00010, -.00020, .00020) if grip == "loaded" and not nominal else (0.,)
    last_error = None
    for trim in offsets:
        adjusted = q.copy()
        adjusted[env.qa[14:]] += trim
        try:
            row, note = _checked_row(env, split, stage, grip, adjusted, v, origin, turns, None)
        except ValueError as exc:
            last_error = exc
            continue
        note.update(jaw_trim_m=float(trim), configured_wrist_offset_rad=wrist)
        return row, note
    raise ValueError(f"{split} {stage} at {turns} turns, wrist {wrist}: {last_error}") from last_error


def build_screw_bank(train_scene, blind_scene, *, gpu_trace=None, gpu_report=None, seed=271511):
    """Build an AssemblySampler-compatible bank from MUSA02 and independent CPU03 scenes.

    The default uses no prior policy trajectory. If an authorized training-source
    S4000 replay is supplied, prefer its audited states for matching training slots.
    The holdout never receives partial progress. Run each split on its own scene.
    """
    for scene, required in ((train_scene,TRAIN_SHA),(blind_scene,EVAL_SHA)):
        if (scene.provenance.get("trace_sha256") != required
                or hashlib.sha256(scene.xml.encode()).hexdigest() != scene.xml_sha256):
            raise ValueError("expected distinct hash-bound MUSA02 training and CPU03 blind screw scenes")
    if train_scene.xml_sha256 == blind_scene.xml_sha256:
        raise ValueError("training and blind screw scenes must be independently constructed")
    history, archive_sha = _training_replay(train_scene,gpu_trace,gpu_report)
    rng = np.random.default_rng(seed)
    env = NativeMultiTurn(train_scene)
    training, train_notes, used = [], [], set()
    for phase, stations in TRAIN_STARTS:
        for station in stations:
            for grip in ("loaded","open"):
                stage = f"{phase}_{grip}"
                chosen = None
                rejected = 0
                if history is not None:
                    candidates = _replay_candidates(env,history,station,grip,used,rng)
                    for i in candidates:
                        try:
                            chosen = _checked_row(env,"train",stage,grip,history["qpos"][i],history["qvel"][i],
                                                  "accepted_training_S4000_input",station,i,history["pad_normal_n"][i])
                        except ValueError:
                            rejected += 1
                            continue
                        used.add(i)
                        break
                if chosen is None:
                    chosen = _analytic_row(env,"train",stage,grip,station,0.)
                row, note = chosen
                note["rejected_replay_candidates"] = rejected
                training.append(row)
                train_notes.append(note)

    blind_env = NativeMultiTurn(blind_scene)
    heldout, blind_notes = [], []
    for wrist in BLIND_WRIST_OFFSETS:
        for grip in ("loaded","open"):
            row, note = _analytic_row(blind_env,"holdout",f"full_{grip}",grip,0.,wrist)
            heldout.append(row)
            blind_notes.append(note)
    states = {n["q_v_sha256"] for n in train_notes+blind_notes}
    if len(states) != len(training)+len(heldout):
        raise ValueError("duplicate physical screw reset across declared slots")
    manifest = dict(schema="panda-screw-sgs-bank-v1", seed=seed,
                    goal_angle_rad=GOAL, goal_slide_m=2.*PITCH_M_PER_TURN,
                    initialization="Fixed absolute goal. Initial screw turns are supplied curriculum progress only. "
                                   "Fresh servo memory holds measured arm q; jaws start with the declared grip target. "
                                   "Native load validation evaluates the input without stepping.",
                    training_scene=train_scene.xml_sha256, blind_scene=blind_scene.xml_sha256,
                    training_source=train_scene.provenance, blind_source=blind_scene.provenance,
                    training_gpu_trace_sha256=archive_sha, train=train_notes, holdout=blind_notes,
                    train_state_count=len(training), holdout_state_count=len(heldout),
                    train_by_start=dict(Counter(r.stage for r in training)),
                    train_by_origin=dict(Counter(n["origin"] for n in train_notes)),
                    holdout_by_start=dict(Counter(r.stage for r in heldout)),
                    validation_scope="All blind trials start at zero turns. Report all attempted full-start rows, "
                                     "loaded/open subcohorts and numerical interruptions. Each split shares one source trajectory.")
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()
    return AssemblyBank(tuple(training), tuple(heldout), digest, manifest)
