"""Measured seated-and-gripped resets and optional train-only assembly actor initialization."""

import hashlib
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from _panda_full_assembly_bank import AssemblyBank, _row, _stage_indices, _trace
from _panda_grasp_insert_control import PHASES, _smooth, phase_at


TRAIN_SHA = "66d06dd8343a955c4eaeba3dfa06b316d48a47f4e8992e9a46662bbf022e7edc"
EVAL_SHA = "f6029a57d60573d1d728adb115287d2eba39dcbdae02e180faaf501fd2e66759"
# Source times refer to physics inputs, never elapsed time supplied to a policy.
SEAT_START, RELEASE_START = next((a, b) for name, a, b in PHASES if name == "seat")
GUARD_S = .10
TRAIN_STOP = SEAT_START + .30 * (RELEASE_START-SEAT_START)


def _scene(scene):
    import mujoco as mj

    xml = Path(scene).read_text(encoding="utf8") if isinstance(scene, (Path, str)) else scene.xml
    model = mj.MjModel.from_xml_string(xml)
    dt = float(model.opt.timestep)
    if (model.nq, model.nv, model.nu) != (23, 22, 16) or dt != .002:
        raise ValueError("expected the recorded 2 ms dual Panda scene")
    weight = float(model.body("assembly_part").mass[0]) * np.linalg.norm(model.opt.gravity)
    return model, SimpleNamespace(xml_sha256=hashlib.sha256(xml.encode()).hexdigest(), timestep=dt), weight


def _source(path, summary, scene, weight, *, training):
    path = Path(path)
    required = TRAIN_SHA if training else EVAL_SHA
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != required:
        raise ValueError("unauthorized release training trace" if training else "expected independent CPU03 release trace")
    a, sha = _trace(path, summary, scene, weight)
    if sha != required:
        raise ValueError("release source changed while reading")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        a.update({k: z[k] for k in ("ctrl", "arm_bias_nms", "arm_kp", "arm_kd", "arm_ctrlrange",
                                      "hole_gap_m", "wrist_xyz")})
    for name, value in a.items():
        if name != "phase" and not np.isfinite(value).all():
            raise ValueError(f"nonfinite release trace channel {name}")
    return a, sha


def _eligible(a, weight):
    ids = _stage_indices(a, weight)["seated"]
    # At q[i] the just-recorded solve/forces and distance for that *input*
    # are stored at row i+1. Require bilateral handle pressure, near hand,
    # and a real shoulder load even when it shares weight with the hand.
    near = np.linalg.norm(a["wrist_xyz"][ids] - a["part_xyz"][ids], axis=1) <= .020
    return ids[near & (a["hole_gap_m"][ids+1] >= -.0007)]


def _sample(ids, n, rng):
    if len(ids) < n:
        raise ValueError(f"only {len(ids)} qualifying release states for {n} requested")
    return np.asarray([int(rng.choice(chunk)) for chunk in np.array_split(ids, n)])


def _reference_distance(q, v, rq, rv):
    """Nearest max-norm in separately disclosed physical resolutions; q and -q are identical."""
    qscale = np.r_[np.full(14, .001), [.0001]*2, [.00025]*3]
    vscale = np.r_[np.full(14, .020), [.005]*2, [.005]*3, [.030]*3]
    dots = np.abs(rq[:, 19:] @ q[19:]) / (np.linalg.norm(rq[:, 19:], axis=1) * np.linalg.norm(q[19:]))
    angle = 2*np.arccos(np.clip(dots, 0., 1.))
    pose = np.maximum((np.abs(rq[:, :19]-q[:19])/qscale).max(1), angle/math.radians(.1))
    dynamic = np.maximum(pose, (np.abs(rv-v)/vscale).max(1))
    return float(pose.min()), float(dynamic.min())


def _stats(x):
    return dict(zip(("min", "median", "max"), map(float, np.quantile(x, [0, .5, 1])), strict=True))


def _demo_ticks(a, repeat, dt):
    first = round(RELEASE_START / dt)
    return np.arange(first, len(a["qpos"])-repeat, repeat, dtype=int)


def build_release_bank(scene, train_trace, eval_trace, *, train_summary=None, eval_summary=None,
                       per_split=12, seed=271306):
    """Return an AssemblyBank compatible with AssemblySampler and its paired validation batch."""
    import mujoco as mj

    if type(per_split) is not int or per_split < 1:
        raise ValueError("positive release states per split required")
    model, description, weight = _scene(scene)
    train, train_sha = _source(train_trace, train_summary, description, weight, training=True)
    test, test_sha = _source(eval_trace, eval_summary, description, weight, training=False)
    rng_train, rng_test = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    train_ok, test_ok = (_eligible(a, weight) for a in (train, test))
    # Select the training set without consulting validation. Exclude both its
    # reset poses and the complete training demonstration's policy-input poses
    # from every held-out candidate's near-duplicate screen.
    dt = description.timestep
    train_ids = _sample(train_ok[train_ok*dt <= TRAIN_STOP], per_split, rng_train)
    reference_ids = np.unique(np.r_[train_ids, _demo_ticks(train, 8, dt)])
    rq, rv = train["qpos"][reference_ids], train["qvel"][reference_ids]
    eligible = test_ok[(test_ok*dt >= TRAIN_STOP + GUARD_S) & (test_ok*dt <= RELEASE_START - GUARD_S)]
    recorded_gap = np.abs(test["time_s"][eligible, None] - train["time_s"][reference_ids][None]).min(1)
    eligible = eligible[recorded_gap >= GUARD_S]
    distances = {int(i): _reference_distance(test["qpos"][i], test["qvel"][i], rq, rv) for i in eligible}
    independent = np.asarray([i for i in eligible if distances[int(i)][1] > 1.], dtype=int)
    preferred = independent[independent*dt >= SEAT_START + .6*(RELEASE_START-SEAT_START)]
    pool = preferred if len(preferred) >= per_split else independent
    if len(pool) < per_split:
        raise ValueError(f"independent CPU03 release states insufficient: {len(pool)}/{per_split}, "
                         f"checked {len(eligible)} separated times; new physical trajectory needed")
    test_ids = _sample(pool, per_split, rng_test)
    data = mj.MjData(model)
    def bias(q, v):
        data.qpos[:], data.qvel[:] = q, v
        mj.mj_fwdPosition(model, data)
        mj.mj_fwdVelocity(model, data)
        return data.qfrc_bias[:16].copy()

    def cohort(source, sha, ids, label):
        rows, evidence = [], []
        for i in ids:
            i = int(i)
            row = _row(f"{label}/{sha}/{i}", "seated", i, source["qpos"][i], source["qvel"][i],
                       np.r_[source["arm_target_q"][i], 0., 0.], bias)
            rows.append(row)
            digest = hashlib.sha256()
            for x in (row.qpos, row.qvel, row.target, row.bias):
                digest.update(x.tobytes())
            evidence.append(dict(id=row.state_id, tick=i, q_v_target_bias_sha256=digest.hexdigest(),
                                 state_sha256=hashlib.sha256(row.qpos.tobytes()+row.qvel.tobytes()).hexdigest(),
                                 measured_time_s=float(source["time_s"][i]),
                                 tip_depth_m=float(source["depth_m"][i]), lateral_m=float(source["lateral_m"][i]),
                                 tilt_rad=float(source["tilt_rad"][i]), gap_m=float(source["hole_gap_m"][i+1]),
                                 bilateral_handle_n=source["pad_forces"][i+1].tolist(),
                                 shoulder_board_up_n=float(source["seat_n"][i+1])))
        return tuple(rows), evidence
    training, train_rows = cohort(train, train_sha, train_ids, "train")
    heldout, eval_rows = cohort(test, test_sha, test_ids, "holdout")
    if len({r["state_sha256"] for r in (*train_rows, *eval_rows)}) != len(training)+len(heldout):
        raise ValueError("duplicate physical release reset")
    manifest = dict(schema="panda-release-curriculum-v1", scene_sha256=description.xml_sha256,
                    seed=seed, per_split=per_split, dt_s=dt, weight_n=float(weight),
                    trace_sha256=train_sha, eval_trace_sha256=test_sha, train=train_rows, holdout=eval_rows,
                    eligible_seated_rows=dict(musa02=len(train_ok), cpu03=len(test_ok)), guard_s=GUARD_S,
                    validation_pool="late" if pool is preferred else "extended separated CPU03 seat interval",
                    validation_candidates=len(eligible), rejected_near_duplicates=len(eligible)-len(independent),
                    holdout_min_train_or_demo_time_gap_s=float(np.abs(test["time_s"][test_ids, None]
                                                                      - train["time_s"][reference_ids][None]).min()),
                    pose_only_near_duplicates=sum(distances[int(i)][0] <= 1. for i in test_ids),
                    nearest_pose_resolutions=_stats([distances[i][0] for i in test_ids]),
                    nearest_pose_and_speed_resolutions=_stats([distances[i][1] for i in test_ids]),
                    overlap_resolution=dict(arm_rad=.001, finger_m=.0001, part_xyz_m=.00025, part_angle_deg=.1,
                                            arm_rad_s=.020, finger_m_s=.005, part_m_s=.005, part_rad_s=.030),
                    source_scope="Two independently solved trajectories under the same nominal scripted plan, one "
                                 "MUSA training and one native CPU validation trajectory; correlated states share "
                                 "scene, initial condition and controller. Repeated worlds are not new trajectories.")
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return AssemblyBank(training, heldout, digest, manifest)


def _finger_target(input_tick, dt):
    # The trace did not serialize these two target channels. Reconstruct the
    # published controller's actual command, then verify against recorded
    # clipped physical motor efforts on every demonstration input.
    phase, fraction = phase_at(input_tick*dt)
    if phase == "seat":
        return 0.
    if phase == "release":
        return .035 * _smooth(fraction)
    if phase in ("clear", "complete"):
        return .035
    raise ValueError("release demonstration outside the terminal controller segment")


def _action_labels(start_target, step_targets, limits):
    """Invert the online 16-motor decoder using the block's end target.

    Online policy outputs are held across the whole block. Any within-block
    variation in the recorded command remains an explicit approximation.
    """
    endpoint = step_targets[:, -1]
    actions = np.c_[(endpoint[:, :14]-start_target[:, :14])/.02, endpoint[:, 14:]/.0175-1.]
    decoded = np.c_[start_target[:, :14]+.02*actions[:, :14], .0175*(actions[:, 14:]+1.)]
    error = np.abs(step_targets - endpoint[:, None])
    arm_error = error[:, :, :14].max(axis=(1, 2))
    finger_error = error[:, :, 14:].max(axis=(1, 2))
    # A label must fit the action and actual target limits before imitation.
    # .02 rad is one maximum arm decision, and 1.5 mm covers the measured
    # controller's opening sweep over one 16 ms decision.
    ok = ((np.abs(actions) <= 1.+1e-7).all(1)
          & (np.abs(np.clip(decoded, limits[:, 0], limits[:, 1])-endpoint).max(1) <= 1e-8)
          & (arm_error <= .02000001) & (finger_error <= .0015))
    return actions.clip(-1., 1.), ok, arm_error, finger_error


def _labels(model, a, dt, repeat):
    import mujoco as mj
    from panda_pickup_from_reach import KD, KP

    ticks = _demo_ticks(a, repeat, dt)
    if not len(ticks):
        raise ValueError("empty recorded release segment")
    first, last = int(ticks[0]), int(ticks[-1]+repeat)
    cmds = np.arange(first, last)
    finger = np.asarray([_finger_target(int(i), dt) for i in cmds])
    targets = np.column_stack((a["arm_target_q"][cmds+1], finger, finger))
    data = mj.MjData(model)
    bias = np.empty_like(targets)
    for j, i in enumerate(cmds):
        data.qpos[:], data.qvel[:] = a["qpos"][i], a["qvel"][i]
        mj.mj_fwdPosition(model, data)
        mj.mj_fwdVelocity(model, data)
        bias[j] = data.qfrc_bias[:16]
    effort_limits = model.actuator_ctrlrange.copy()
    effort_limits[14:] = effort_limits[14:].clip(-20., 20.)
    if (not np.array_equal(a["arm_kp"], KP[:14]) or not np.array_equal(a["arm_kd"], KD[:14])
            or not np.array_equal(a["arm_ctrlrange"], effort_limits[:14])):
        raise ValueError("archived PD or effort limits differ from release deployment")
    efforts = KP*(targets-a["qpos"][cmds, :16])-KD*a["qvel"][cmds, :16]+bias
    actual = a["ctrl"][cmds+1]
    error = np.abs(np.clip(efforts, *effort_limits.T)-actual)
    if np.any(error > 3e-5 * (1.+abs(actual))):
        raise ValueError(f"archived motors disagree with reconstructed release targets: {error.max():g}")
    previous = np.r_[a["arm_target_q"][first], [_finger_target(first-1, dt)]*2]
    initial = np.vstack((previous, targets[repeat-1:-1:repeat]))
    limits = model.jnt_range[model.actuator_trnid[:, 0]].copy()
    limits[:14] += [.001, -.001]
    actions, ok, arm_error, finger_error = _action_labels(initial, targets.reshape(-1, repeat, 16), limits)
    if not np.any(ok & (abs(actions[:, :14]).max(1) > .025)) or not np.any(ok & (abs(actions[:, 14]) < .7)):
        raise ValueError("surviving release demonstrations do not cover both opening and arm withdrawal")
    audit = dict(source_blocks=len(ticks), accepted_blocks=int(ok.sum()), rejected_blocks=int((~ok).sum()),
                 measured_motor_reconstruction_max_abs=float(error.max()),
                 accepted_arm_hold_error_rad=_stats(arm_error[ok]), accepted_finger_hold_error_m=_stats(finger_error[ok]),
                 release_label="Block endpoint of recorded arm and jaw targets; same target held online across eight "
                               "substeps, while the archived controller can vary within that interval.")
    return ticks[ok], initial[ok], actions[ok], audit


def initialize_release_actor(policy, scene, train_trace, *, train_summary=None, repeat=8, epochs=100, seed=271306):
    """Fit only actor mean parameters in place, on the policy device. Return JSON diagnostics."""
    import torch
    from _panda_full_assembly_ppo import assembly_observation
    from _panda_full_assembly_rollout import AssemblyFrames

    if repeat != 8 or type(epochs) is not int or not 1 <= epochs <= 400:
        raise ValueError("release demonstration supports repeat=8 and 1..400 supervised epochs")
    model, description, weight = _scene(scene)
    a, sha = _source(train_trace, train_summary, description, weight, training=True)
    ticks, target, act, audit = _labels(model, a, description.timestep, repeat)
    device = next(policy.parameters()).device
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)
    with torch.no_grad():
        fk = AssemblyFrames(model, device)
        q, v, target = tensor(a["qpos"][ticks]), tensor(a["qvel"][ticks]), tensor(target)
        current, tip = fk.read(q)
        before, old_tip = fk.read(tensor(a["qpos"][ticks-repeat]))
        obs = assembly_observation(current, q, v, target, tip_xyz=tip, previous_poses=before,
                                   previous_tip_xyz=old_tip, dt=repeat*description.timestep)
        # Use the actual reset convention (zero relative twist and false
        # history bit) for release-start examples as well.
        initial = (ticks*description.timestep < RELEASE_START+.16)
        if not np.any(initial):
            raise ValueError("no admissible early release input for reset observations")
        reset_obs = assembly_observation(current, q, v, target, tip_xyz=tip)[tensor(initial).bool()]
        observations = torch.cat((obs, reset_obs))
        actions = tensor(np.concatenate((act, act[initial])))
    def errors():
        predicted = policy.actor(observations).tanh()
        return (predicted-actions).square()
    with torch.no_grad():
        start_mse = float(errors().mean().cpu())
    optimizer = torch.optim.Adam(policy.actor.parameters(), lr=.002)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for ids in np.array_split(rng.permutation(len(actions)), math.ceil(len(actions)/64)):
            ids = torch.as_tensor(ids, device=device, dtype=torch.long)
            mean = policy.actor(observations[ids])
            wanted = actions[ids]
            squared = (mean.tanh()-wanted).square()
            loss = squared[:, :14].mean() + squared[:, 14:].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.actor.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    with torch.no_grad():
        final = errors()
        audit.update(schema="panda-release-actor-imitation-v1", trace_sha256=sha, obs_dim=observations.shape[1],
                     samples=len(actions), epochs=epochs, seed=seed, repeat=repeat, initial_action_mse=start_mse,
                     final_arm_action_mse=float(final[:, :14].mean().cpu()),
                     final_finger_action_mse=float(final[:, 14:].mean().cpu()),
                     evidence="Supervised fit on MUSA02 state/action pairs. Physical success requires a separate rollout.")
    optimizer.zero_grad(set_to_none=True)
    return audit
