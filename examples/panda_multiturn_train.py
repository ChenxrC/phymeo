"""Search for a closed-loop wrist/finger policy on an already engaged screw.

The other thirteen arm targets maintain the measured fixture and grasp pose.
Training uses CPU MuJoCo on the training host. Evaluation records measured
contact forces at every physical tick, including a matched open-jaw control.
"""
import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from _panda_multiturn_metrics import compare_multiturn, score_multiturn
from _panda_multiturn_policy import (
    MultiturnSearch,
    load_policy,
    observation,
    policy_action,
    policy_payload,
)
from _panda_multiturn_scene import NativeMultiTurn, build_multiturn_scene

GOAL = 2. * math.tau
REPEAT = 20
WRIST_DELTA = .16
_SCENE = None


def _install(scene):
    global _SCENE
    _SCENE = scene


def _save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def target_from_action(home, state, u, limits):
    """Translate normalized wrist drive to a bounded local PD target, and jaws to metres.

    The 0.16 rad setpoint offset gives the servo authority to turn under load.
    Actual speed follows the torque-limited dynamics.
    """
    target = home.copy()
    target[13] = np.clip(state["wrist_rad"] + WRIST_DELTA * u[0], *limits)
    target[14:] = .0175 * (1. + u[1])
    return target


def _obs(state, start, limits):
    return observation(state["wrist_rad"], state["motor_v16"][13], state["jaw_m"],
                       state["motor_v16"][14:], state["pad_normal_n"],
                       state["angle_rad"]-start, state["screw_speed_rad_s"], GOAL,
                       wrist_limits_rad=limits)


def _episode(params, offset, seconds, objective="progress", *, record=False, brake=False, reference=None):
    env = NativeMultiTurn(_SCENE, wrist_offset_rad=offset)
    home = np.asarray(env.motor_target).copy()
    limits = tuple(env.model.joint("right_panda_joint7").range)
    dt = _SCENE.timestep
    decisions = round(seconds / (REPEAT * dt))
    if decisions < 3:
        raise ValueError("episode must span at least three complete policy decisions")
    # One common initial input obtains measured bilateral load before the first decision.
    initial_target = home.copy()
    if reference is not None:
        initial_target[14:] = .035
    row = env.step(initial_target)
    initial_wrist = float(row["wrist_rad"])
    start = float(row["angle_rad"])
    rows = [row] if record else []
    previous = None
    targets = []
    total_error = variation = 0.
    peak = 0.
    late_cost = []
    worst_pitch_m = 0.
    for k in range(decisions):
        if reference is None:
            u = policy_action(params, _obs(row, start, limits), previous)
            target = target_from_action(home, row, u, limits)
            if previous is not None:
                variation += float(np.abs(u-previous).sum())
            previous = u
        else:
            target = reference[k].copy()
            target[14:] = .035
        if record:
            targets.append(target)
        # Only validation receives a temporary, purely opposing load.
        magnitude = .12 if brake and 1.6 <= k * REPEAT * dt < 2. else 0.
        if record:
            for _ in range(REPEAT):
                row = env.step(target, opposing_torque_nm=magnitude)
                rows.append(row)
        else:
            row = env.advance(target, REPEAT, opposing_torque_nm=magnitude)
        angle = float(row["angle_rad"])-start
        peak = max(peak, angle)
        total_error += abs(GOAL-angle)
        worst_pitch_m = max(worst_pitch_m, abs(row["slide_m"]-angle*.0015/math.tau))
        if objective == "loaded":
            worst_pitch_m = max(worst_pitch_m, row["interval_max_pitch_error_m"])
        if k >= decisions*2/3:
            late_cost.append(abs(GOAL-angle) + .10*abs(row["screw_speed_rad_s"]))
    angle = float(row["angle_rad"])-start
    # Terminal error and time-integrated error reward actual screw advance
    # and staying near the target; spinning the wrist in air earns no progress.
    reward = GOAL - abs(GOAL-angle) + .35*(GOAL-total_error/decisions) - .03*variation/decisions
    if objective in ("settle", "loaded"):
        reward -= 2.*np.mean(late_cost) + 1.5*abs(GOAL-angle)
        reward -= 1.5*max(0., (worst_pitch_m-.00015)/.00015) + .25*variation/decisions
    if objective == "loaded":
        reward -= 12.*max(0., (worst_pitch_m-.00014)/.00015)
    result = dict(score=reward, end_turns=angle/math.tau, peak_turns=peak/math.tau,
                  start_wrist_rad=initial_wrist, sampled_pitch_peak_m=float(worst_pitch_m))
    return result, rows, targets


def _sample(job):
    return _episode(*job)[0]


def train(args, scene):
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out/"checkpoint.json"
    identity = dict(xml=scene.xml_sha256, source=scene.provenance["trace_sha256"],
                    tick=scene.provenance["source_tick"], offsets=args.train_offsets,
                    seconds=args.seconds, repeat=REPEAT, goal=GOAL, seed=args.seed,
                    population=args.population, objective=args.objective,
                    warm_start=None if args.warm_policy is None else json.loads(args.warm_policy.read_text()))
    if args.resume:
        prior = json.loads(checkpoint.read_text(encoding="utf8"))
        if prior["identity"] != identity:
            raise ValueError("resume requires the same source, train panel and search contract")
        search = MultiturnSearch.restore(prior["search"])
        best = prior["best"]
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        initial = None if args.warm_policy is None else load_policy(identity["warm_start"])
        search = MultiturnSearch(seed=args.seed, population=args.population, max_generations=args.generations,
                                 initial_std=.55 if initial is not None else 1.4, initial_policy=initial)
        best = None
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_install, initargs=(scene,)) as pool:
        while search.generation < args.generations:
            candidates = search.ask()
            jobs = [(p, offset, args.seconds, args.objective) for p in candidates for offset in args.train_offsets]
            results = list(pool.map(_sample, jobs))
            scores = np.array([r["score"] for r in results]).reshape(len(candidates), -1)
            report = search.tell(candidates, scores, split="train", train_ids=list(map(str, args.train_offsets)))
            i = report["winner_index"]
            width = len(args.train_offsets)
            record = dict(generation=search.generation, score=report["winner_mean_score"],
                          train=results[i*width:(i+1)*width])
            if best is None or record["score"] > best["score"]:
                best = dict(**record, policy=policy_payload(candidates[i]))
                _save(args.out/"policy.json", best["policy"])
            _save(checkpoint, dict(identity=identity, search=search.snapshot(), best=best))
            print(json.dumps(dict(**record, best_score=best["score"])), flush=True)


def evaluate(args, scene):
    _install(scene)
    args.out.mkdir(parents=True, exist_ok=True)
    policy_bytes = args.policy.read_bytes()
    params = load_policy(json.loads(policy_bytes))
    reports = []
    for idx, offset in enumerate(args.eval_offsets):
        result, rows, targets = _episode(params, offset, args.seconds, record=True)
        _, opened, _ = _episode(params, offset, args.seconds, record=True, reference=targets)
        regular = compare_multiturn(rows, opened, dt=scene.timestep)
        del opened
        # Save exact rolling policy outputs and measured joint motion compressed,
        # with only one full record for reproducing the best/failed behavior.
        if idx == 0:
            fields = ("time_s", "qpos", "qvel", "motor_q16", "target", "angle_rad", "slide_m",
                      "board_xyz", "board_rot", "part_xyz", "part_rot", "right_hand_rot",
                      "right_hand_xyz", "wrist_rad", "jaw_m", "pad_normal_n", "pad_torque_nm",
                      "pad_slip_m_s")
            np.savez_compressed(args.out/"heldout_trace.npz", **{
                name: np.asarray([r[name] for r in rows]) for name in fields})
        del rows
        _, disturbed, _ = _episode(params, offset, args.seconds, record=True, brake=True)
        recovery = score_multiturn(disturbed, dt=scene.timestep, slip_window_s=(1.6, 2.))
        del disturbed
        reports.append(dict(offset=offset, measured=result, matched_control=regular,
                            braked=recovery, brake_interval_s=[1.6, 2.0], brake_nm=.12))
        _save(args.out/"heldout.json", dict(physics="native-cpu", seconds=args.seconds,
                                            policy_sha256=hashlib.sha256(policy_bytes).hexdigest(),
                                            xml_sha256=scene.xml_sha256, scene=scene.provenance,
                                            evaluation=reports))
        print("evaluated held-out wrist offset", offset, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    for name in ("scene", "trace", "summary", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--warm-policy", type=Path, help="initialize search exclusively from a trained policy")
    parser.add_argument("--objective", choices=("progress", "settle", "loaded"), default="progress")
    parser.add_argument("--seconds", type=float, default=18.)
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--generations", type=int, default=24)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=271401)
    parser.add_argument("--train-offsets", type=float, nargs="+", default=[0.])
    parser.add_argument("--eval-offsets", type=float, nargs="+", default=[-.15, .15])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-source", action="store_true", help="use the independent evaluation reset recording")
    args = parser.parse_args()
    if args.mode == "train" and args.eval_source:
        parser.error("evaluation source is reserved for frozen policies")
    if args.seconds <= 0 or args.workers < 1 or args.mode == "evaluate" and args.policy is None:
        parser.error("positive horizon/workers and a frozen evaluation policy are required")
    if set(args.train_offsets) & set(args.eval_offsets):
        parser.error("training and holdout wrist offsets must be distinct")
    scene = build_multiturn_scene(args.scene, args.trace, args.summary, training_source=not args.eval_source)
    (train if args.mode == "train" else evaluate)(args, scene)


if __name__ == "__main__":
    main()
