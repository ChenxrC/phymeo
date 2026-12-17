"""Deterministic train-start replay of the frozen release actor with co-timed velocity statistics."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def board_point_velocity(previous, current, pin, dt):
    """Mean velocity of one board material point over this interval, expressed in world axes.

    The point's current world position is pin. Map its current local coordinate into
    the previous frame. The difference form avoids subtracting two near-equal world positions.
    """
    old_entry, old_rot = previous
    entry, rot = current
    local = ((pin-entry).unsqueeze(-1)*rot).sum(1)
    return ((entry-old_entry) + ((rot-old_rot)*local.unsqueeze(1)).sum(2))/dt


class MotionStatistics:
    vectors = ("pin_solver", "pin_pose_difference", "board_point", "pin_relative_pose_difference",
               "pin_solver_minus_board_point")

    def __init__(self, worlds, device, dt):
        self.dt = dt
        self.previous = None
        self.counts = torch.zeros((worlds, 4), dtype=torch.int32, device=device)
        self.run = torch.zeros((worlds, 2), dtype=torch.int32, device=device)
        self.longest = torch.zeros_like(self.run)
        shape = (worlds, len(self.vectors))
        self.total = torch.zeros((*shape, 4), dtype=torch.float32, device=device)
        self.min_speed = torch.full(shape, torch.inf, dtype=torch.float32, device=device)
        self.max_speed = torch.zeros_like(self.min_speed)

    @torch.no_grad()
    def __call__(self, *, tick, active, info, poses, qpos, qvel):
        valid = active & info["valid"]
        qualified = valid & info["withdrawn"] & info["released"] & info["board_bearing"]
        # 'holding' includes the actual input's original solver velocity gate.
        gates = torch.stack((qualified, qualified & info["holding"]), 1)
        self.counts[:, :2] += gates.to(torch.int32)
        pin = qpos[:, 16:19]
        board = poses[0]
        if self.previous is not None and tick == self.previous[0]+1:
            _, old_valid, old_gates, old_board, old_pin = self.previous
            self.run = torch.where(old_gates & gates, self.run+1, 0)
            self.longest = torch.maximum(self.longest, self.run)
            pairs = old_valid[:, None] & gates
            self.counts[:, 2:] += pairs.to(torch.int32)
            pin_fd = (pin-old_pin)/self.dt
            board_fd = board_point_velocity(old_board, board, pin, self.dt)
            pin_solver = qvel[:, 16:19]
            vectors = torch.stack((pin_solver, pin_fd, board_fd, pin_fd-board_fd, pin_solver-board_fd), 1)
            speed = vectors.square().sum(2).sqrt()
            horizontal = vectors[:, :, :2].square().sum(2).sqrt()
            vertical = vectors[:, :, 2]
            values = torch.stack((speed, horizontal, vertical, vertical.abs()), 2)
            include = pairs[:, :1]
            self.total += torch.where(include.unsqueeze(-1), values, 0.)
            self.min_speed = torch.minimum(self.min_speed, torch.where(include, speed, torch.inf))
            self.max_speed = torch.maximum(self.max_speed, torch.where(include, speed, 0.))
        else:
            self.run.zero_()
        # The collector refills qpos in place at each step.
        self.previous = tick, valid, gates, tuple(x.clone() for x in board), pin.clone()

    def report(self, batch, outcomes):
        counts, longest, total, low, high = (a.cpu().numpy() for a in
                                             (self.counts, self.longest, self.total, self.min_speed, self.max_speed))
        rows = []
        for i, row in enumerate(batch.rows):
            n = int(counts[i, 2])
            velocities = {}
            for j, key in enumerate(self.vectors):
                if n:
                    speed, horizontal, vertical, abs_vertical = map(float, total[i, j]/n)
                    velocities[key] = dict(min_m_s=float(low[i, j]), mean_m_s=speed, max_m_s=float(high[i, j]),
                                           mean_horizontal_m_s=horizontal, mean_z_m_s=vertical,
                                           mean_abs_z_m_s=abs_vertical)
                else:
                    velocities[key] = None
            rows.append(dict(world=i, state_id=row.state_id, episode_id=batch.episode_ids[i], outcome=outcomes[i],
                             qualified_inputs=int(counts[i, 0]), speed_gate_passing_inputs=int(counts[i, 1]),
                             comparable_inputs=n, comparable_speed_gate_passing_inputs=int(counts[i, 3]),
                             longest_qualified_s=int(longest[i, 0])*self.dt, longest_holding_s=int(longest[i, 1])*self.dt,
                             velocity=velocities))
        return rows


def training_starts(args, spec):
    """Restore the train rows directly from the persisted bank manifest and its training archive."""
    import mujoco as mj
    from _panda_full_assembly_bank import AssemblyBank, _batch, _row, _trace
    from _panda_release_curriculum import TRAIN_SHA, _scene

    bank_path = args.bank or (args.checkpoint.parent.parent / "bank.json")
    manifest = json.loads(bank_path.read_text(encoding="utf8"))
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if (digest != spec["reset_bank"] or manifest["schema"] != "panda-release-curriculum-v1"
            or len(manifest["train"]) != spec["per_split"] or spec["per_split"] != 12):
        raise ValueError("expected the checkpoint's bank of twelve distinct release training starts")
    model, scene, weight = _scene(args.scene)
    if scene.xml_sha256 != manifest["scene_sha256"]:
        raise ValueError("checkpoint reset bank and requested scene differ")
    source, sha = _trace(args.trace, args.summary, scene, weight)
    if sha != TRAIN_SHA or sha != manifest["trace_sha256"]:
        raise ValueError("unexpected training trace for the frozen release bank")
    data = mj.MjData(model)

    def bias(q, v):
        data.qpos[:], data.qvel[:] = q, v
        mj.mj_fwdPosition(model, data)
        mj.mj_fwdVelocity(model, data)
        return data.qfrc_bias[:16].copy()

    rows = []
    for entry in manifest["train"]:
        tick, name = entry["tick"], entry["id"]
        if name != f"train/{sha}/{tick}":
            raise ValueError("training state identity disagrees with the bank")
        row = _row(name, "seated", tick, source["qpos"][tick], source["qvel"][tick],
                   np.r_[source["arm_target_q"][tick], 0., 0.], bias)
        state = b"".join(x.tobytes() for x in (row.qpos, row.qvel, row.target, row.bias))
        if hashlib.sha256(state).hexdigest() != entry["q_v_target_bias_sha256"]:
            raise ValueError(f"reset state, servo target or bias differs at {name}")
        rows.append(row)
    bank = AssemblyBank(tuple(rows), (), digest, manifest)
    return _batch(bank, "train", range(len(rows)), 0, "training-diagnostic")


def diagnose(args):
    from _panda_full_assembly_ppo import AssemblyActorCritic
    from _panda_full_assembly_rollout import rollout
    from panda_assembly_solver_replay import load_pinned
    from panda_pickup_from_reach import DT
    from panda_state_ppo import require_musa

    from phymeo.builders.mujoco_compiler import compile_mujoco_xml

    saved = load_pinned(args.checkpoint, args.sha256)
    spec = saved["contract"]
    if (spec["schema"] != "panda-release-study-v1" or saved["mode"] != "release"
            or saved["update"] != spec["updates"]):
        raise ValueError("expected the pinned final PPO checkpoint of the release study")
    batch = training_starts(args, spec)
    compiled = compile_mujoco_xml(args.scene.read_text(encoding="utf8"), require_asset=False)
    model = compiled.mj_model
    joint = int(model.body_jntadr[model.body("assembly_part").id])
    if (model.jnt_qposadr[joint] != 16 or model.jnt_dofadr[joint] != 16 or not np.array_equal(
            model.site("part_grasp_center").pos, np.zeros(3)) or not np.array_equal(model.opt.gravity[:2], [0., 0.])
            or model.opt.gravity[2] >= 0.):
        raise ValueError("expected world-vertical gravity and the free pin origin at the grasp center")
    require_musa()
    torch.musa.set_device(0)
    torch.set_num_threads(1)
    actor = AssemblyActorCritic().to("musa:0")
    actor.load_state_dict(saved["actor"])
    actor.eval()
    digest = hashlib.sha256()
    for name, tensor in sorted(saved["actor"].items()):
        a = tensor.detach().contiguous().numpy()
        digest.update(name.encode()+a.dtype.str.encode()+str(a.shape).encode()+a.tobytes())
    monitor = MotionStatistics(len(batch.rows), "musa:0", DT)
    _, outcomes, report = rollout(compiled, batch, actor, decisions=spec["decisions"], repeat=spec["repeat"],
                                  cache=args.cache, training=False, observation_callback=monitor)
    rows = monitor.report(batch, outcomes)
    release = report["release_diagnostics"]
    for row, measured in zip(rows, release["worlds"], strict=True):
        if (row["state_id"] != measured["state_id"]
                or abs(row["longest_holding_s"]-measured["max_bearing_dwell_s"]) > 1e-6):
            raise RuntimeError("motion intervals disagree with the accepted release scorer")
    for key, gate in (("qualified_inputs", "board_bearing"), ("speed_gate_passing_inputs", "holding")):
        if sum(row[key] > 0 for row in rows) != release["worlds_ever"][gate]:
            raise RuntimeError(f"motion monitor and release scorer disagree at {gate}")
    here = Path(__file__).resolve().parent
    source = {n: hashlib.sha256((here/n).read_bytes()).hexdigest() for n in
              ("_panda_full_assembly_rollout.py", "_panda_full_assembly_reward.py", "_panda_full_assembly_ppo.py")}
    return dict(schema="panda-release-motion-diagnostic-v1", checkpoint_sha256=args.sha256,
                policy_state_sha256=digest.hexdigest(), update=saved["update"], bank_sha256=batch.bank_sha256,
                source_sha256=source, training_source_sha256={n: spec["sources"][n] for n in source},
                backend="S4000 resident MUSA physics and deterministic Torch MUSA policy",
                decisions=spec["decisions"], repeat=spec["repeat"], timestep_s=DT, split="train",
                conventions=dict(qualification="Same accepted input passes release, dual-reference withdrawal and board bearing.",
                                 gate="Original solver pin free-joint world linear speed <= 0.008 m/s.",
                                 statistics="Current input qualifies and preceding input is consecutive, accepted and valid. "
                                            "Tick zero and gaps have no velocity comparison; all-input gate counts include tick zero.",
                                 support="Previous and current board-entry frames map the same material point, located at the "
                                         "current pin origin, to a world displacement over one physical interval.",
                                 relative="pin_relative_pose_difference subtracts the board-point velocity from the pin "
                                          "position difference over the same interval. pin_solver_minus_board_point "
                                          "subtracts that interval average from the current solver pin velocity.",
                                 axes="Horizontal is world XY magnitude; vertical is signed world +Z. All speeds are m/s.",
                                 durations="Only intervals with both endpoints satisfying the condition count."),
                numerical_events=report["numerical_events"], transport=report["transport"],
                worlds=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "trace", "summary", "checkpoint", "cache", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--bank", type=Path, help="Committed study bank.json; defaults to the release slot's run root.")
    for name in ("eval-trace", "eval-summary"):
        parser.add_argument("--"+name, type=Path, help="Accepted for CLI compatibility; this training-only replay ignores it.")
    args = parser.parse_args()
    result = diagnose(args)
    path = args.out if args.out.suffix.lower() == ".json" else args.out/"release-motion-diagnostic.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    from panda_pickup_long_train import _json
    _json(path, result)
