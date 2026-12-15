"""Replay a reported training interruption from a pinned, read-only SGS checkpoint."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

import torch

from _panda_full_assembly_bank import AssemblySampler, build_bank
from _panda_full_assembly_ppo import AssemblyActorCritic
from _panda_full_assembly_rollout import rollout
from panda_full_assembly_train import _seed
from panda_pickup_long_train import _restore_rng
from panda_state_ppo import require_musa
from phymeo.builders.mujoco_compiler import compile_mujoco_xml


def load_pinned(path, expected_sha):
    if path.stat().st_size > 32 << 20:
        raise ValueError("expected a compact local assembly checkpoint")
    packed = path.read_bytes()
    if hashlib.sha256(packed).hexdigest() != expected_sha:
        raise ValueError("checkpoint SHA-256 differs from the recorded training manifest")
    with gzip.GzipFile(fileobj=io.BytesIO(packed)) as stream:
        payload = stream.read((64 << 20) + 1)
    if len(payload) > 64 << 20:
        raise ValueError("expanded assembly checkpoint too large")
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


def replay(args):
    saved = load_pinned(args.checkpoint, args.sha256)
    spec = saved["contract"]
    if spec["schema"] != "panda-full-assembly-study-v2":
        raise ValueError("expected a full assembly study checkpoint")
    require_musa()
    torch.musa.set_device(0)
    torch.set_num_threads(1)
    seed = spec["seed"]
    bank = build_bank(args.scene, args.trace, summary=args.summary, per_stage=args.per_stage, seed=seed)
    if spec["bank"] != bank.digest:
        raise ValueError("different reset bank")
    compiled = compile_mujoco_xml(args.scene.read_text(encoding="utf8"), require_asset=False)
    _seed(seed)
    actor = AssemblyActorCritic().to("musa:0")
    actor.load_state_dict(saved["actor"])
    sampler = AssemblySampler.restore(bank, saved["sampler"])
    _restore_rng(saved["rng"], "musa")
    _seed(seed + saved["update"] + 1)
    batch = sampler.sample(spec["worlds"])
    repeat = spec["repeat"]
    decisions = args.tick // repeat + 2
    if not (0 <= args.world < len(batch.rows) and 0 <= args.tick and decisions <= spec["decisions"]):
        raise ValueError("expected a world and an interior input tick of the original rollout")
    records, outcomes, report = rollout(compiled, batch, actor, decisions=decisions, repeat=repeat,
                                        cache=args.cache, training=True)
    del records
    match = [event for event in report["numerical_events"] if event["world"] == args.world
             and event["input_tick"] == args.tick and event["code"] == args.code]
    # Noninterrupted peers that timed out reached the end of this deliberately short replay.
    passed = len(match) == 1 and outcomes[args.world] is None and report["timeouts"] > 0
    return dict(passed=passed, checkpoint=args.sha256, previous_update=saved["update"],
                worlds=len(batch.rows), tested_physics_inputs=decisions*repeat, matched=match,
                numerical_events=report["numerical_events"], completed_peers=report["completed_episodes"],
                peers_at_end=report["timeouts"], accepted_world_steps=report["accepted_world_steps"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("scene", "trace", "summary", "checkpoint", "cache", "out"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--sha256", required=True)
    for field in ("world", "tick", "code"):
        p.add_argument("--"+field, type=int, required=True)
    p.add_argument("--per-stage", default=12, type=int)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result = replay(a)
    with a.out.open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
    print(json.dumps(result), flush=True)
    raise SystemExit(0 if result["passed"] else 1)
