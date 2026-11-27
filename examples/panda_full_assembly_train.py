"""Paired sparse full-assembly PPO experiments on the S4000, with resumable reset sampling."""

import argparse
import hashlib
import math
from pathlib import Path
import time

import torch

from _panda_full_assembly_bank import AssemblySampler, build_bank
from _panda_full_assembly_ppo import AssemblyActorCritic, update_policy
from _panda_full_assembly_rollout import rollout
from _panda_full_assembly_storage import AssemblyStorage
from panda_pickup_long_train import _restore_rng, _rng, _writer
from panda_state_ppo import require_musa
from phymeo.builders.mujoco_compiler import compile_mujoco_xml


def _contract(args, bank):
    directory = Path(__file__).resolve().parent
    paths = [Path(__file__).resolve(), *(directory / f"_panda_full_assembly_{name}.py"
             for name in ("reward", "bank", "ppo", "rollout")), directory / "_panda_assembly_sgs.py",
             directory / "_panda_ppo_reach.py", directory / "_panda_pickup_resets.py",
             directory.parent / "src/phymeo/backends/mujoco_musa_resident.py",
             directory.parent / "src/phymeo/backends/mujoco_tyx/_resident_mask_kernels.py"]
    return dict(schema="panda-full-assembly-study-v2", bank=bank.digest,
                reward="single-seat-release-withdraw-dwell; zero control cost",
                actor="free state-only 16-motor actor; shared initialization", timestep_s=.002,
                sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                **{k: getattr(args, k) for k in ("worlds", "decisions", "repeat", "seed", "lr", "epochs",
                                                 "minibatch", "eval_every", "gamma", "lam")})


def _seed(number):
    torch.manual_seed(number)
    torch.musa.manual_seed_all(number)


def _one(args, mode, index, bank, compiled, contract, store, saved):
    started = time.monotonic()
    _seed(args.seed)
    policy = AssemblyActorCritic().to("musa:0")
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    sampler = AssemblySampler(bank, mode=mode, seed=args.seed)
    last = 0
    if saved is not None:
        if saved["contract"] != contract or saved["mode"] != mode:
            raise ValueError("checkpoint belongs to another run or sampling method")
        last = saved["update"]
        policy.load_state_dict(saved["actor"])
        optimizer.load_state_dict(saved["optimizer"])
        sampler = AssemblySampler.restore(bank, saved["sampler"])
        _restore_rng(saved["rng"], "musa")
    if index != last+1:
        raise ValueError("updates must follow the previous durable boundary")
    _seed(args.seed+index)
    batch = sampler.sample(args.worlds)
    print(f"start mode={mode} update={index} worlds={len(batch.rows)} decisions={args.decisions}", flush=True)
    records, success, report = rollout(compiled, batch, policy, decisions=args.decisions,
                                      repeat=args.repeat, cache=args.cache, training=True)
    if not report["active_decisions"]:
        raise RuntimeError("no accepted PPO transitions across the entire rollout")
    opt = update_policy(policy, optimizer, records, epochs=args.epochs, minibatch=args.minibatch,
                        gamma=args.gamma, lam=args.lam)
    del records
    sampler.update(batch, success)
    result = dict(update=index, mode=mode, training=report, optimization=opt,
                  sampled_reset_indices=list(batch.indices), success=success)
    if index % args.eval_every == 0:
        eval_batch = bank.validation(len(bank.holdout), seed=args.seed+100_000)
        policy.eval()
        _, passed, summary = rollout(compiled, eval_batch, policy, decisions=args.decisions,
                                     repeat=args.repeat, cache=args.cache, training=False)
        result["held_out_fork"] = dict(summary, rows=[r.state_id for r in eval_batch.rows], success=passed)
    seconds = time.monotonic() - started
    total = (saved["training_seconds"] if saved else 0.) + seconds
    summary = dict(mode=mode, update=index, seconds=seconds, training_seconds=total,
                   worlds=len(success), successes=report["successes"],
                   completed=report["completed_episodes"], interrupted=report["numerical_interruptions"],
                   active_decisions=report["active_decisions"], by_start=report["by_start"],
                   optimizer_steps=opt["optimizer_steps"])
    if "held_out_fork" in result:
        summary["held_out_success"] = result["held_out_fork"]["success"]
    payload = dict(update=index, contract=contract, mode=mode, sampler=sampler.snapshot(), rng=_rng("musa"),
                   optimizer=optimizer.state_dict(), actor=policy.state_dict(), metrics=result,
                   training_seconds=total)
    store.commit(mode, payload, summary=summary)
    print(f"saved mode={mode} update={index} successes={report['successes']}/{len(success)} "
          f"active_decisions={report['active_decisions']}", flush=True)
    return total


def train(args):
    if min(args.worlds, args.decisions, args.repeat, args.epochs, args.minibatch,
           args.updates, args.eval_every, args.per_stage) < 1:
        raise ValueError("positive training dimensions required")
    if (not math.isfinite(args.sgs_hours) or args.sgs_hours < 0 or args.storage_mib < 1
            or args.uniform_updates is not None and not 1 <= args.uniform_updates <= args.updates):
        raise ValueError("invalid time, storage or comparison budget")
    require_musa()
    torch.musa.set_device(0)
    torch.set_num_threads(1)
    bank = build_bank(args.scene, args.trace, summary=args.summary, per_stage=args.per_stage, seed=args.seed)
    compiled = compile_mujoco_xml(args.scene.read_text(encoding="utf8"), require_asset=False)
    contract = _contract(args, bank)
    modes = ("sgs", "uniform") if args.mode == "paired" else (args.mode,)
    with _writer(args.out):
        store = AssemblyStorage(args.out, budget_bytes=args.storage_mib << 20, keep_full=4)
        store.write_json("bank.json", bank.manifest)
        store.write_json("config.json", contract)
        latest = {mode: store.load(mode) for mode in modes}
        for mode, saved in latest.items():
            if saved and (saved["contract"] != contract or saved["mode"] != mode):
                raise ValueError("checkpoint belongs to another run or sampling method")
        done = {mode: saved["update"] if saved else 0 for mode, saved in latest.items()}
        elapsed = latest.get("sgs")
        sgs_seconds = elapsed["training_seconds"] if elapsed else 0.
        del latest, elapsed
        for i in range(1, args.updates+1):
            for mode in modes:
                if i <= done[mode] or (mode == "uniform" and args.uniform_updates and i > args.uniform_updates):
                    continue
                if mode == "sgs" and args.sgs_hours and sgs_seconds >= args.sgs_hours * 3600:
                    continue
                total = _one(args, mode, i, bank, compiled, contract, store, store.load(mode))
                done[mode] = i
                if mode == "sgs":
                    sgs_seconds = total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "trace", "summary", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--mode", choices=("sgs", "uniform", "paired"), default="paired")
    p.add_argument("--worlds", type=int, default=4096)
    p.add_argument("--updates", type=int, default=12)
    p.add_argument("--sgs-hours", type=float, default=0.,
                   help="Cumulative SGS train/eval hours; finish the current update at the budget.")
    p.add_argument("--uniform-updates", type=int, help="Limit uniform comparison updates in a paired run.")
    p.add_argument("--storage-mib", type=int, default=256, help="Total checkpoint and metrics directory budget.")
    p.add_argument("--decisions", type=int, default=750)
    p.add_argument("--repeat", type=int, default=8)
    p.add_argument("--per-stage", type=int, default=12)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int, default=1024)
    p.add_argument("--seed", type=int, default=271301)
    p.add_argument("--lr", type=float, default=.0001)
    p.add_argument("--gamma", type=float, default=.999)
    p.add_argument("--lam", type=float, default=.95)
    train(p.parse_args())
