"""Seated-pin curriculum on MUSA with frozen checkpoints and a held-out physical replay."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from _panda_full_assembly_bank import AssemblySampler, _batch
from _panda_full_assembly_ppo import AssemblyActorCritic, update_policy
from _panda_full_assembly_rollout import rollout
from _panda_full_assembly_storage import AssemblyStorage, HEAD, SLOTS
from _panda_release_curriculum import build_release_bank, initialize_release_actor
from panda_assembly_solver_replay import load_pinned
from panda_full_assembly_train import _seed
from panda_pickup_long_train import _json, _writer
from panda_state_ppo import require_musa
from phymeo.builders.mujoco_compiler import compile_mujoco_xml


def _score(model, starts, actor, args):
    actor.eval()
    _, success, report = rollout(model, starts, actor, decisions=args.decisions, repeat=args.repeat,
                                 cache=args.cache, training=False, release_curriculum=True)
    return dict(success=success, ids=[row.state_id for row in starts.rows],
                successes=sum(v is True for v in success), attempts=len(success),
                interrupted=report["numerical_interruptions"], by_code=report["numerical_interruptions_by_code"],
                diagnostic=report["release_diagnostics"])


def _contract(args, bank):
    here = Path(__file__).resolve().parent
    files = [Path(__file__), *(here / f"_panda_full_assembly_{name}.py"
                               for name in ("bank", "rollout", "reward", "ppo", "storage")),
             here / "_panda_release_curriculum.py", here / "panda_assembly_solver_replay.py",
             here.parent / "src/phymeo/backends/mujoco_musa_resident.py",
             here.parent / "src/phymeo/backends/mujoco_tyx/_resident_mask_kernels.py"]
    return dict(schema="panda-release-study-v1", reset_bank=bank.digest, initial_actor=args.sha256,
                sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                **{key:getattr(args, key) for key in ("worlds", "decisions", "repeat", "seed",
                      "demonstration_epochs", "updates", "epochs", "minibatch", "lr", "per_split")},
                gate="two final PPO checkpoints each succeed on at least 80% of all distinct held-out starts with zero interruptions",
                training="state-only 16-motor policy; PPO on physical rollouts; warm start reported separately")


def run(args):
    if min(args.worlds, args.decisions, args.repeat, args.per_split, args.epochs, args.minibatch) < 1:
        raise ValueError("positive rollout dimensions required")
    if args.updates < 2 or args.demonstration_epochs < 0 or args.lr <= 0:
        raise ValueError("need at least two PPO checkpoints, nonnegative demonstration epochs and positive lr")
    if args.repeat != 8 or args.demonstration_epochs > 400:
        raise ValueError("this study uses eight substeps per decision and up to 400 demonstration epochs")
    require_musa()
    torch.musa.set_device(0)
    torch.set_num_threads(1)
    _seed(args.seed)
    bank = build_release_bank(args.scene, args.trace, args.eval_trace, train_summary=args.summary,
                              eval_summary=args.eval_summary, per_split=args.per_split, seed=args.seed)
    compiled = compile_mujoco_xml(args.scene.read_text(encoding="utf8"), require_asset=False)
    contract = _contract(args, bank)
    dev = _batch(bank, "train", range(len(bank.train)), 0, "training-diagnostic")
    blind = bank.validation(len(bank.holdout), seed=args.seed + 100_000)
    with _writer(args.out):
        store = AssemblyStorage(args.out, budget_bytes=256 << 20, keep_full=4)
        store.write_json("config.json", contract)
        store.write_json("bank.json", bank.manifest)
        actor = AssemblyActorCritic().to("musa:0")
        optimizer = torch.optim.Adam(actor.parameters(), lr=args.lr)
        sampler = AssemblySampler(bank, mode="sgs", seed=args.seed)
        saved = store.load("release")
        last = 0
        if saved is None:
            initial = load_pinned(args.checkpoint, args.sha256)
            if initial["contract"]["schema"] != "panda-full-assembly-study-v2":
                raise ValueError("expected the original compatible full-assembly policy")
            actor.load_state_dict(initial["actor"])
            baseline = _score(compiled, dev, actor, args)
            print("initial train-start successes", baseline["successes"], "/", baseline["attempts"], flush=True)
            demo = None
            if args.demonstration_epochs:
                demo = initialize_release_actor(actor, args.scene, args.trace, train_summary=args.summary,
                                                repeat=args.repeat, epochs=args.demonstration_epochs, seed=args.seed)
            # Noise is specified in normalized motor-action units. Bound micro-motion
            # for seated arms while allowing greater jaw exploration after the warm start.
            with torch.no_grad():
                actor.log_std[:14].fill_(-3.5)
                actor.log_std[14:].fill_(-2.)
            after = _score(compiled, dev, actor, args) if demo is not None else baseline
            metric = dict(mode="release", update=0, initial=baseline, demonstration=demo, initialized=after)
            store.commit("release", dict(mode="release", update=0, contract=contract, sampler=sampler.snapshot(),
                         optimizer=optimizer.state_dict(), actor=actor.state_dict(), metrics=metric),
                         summary=dict(before=baseline["successes"], initialized=after["successes"],
                                      attempts=after["attempts"]))
            print("warm-start train-start successes", after["successes"], "/", after["attempts"], flush=True)
        else:
            if saved["contract"] != contract:
                raise ValueError("training checkpoint contract differs")
            actor.load_state_dict(saved["actor"])
            optimizer.load_state_dict(saved["optimizer"])
            sampler = AssemblySampler.restore(bank, saved["sampler"])
            last = saved["update"]
        for index in range(last + 1, args.updates + 1):
            _seed(args.seed + index)
            actor.train()
            batch = sampler.sample(args.worlds)
            records, success, report = rollout(compiled, batch, actor, decisions=args.decisions,
                 repeat=args.repeat, cache=args.cache, training=True, release_curriculum=True)
            if not report["active_decisions"]:
                failure = dict(update=index, report=report, reset_indices=batch.indices)
                store.preflight(len(json.dumps(failure, indent=2).encode()) + 2)
                _json(args.out / f"interrupted-before-update-{index:05}.json", failure)
                raise RuntimeError("no complete transitions available for a PPO update")
            sampler.update(batch, success)
            opt = update_policy(actor, optimizer, records, epochs=args.epochs, minibatch=args.minibatch,
                                gamma=.999, lam=.95)
            del records
            metric = dict(mode="release", update=index, training=report, optimization=opt,
                          sampled_reset_indices=list(batch.indices), success=success)
            summary = dict(successes=report["successes"], attempts=args.worlds,
                           interrupted=report["numerical_interruptions"], optimizer_steps=opt["optimizer_steps"])
            # Training length is fixed in advance. Open the holdout only for the
            # final two frozen policies. Its results never select a policy or an action.
            if index >= args.updates - 1:
                metric["holdout"] = _score(compiled, blind, actor, args)
                summary["holdout"] = metric["holdout"]["success"]
            payload = dict(mode="release", update=index, contract=contract, sampler=sampler.snapshot(),
                           optimizer=optimizer.state_dict(), actor=actor.state_dict(), metrics=metric)
            store.commit("release", payload, summary=summary)
            print("saved release", index, json.dumps(summary), flush=True)
        # Read both frozen policies and their own paired evaluation from the
        # committed, hash-bound slots, including when resuming after evaluation.
        directory = args.out / "release"
        head = json.loads((directory / HEAD).read_text())
        expected_ids = [row.state_id for row in blind.rows]
        if len(set(expected_ids)) != args.per_split:
            raise ValueError("expected distinct validation starts")
        rates = []
        for index, slot in zip((args.updates-1, args.updates), ("previous", "current"), strict=True):
            entry = head[slot]
            if entry["file"] not in SLOTS or entry["update"] != index:
                raise ValueError("expected two consecutive committed policy checkpoints")
            saved = load_pinned(directory / entry["file"], entry["sha256"])
            if saved["update"] != index or saved["contract"] != contract:
                raise ValueError("unexpected release checkpoint or study binding")
            assessment = saved["metrics"]["holdout"]
            outcomes = assessment["success"]
            if (assessment["ids"] != expected_ids or len(outcomes) != len(expected_ids)
                    or any(value is not None and type(value) is not bool for value in outcomes)):
                raise ValueError("frozen assessment does not cover the declared holdout")
            rates.append(dict(update=index, successes=outcomes.count(True), attempted=len(outcomes),
                              interruptions=outcomes.count(None), checkpoint_sha256=entry["sha256"]))
        gate = all(r["interruptions"] == 0 and 5*r["successes"] >= 4*r["attempted"] for r in rates)
        result = dict(qualified_for_full_training=gate, heldout_checkpoints=rates, bank=bank.digest)
        store.preflight(len(json.dumps(result, indent=2).encode()) + 2)
        _json(args.out/"release-gate.json", result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "trace", "summary", "eval-trace", "eval-summary", "cache", "checkpoint", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    for name, default in (("worlds",128), ("decisions",224), ("repeat",8), ("updates",3),
                          ("per-split",12), ("seed",271306), ("demonstration-epochs",100),
                          ("epochs",2), ("minibatch",512)):
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--lr", type=float, default=2e-5)
    run(parser.parse_args())
