"""Paired SGS / uniform sparse PPO for two turns of an engaged screw on MUSA."""

import argparse
import hashlib
from pathlib import Path
import time

import torch

from _panda_full_assembly_bank import AssemblySampler, _batch
from _panda_full_assembly_ppo import AssemblyActorCritic, update_policy
from _panda_full_assembly_storage import AssemblyStorage
from _panda_multiturn_scene import build_multiturn_scene
from _panda_screw_sgs_bank import build_screw_bank
from _panda_screw_sgs_rollout import CRITERIA, rollout
from panda_full_assembly_train import _seed
from panda_pickup_long_train import _restore_rng, _rng, _writer
from panda_state_ppo import require_musa
from phymeo.builders.mujoco_compiler import compile_mujoco_xml


def load_scene(directory, training):
    return build_multiturn_scene(directory / "scene.xml", directory / "closed.npz",
                                 directory / "summary.json", training_source=training)


def actor_hash(policy):
    digest = hashlib.sha256()
    for name, tensor in sorted(policy.actor.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def contract_for(args, bank):
    here = Path(__file__).resolve().parent
    sources = [Path(__file__).resolve(), *(here / name for name in (
        "_panda_screw_sgs_bank.py", "_panda_screw_sgs_rollout.py", "_panda_multiturn_scene.py",
        "_panda_thread_guide.py", "_panda_full_assembly_bank.py", "_panda_assembly_sgs.py",
        "_panda_full_assembly_ppo.py", "_panda_ppo_reach.py", "_panda_pickup_rl_actor.py",
    )), *(here.parent / "src/phymeo/backends" / name for name in (
        "mujoco_musa_resident.py", "mujoco_tyx/_control_kernels.py", "mujoco_tyx/_resident_mask_kernels.py",
    ))]
    return dict(schema="panda-screw-paired-sgs-v1", bank=bank.digest, criteria=CRITERIA,
                initialization="fresh shared random actor; independent Adam per sampling method",
                reward="one binary award for absolute target dwell; zero control cost",
                sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                **{k: getattr(args, k) for k in ("worlds", "decisions", "repeat", "epochs", "minibatch",
                                                 "seed", "lr", "gamma", "lam", "eval_every", "null_controls")})


def train_update(args, mode, index, bank, train_model, blind_model, contract, store, saved):
    start = time.monotonic()
    _seed(args.seed)
    policy = AssemblyActorCritic().to("musa:0")
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    sampler = AssemblySampler(bank, mode=mode, seed=args.seed)
    if saved:
        policy.load_state_dict(saved["actor"])
        optimizer.load_state_dict(saved["optimizer"])
        sampler = AssemblySampler.restore(bank, saved["sampler"])
        _restore_rng(saved["rng"], "musa")
    _seed(args.seed+index)
    before = actor_hash(policy)
    prior = sampler.sampler.probabilities().tolist()
    batch = sampler.sample(args.worlds)
    print(f"start mode={mode} update={index} worlds={len(batch.rows)} "
          f"decisions={args.decisions} repeat={args.repeat} actor={before[:12]}", flush=True)
    records, outcomes, report = rollout(train_model, batch, policy, decisions=args.decisions,
                                       repeat=args.repeat, cache=args.cache, training=True)
    opt = update_policy(policy, optimizer, records, epochs=args.epochs, minibatch=args.minibatch,
                        gamma=args.gamma, lam=args.lam)
    del records
    after = actor_hash(policy)
    if before == after or not opt["optimizer_steps"]:
        raise RuntimeError("no measured update to actor weights")
    sampler.update(batch, outcomes)
    posterior = sampler.sampler.probabilities().tolist()
    result = dict(update=index, mode=mode, training=report, optimization=opt,
                  sampled_reset_indices=list(batch.indices), outcomes=outcomes,
                  reset_p_before=prior, reset_p_after=posterior, actor_before=before, actor_after=after)
    summary = dict(worlds=len(outcomes), successes=outcomes.count(True), interrupted=outcomes.count(None),
                   active_decisions=opt["samples"], optimizer_steps=opt["optimizer_steps"],
                   reset_tv_from_uniform=.5*sum(abs(p-1/len(posterior)) for p in posterior),
                   actor_before=before, actor_after=after)
    if index % args.eval_every == 0:
        validation = bank.validation(len(bank.holdout), seed=args.seed+100000)
        policy.eval()
        _, passed, metrics = rollout(blind_model, validation, policy, decisions=args.decisions,
                                    repeat=args.repeat, cache=args.cache, training=False)
        result["held_out_zero_turn"] = dict(training_scene_used=False, report=metrics,
                                            ids=[row.state_id for row in validation.rows], outcomes=passed)
        summary["held_out"] = dict(success=passed.count(True), attempted=len(passed), interrupted=passed.count(None))
    seconds = (saved["training_seconds"] if saved else 0.) + time.monotonic()-start
    summary["training_seconds"] = seconds
    store.commit(mode, dict(update=index, mode=mode, contract=contract, training_seconds=seconds,
                            metrics=result, actor=policy.state_dict(), optimizer=optimizer.state_dict(),
                            sampler=sampler.snapshot(), rng=_rng("musa")), summary=summary)
    print(f"saved {mode} update={index} summary={summary}", flush=True)


def check_untrained_controls(args, bank, compiled, store, contract):
    path = store.root / "null-controls.json"
    if path.exists():
        import json
        if json.loads(path.read_text())["contract"] != contract:
            raise ValueError("null controls were measured under another contract")
        return
    # Run each reset once under both controls, independently from training and sampling.
    policy = AssemblyActorCritic().to("musa:0").eval()
    results = {}
    for split, rows, model in zip(("train", "holdout"), (bank.train, bank.holdout), compiled, strict=True):
        batch = _batch(bank, split, range(len(rows)), 0, "controls")
        for control in ("zero_action", "hold_reset"):
            _, outcomes, report = rollout(model, batch, policy, decisions=args.decisions, repeat=args.repeat,
                                          cache=args.cache, training=False, evaluation_control=control)
            results[f"{split}/{control}"] = dict(states=[r.state_id for r in rows],
                                                  outcomes=outcomes, report=report)
    store.write_json("null-controls.json", dict(contract=contract, results=results))


def train(args):
    if min(args.worlds, args.decisions, args.repeat, args.epochs, args.minibatch,
           args.updates, args.eval_every, args.storage_mib) < 1 or not (0 < args.lr < 1):
        raise ValueError("invalid training dimensions or learning rate")
    require_musa()
    torch.musa.set_device(0)
    torch.set_num_threads(1)
    train_scene, blind_scene = load_scene(args.train_dir, True), load_scene(args.blind_dir, False)
    bank = build_screw_bank(train_scene, blind_scene, seed=args.seed)
    compiled = [compile_mujoco_xml(scene.xml, require_asset=False) for scene in (train_scene, blind_scene)]
    contract = contract_for(args, bank)
    print(f"device={torch.musa.get_device_name(0)} bank={bank.digest} "
          f"train_resets={len(bank.train)} blind_resets={len(bank.holdout)}", flush=True)
    with _writer(args.out):
        store = AssemblyStorage(args.out, budget_bytes=args.storage_mib << 20)
        modes = ("sgs", "uniform")
        for mode in modes:
            saved = store.load(mode)
            if saved and (saved["mode"] != mode or saved["contract"] != contract):
                raise ValueError("checkpoint belongs to another paired study")
        store.write_json("bank.json", bank.manifest)
        store.write_json("config.json", contract)
        for index in range(1, args.updates+1):
            for mode in modes:
                saved = store.load(mode)
                if saved and saved["update"] >= index:
                    continue
                train_update(args, mode, index, bank, *compiled, contract, store, saved)
            if index == 1 and args.null_controls:
                check_untrained_controls(args, bank, compiled, store, contract)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train-dir", "blind-dir", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--null-controls", action="store_true",
                   help="After the first matched pair, also evaluate unchanged targets and zero actions.")
    for name, default in (("worlds", 4096), ("decisions", 450), ("repeat", 20), ("updates", 8),
                          ("eval-every", 1), ("minibatch", 1024), ("epochs", 3),
                          ("storage-mib", 256), ("seed", 271511)):
        p.add_argument("--"+name, type=int, default=default)
    p.add_argument("--lr", type=float, default=.0001)
    p.add_argument("--gamma", type=float, default=.999)
    p.add_argument("--lam", type=float, default=.95)
    train(p.parse_args())
