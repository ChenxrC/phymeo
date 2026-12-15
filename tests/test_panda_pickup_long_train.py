from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def trainer(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return import_module("panda_pickup_long_train")


def test_resume_after_latest_commit_reproduces_next_update_and_scores(trainer, monkeypatch, tmp_path):
    """No dynamics calls: exercise real CPU sampling, optimizer/RNG persistence and committed projections."""
    torch = trainer.torch
    def domain(xml, handoffs, split, group, worlds, *, batch):
        return SimpleNamespace(manifest=dict(resets_sha256=f"{split}/{group}/{batch}/{worlds}", xml_sha256="unit"),
                               worlds=worlds, split=split, group=group, batch=batch)
    calls = []
    def rollout(args, d, actor, mode):
        calls.append((d.split, d.batch, d.group, mode))
        n = args.decisions * d.worlds
        stats = dict(mean_return=1., physics_world_steps=n * args.repeat)
        if mode != "train":
            return {}, [dict(success=False, longest_loaded_dwell_s=0.) for _ in range(d.worlds)], stats
        with torch.no_grad():
            obs = torch.randn(args.decisions, d.worlds, 43)
            _, raw, logp, val = actor.sample(obs)
            reward = torch.randn(args.decisions, d.worlds)
        return dict(obs=obs, raw=raw, logp=logp, value=val, reward=reward), [], stats
    monkeypatch.setattr(trainer, "make_batch", domain)
    monkeypatch.setattr(trainer, "_rollout", rollout)

    def args(name):
        return trainer.arguments(["--out", str(tmp_path / name), "--backend", "native", "--updates", "2",
                                  "--decisions", "2", "--worlds", "2", "--repeat", "1", "--eval-worlds", "2",
                                  "--eval-every", "1", "--epochs", "1", "--minibatch", "3"])

    reference = args("reference")
    trainer.run(reference)
    ref = trainer._load(reference.out / "latest.pt")
    interrupt = args("interrupted")
    publish = trainer._json
    def crash(path, data):
        if path.name == "update-00001.json":
            raise OSError("interrupted after durable checkpoint")
        publish(path, data)
    monkeypatch.setattr(trainer, "_json", crash)
    with pytest.raises(OSError, match="interrupted after"):
        trainer.run(interrupt)
    assert trainer._load(interrupt.out / "latest.pt")["next_update"] == 2
    monkeypatch.setattr(trainer, "_json", publish)
    calls.clear()
    final = trainer.run(interrupt)
    restored = trainer._load(interrupt.out / "latest.pt")
    assert trainer._actor_hash(restored["actor"]) == trainer._actor_hash(ref["actor"])
    assert torch.equal(restored["rng"]["torch_cpu"], ref["rng"]["torch_cpu"])
    assert restored["completed_train_world_steps"] == 8
    assert restored["next_train_batch"] == 1002
    assert [(r[0], r[1]) for r in calls if r[3] == "train"] == [("train", 1001)]
    assert sum(r[0] == "select" and r[3] == "prior" for r in calls) == 2
    assert sum(r[0] == "blind" and r[3] == "candidate" for r in calls) == 2
    assert final["select"]["update"] == 1  # equal scores, earliest frozen candidate
    assert final["total_world_steps"] == 48 and not final["blind_improved"]
    assert len(list(interrupt.out.glob("update-*.json"))) == 2
    calls.clear()
    assert trainer.run(interrupt) == final and not calls
    interrupt.seed += 1
    with pytest.raises(ValueError, match="immutable result"):
        trainer.run(interrupt)


def test_writer_excludes_colliding_driver_and_reopens(trainer, tmp_path):
    with trainer._writer(tmp_path):
        with pytest.raises(RuntimeError, match="writer lock"):
            with trainer._writer(tmp_path):
                pytest.fail("second trainer acquired same directory")
    with trainer._writer(tmp_path):
        trainer._json(tmp_path / "test.json", {"complete": True})
    assert json.loads((tmp_path / "test.json").read_text(encoding="utf8"))["complete"]


def test_conditional_ppo_indexes_exact_rollout_history(trainer):
    torch = trainer.torch
    student = trainer.HERE / "checkpoints/panda-pickup-from-reach-s4000/student.npz"
    actor = trainer.ResidualPickupActorCritic.from_student(student, "cpu", arm_std=.01, finger_std=.10, arm_rho=.8)
    torch.manual_seed(9384)
    obs = torch.randn(3, 2, 43)
    prev = torch.zeros(2, 16)
    rows = {k: [] for k in ("raw", "prev_raw", "has_prev", "logp", "value")}
    with torch.no_grad():
        for i in range(len(obs)):
            valid = torch.full((2,), i > 0)
            _, raw, logp, value = actor.sample(obs[i], prev_raw=prev, has_prev=valid)
            for k, x in (("raw", raw), ("prev_raw", prev), ("has_prev", valid), ("logp", logp), ("value", value)):
                rows[k].append(x)
            prev = raw
    records = dict(obs=obs, reward=torch.randn(3, 2), **{k: torch.stack(v) for k, v in rows.items()})
    # A frozen learning rate isolates the old/new conditional-density replay under shuffled minibatches.
    opt = torch.optim.Adam(actor.parameters(), lr=0.)
    metrics = trainer.update_policy(torch, actor, opt, records, epochs=1, minibatch=2)
    assert metrics["approx_kl"] == pytest.approx(0., abs=1e-6)
    assert metrics["training_clip_fraction"] == 0.
    records["prev_raw"][1] = 0.
    with pytest.raises(ValueError, match="conditional history"):
        trainer.update_policy(torch, actor, opt, records)


def test_continuation_keeps_adam_rng_schedule_and_mixed_counts(trainer, monkeypatch, tmp_path):
    torch = trainer.torch
    stop = {"at_batch": 1001}
    trained = []
    def domain(xml, handoffs, split, group, worlds, *, batch):
        if split == "train" and batch == stop["at_batch"]:
            raise InterruptedError("simulated stop before next rollout")
        return SimpleNamespace(worlds=worlds, manifest=dict(valid_reset_count=worlds, xml_sha256="scene",
                               resets_sha256=f"{split}-{group}-{batch}-{worlds}"), batch=batch)
    def rollout(args, d, actor, mode):
        stats = dict(mean_return=0., physics_world_steps=d.worlds*args.decisions*args.repeat)
        if mode != "train":
            return {}, [dict(success=False, longest_loaded_dwell_s=0.) for _ in range(d.worlds)], stats
        with torch.no_grad():
            obs = torch.randn(args.decisions, d.worlds, 43)
            _, raw, logp, value = actor.sample(obs)
            rewards = torch.randn_like(value)
        trained.append((d.batch, d.worlds))
        return dict(obs=obs, raw=raw, logp=logp, value=value, reward=rewards), [], stats
    monkeypatch.setattr(trainer, "make_batch", domain)
    monkeypatch.setattr(trainer, "_rollout", rollout)
    def args(name, width):
        return trainer.arguments(["--backend", "native", "--out", str(tmp_path/name), "--worlds", str(width),
                                  "--updates", "3", "--eval-every", "1", "--eval-worlds", "2", "--decisions", "2",
                                  "--repeat", "1", "--minibatch", "3", "--epochs", "1"])
    p = args("parent", 2)
    with pytest.raises(InterruptedError):
        trainer.run(p)
    parent_file = p.out / "latest.pt"
    parent = trainer._load(parent_file)
    child = args("child", 4)
    child.continue_from, child.parent_sha256 = parent_file, trainer.sha(parent_file)
    with pytest.raises(InterruptedError):
        trainer.run(child)
    boundary = trainer._load(child.out / "latest.pt")
    assert trainer._actor_hash(boundary["actor"]) == trainer._actor_hash(parent["actor"])
    assert torch.equal(boundary["rng"]["torch_cpu"], parent["rng"]["torch_cpu"])
    assert boundary["rng"]["python"] == parent["rng"]["python"]
    assert boundary["rng"]["numpy"] == parent["rng"]["numpy"]
    assert boundary["optimizer"]["param_groups"] == parent["optimizer"]["param_groups"]
    for idx, values in parent["optimizer"]["state"].items():
        for key, expected in values.items():
            assert torch.equal(boundary["optimizer"]["state"][idx][key], expected)
    assert not (child.out / "update-00001.json").exists()
    assert (child.out / "parent-evaluations/selection-00001.json").exists()
    p.out.rename(tmp_path/"parent-offline")
    stop["at_batch"] = None
    final = trainer.run(args("child", 4))
    assert trained == [(1000, 2), (1001, 4), (1002, 4)]
    assert final["training_world_steps"] == 20 and final["training_world_episodes"] == 10
    assert final["inherited_training_world_steps"] == 4 and final["child_training_world_steps"] == 16
    assert final["selected_file"] == "parent-evaluations/actor-00001.pt"
    assert final["total_world_steps"] == 68
    assert trainer._load(child.out / "latest.pt")["next_train_batch"] == 1003


def test_continuation_rejects_unrelated_contract_changes(trainer):
    name = "panda_pickup_long_train.py"
    parent = dict(worlds=32, updates=120, lr=.01, source_sha256={name: trainer.LEGACY_TRAINER_SHA, "solver": "aa"})
    current = dict(parent, worlds=4096, source_sha256={name: "new-trainer", "solver": "aa"})
    trainer._parent_contract(parent, current)
    for changed in (dict(lr=.2), dict(updates=121), dict(source_sha256={name: "new-trainer", "solver": "bb"})):
        with pytest.raises(ValueError, match="identical remaining contracts"):
            trainer._parent_contract(parent, dict(current, **changed))


@pytest.mark.parametrize("tampered", [False, True])
def test_parent_metric_json_projection_binds_values(trainer, tmp_path, tampered):
    parent_dir, child_dir = tmp_path/"parent", tmp_path/"child"
    parent_dir.mkdir()
    child_dir.mkdir()
    old = dict(worlds=2, updates=6, decisions=2, repeat=1, eval_every=2,
               source_sha256={"panda_pickup_long_train.py": trainer.LEGACY_TRAINER_SHA})
    metric = dict(update=1, training_world_steps=4, rollout=dict(physics_world_steps=4,
                  measured={10: (.1, .2), 2: (.3, .4)}, mean_return=.125))
    state = dict(config=old, run_sha256=trainer._digest(old), last_metric=metric, next_update=2,
                 next_train_batch=1001, completed_world_episodes=2, completed_train_world_steps=4,
                 actor=dict(state={"x": trainer.torch.ones(1)}))
    latest = parent_dir/"latest.pt"
    trainer.torch.save(state, latest)
    trainer._json(parent_dir/"config.json", old)
    path = parent_dir/"update-00001.json"
    trainer._json(path, metric)
    trainer._json(path, metric)  # An existing projection also survives normal restart.
    saved = json.loads(path.read_text(encoding="utf8"))
    assert saved["rollout"]["measured"] == {"10": [.1, .2], "2": [.3, .4]}
    if tampered:
        saved["rollout"]["mean_return"] += .001
        path.write_text(json.dumps(saved), encoding="utf8")
    args = SimpleNamespace(out=child_dir, continue_from=latest, parent_sha256=trainer.sha(latest))
    child = dict(old, worlds=4, source_sha256={"panda_pickup_long_train.py": "new"})
    if tampered:
        with pytest.raises(ValueError, match="does not match the checksum-bound checkpoint"):
            trainer._import_parent(args, child)
    else:
        receipt = trainer._import_parent(args, child)
        assert receipt["parent_files"]["parent-last-update.json"] == trainer.sha(path)
