"""Physical endpoint alignment, fork holdout and reversible per-world SGS bookkeeping."""
import hashlib
import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def bank_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return import_module("_panda_full_assembly_bank")


def test_stage_labels_require_next_receipt_at_this_input(bank_module):
    # The sixth endpoint has no following solve. Endpoints 0 and 1 differ only in the
    # following solve's pads. A phase transition cannot confer the following command.
    a = dict(phase=np.array(["lift", "lift", "lift", "seat", "seat", "release"]),
             part_xyz=np.zeros((6, 3)), pad_forces=np.array([[9, 9], [0, 0], [2, 3], [2, 3],
                                                            [2, 3], [2, 3]]),
             pad_up_n=np.ones(6), support_n=np.zeros(6), other_up_n=np.zeros(6),
             seat_n=np.array([0, 0, 0, 0, .8, .8]), depth_m=np.full(6, .010),
             lateral_m=np.zeros(6), tilt_rad=np.zeros(6))
    stages = bank_module._stage_indices(a, 1.)
    np.testing.assert_array_equal(stages["gripped"], [1])
    np.testing.assert_array_equal(stages["seated"], [3])
    a["seat_n"][4] = 0.
    assert not len(bank_module._stage_indices(a, 1.)["seated"])


def fixture_trace(tmp_path):
    """Small channel fixture exercises loader integrity, independent of any released trajectory."""
    n = 3
    q = np.zeros((n, 23))
    q[:, 0] = np.arange(n)
    q[:, 19] = 1.
    time = np.arange(n) * .002
    a = dict(time_s=time, phase=["initial", "lift", "lift"], model_sha256="model", qpos=q,
             qvel=np.zeros((n, 22)), contact_qpos=q[[0, 0, 1]], contact_time_s=time[[0, 0, 1]],
             arm_target_q=np.zeros((n, 14)),
             part_xyz=np.zeros((n, 3)), pad_forces=np.zeros((n, 2)))
    for name in ("pad_up_n", "support_n", "seat_n", "other_up_n", "depth_m", "lateral_m", "tilt_rad"):
        a[name] = np.zeros(n)
    path = tmp_path / "case-closed.npz"
    report = tmp_path / "case-summary.json"

    def write():
        np.savez(path, **a)
        report.write_text(json.dumps(dict(trace_sha256={"closed": hashlib.sha256(path.read_bytes()).hexdigest()},
                                          model_sha256="model", score={"success": True}, timestep_s=.002,
                                          steps_per_world=2, weight_n=1.)))

    write()
    return a, path, write, SimpleNamespace(xml_sha256="model", timestep=.002)


def test_trace_binding_and_receipt_clock(bank_module, tmp_path):
    a, path, write, scene = fixture_trace(tmp_path)
    recovered, _ = bank_module._trace(path, None, scene, 1.)
    np.testing.assert_array_equal(recovered["qpos"], a["qpos"])
    a["contact_time_s"][2] += .002
    write()
    with pytest.raises(ValueError, match="input states and times"):
        bank_module._trace(path, None, scene, 1.)
    np.savez(path, **dict(a, qpos=np.ones((3, 23))))
    with pytest.raises(ValueError, match="closed-run receipt"):
        bank_module._trace(path, None, scene, 1.)


def test_bias_uses_the_declared_reset_rotation_and_velocity(bank_module):
    q = np.zeros(23)
    q[19] = 1. + 3e-8
    v = np.arange(22, dtype=float) * .01
    def bias_at_reset(qpos, qvel):
        np.testing.assert_array_equal(qvel, v)
        assert qpos[19] == 1.
        return qpos[19] + qvel[:16]

    row = bank_module._row("test", "transport", 5, q, v, np.zeros(16), bias_at_reset)
    np.testing.assert_array_equal(row.bias, 1. + v[:16])
    assert q[19] != row.qpos[19]


@pytest.mark.parametrize("mode", ("sgs", "uniform"))
def test_sampler_all_worlds_have_unique_ids_and_checkpointed_outcomes(bank_module, mode):
    bank = bank_module.AssemblyBank(("fork", "gripped", "near"), ("nominal", "offset"), "bound", {})
    sampler = bank_module.AssemblySampler(bank, mode=mode, seed=72, history=8)
    first = sampler.sample(7)
    assert len(set(first.episode_ids)) == 7 and len(set(first.indices)) < 7
    snap = json.loads(json.dumps(sampler.snapshot()))
    replay = bank_module.AssemblySampler.restore(bank, snap)
    assert replay.sample(7).episode_ids == first.episode_ids
    assert replay.sample(7).indices == first.indices
    validation = bank.validation(7, 48)
    assert validation.rows[0] == "nominal"
    assert sorted(np.bincount(validation.indices)) == [3, 4]
    with pytest.raises(ValueError, match="outstanding"):
        replay.update(validation, [1] * 7)
    assert replay.snapshot() == snap
    with pytest.raises(ValueError):
        replay.update(first, [1])
    assert replay.snapshot() == snap
    wins = np.arange(7) % 2
    sampler.update(first, wins)
    replay.update(first, wins)
    expected_visits = np.bincount(first.indices, minlength=3)
    expected_wins = np.bincount(first.indices, weights=wins, minlength=3)
    np.testing.assert_array_equal(replay.sampler.visits, expected_visits)
    np.testing.assert_allclose(replay.sampler.rates(), expected_wins / np.maximum(1, expected_visits))
    following = replay.sample(7)
    assert following.indices == sampler.sample(7).indices
    assert not set(following.episode_ids) & set(first.episode_ids)
    assert not set(validation.episode_ids) & set(first.episode_ids)
    with pytest.raises(ValueError, match="outstanding"):
        replay.update(first, wins)
    with pytest.raises(ValueError, match="different reset bank"):
        bank_module.AssemblySampler.restore(replace(bank, digest="other"), snap)


def test_numerical_interruptions_preserve_ids_without_training_the_sampler(bank_module):
    bank = bank_module.AssemblyBank(("a", "b", "c"), ("holdout",), "id", {})
    sampler = bank_module.AssemblySampler(bank, seed=9)
    batch = sampler.sample(5)
    sampler.update(batch, [None, True, False, None, True])
    assert sampler.completed == 3 and sampler.interrupted == 2
    assert int(sampler.sampler.visits.sum()) == 3
    before = sampler.sampler.snapshot()
    following = sampler.sample(5)
    assert set(following.episode_ids).isdisjoint(batch.episode_ids)
    restored = bank_module.AssemblySampler.restore(bank, sampler.snapshot())
    assert restored.sample(5).episode_ids == following.episode_ids
    restored.update(following, [None] * 5)
    assert restored.interrupted == 7 and restored.completed == 3
    assert restored.sampler.snapshot()["buffer"] == before["buffer"]
    assert set(restored.sample(5).episode_ids).isdisjoint(following.episode_ids)


def test_sgs_and_restored_sampler_use_alphanist_probabilities(bank_module):
    bank = bank_module.AssemblyBank(("fork", "gripped", "seated"), ("original",), "abc", {})
    sampler = bank_module.AssemblySampler(bank, mode="sgs", seed=9, history=100, epsilon=.05)
    batch = sampler.sample(64)
    ids = np.asarray(batch.indices)
    assert np.all(np.bincount(ids, minlength=3) >= 2)
    wins = (ids == 2).astype(int)
    wins[np.flatnonzero(ids == 1)[::2]] = 1
    sampler.update(batch, wins)
    rates = np.bincount(ids, weights=wins, minlength=3) / np.bincount(ids, minlength=3)
    weights = .05 + np.sqrt(rates * (1 - rates))
    expected = weights / weights.sum()
    state = sampler.snapshot()
    restored = bank_module.AssemblySampler.restore(bank, state)
    for s in (sampler, restored):
        assert s.mode == "sgs" and s.sampler.mode == "alphanist"
        np.testing.assert_allclose(s.sampler.probabilities(), expected, rtol=1e-14)
    assert restored.sample(32).indices == sampler.sample(32).indices
    with pytest.raises(ValueError, match="AlphaNIST"):
        bank_module.AssemblySampler.restore(bank, dict(state, sampler=dict(state["sampler"], mode="sgs")))


def test_published_closed_endpoints_and_original_fork(bank_module):
    """Use the measured S4000 release when the original locally retained artifact is available."""
    root = Path(__file__).resolve().parents[1]
    trace = root / "artifacts/s4000-panda-grasp-insert-20261126/musa02-closed.npz"
    if not trace.is_file():
        pytest.skip("original S4000 closed trace is not included in this checkout")
    mj = pytest.importorskip("mujoco")
    scene = trace.with_name("musa02-scene.xml")
    first = bank_module.build_bank(scene, trace, per_stage=4, seed=77)
    second = bank_module.build_bank(scene, trace, per_stage=4, seed=77)
    assert first.digest == second.digest
    assert {r.stage for r in first.train} == set(bank_module.STAGES)
    assert all(r.stage == "fork" for r in first.holdout)
    model = mj.MjModel.from_xml_path(str(scene))
    data = mj.MjData(model)
    np.testing.assert_array_equal(first.holdout[0].qpos, model.key_qpos[model.key("home").id])
    assert {r.state_id for r in first.train}.isdisjoint(r.state_id for r in first.holdout)
    with np.load(trace, allow_pickle=False) as saved:
        times = [r.source_tick for r in first.train if r.source_tick is not None]
        assert len(set(times)) == 20
        for r in first.train:
            if r.source_tick is None:
                continue
            i = r.source_tick
            np.testing.assert_array_equal(r.qpos[:19], saved["qpos"][i, :19])
            np.testing.assert_allclose(r.qpos[19:], saved["qpos"][i, 19:], atol=1e-6, rtol=0.)
            np.testing.assert_array_equal(r.qvel, saved["qvel"][i])
            np.testing.assert_array_equal(r.target[:14], saved["arm_target_q"][i])
            np.testing.assert_array_equal(r.target[14:], np.zeros(2))
            assert not r.qpos.flags.writeable
    for r in (*first.train, *first.holdout):
        data.qpos[:], data.qvel[:] = r.qpos, r.qvel
        mj.mj_forward(model, data)
        np.testing.assert_allclose(r.bias, data.qfrc_bias[:16], rtol=1e-12, atol=1e-12)
