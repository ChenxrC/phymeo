"""H06: real CUDA graphs of complete fixed-tree steps, not a graph mock."""

from dataclasses import fields, is_dataclass

import numpy as np
import pytest
from test_resident_tree_step import _action, _program, _rr_model, _save, _tree

from phymeo.backends import tyx_world_batch as resident

H = 1 / 1024


def _equal(left, right):
    if is_dataclass(left):
        assert type(left) is type(right)
        for field in fields(left):
            _equal(getattr(left, field.name), getattr(right, field.name))
    elif isinstance(left, np.ndarray):
        assert left.dtype == right.dtype
        assert left.shape == right.shape
        assert left.tobytes() == right.tobytes()
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            _equal(a, b)
    else:
        assert left == right


@pytest.fixture
def cuda_only(tyx_mode):
    if tyx_mode != "cuda":
        pytest.skip("this contract requires real CUDA Graph, never interpret replay")


def _complete(batch):
    return (batch.snapshot(), batch.tree_kinematics(), batch.tree_diagnostics())


@pytest.mark.tyx
def test_graph_captures_two_complete_steps_without_advancing(cuda_only, tmp_path, monkeypatch):
    program, initial = _program(_rr_model(), delay=1)
    worlds = [(w, _tree(program, initial)) for w in (17, 42, 91)]
    with (
        resident.TyxWorldBatch(worlds, "cuda", cache_root=tmp_path) as graph,
        resident.TyxWorldBatch(worlds, "cuda", cache_root=tmp_path) as direct,
    ):
        controls = {w: _action(program, ff=(w / 128, -0.125), effort=(1, 1 / 6))
                    for w in (17, 42, 91)}
        graph.set_controls(controls)
        direct.set_controls(controls)
        before = _complete(graph)
        prepared = graph.prepare_step_graph(H)
        assert prepared["backend"] == "cuda"
        assert prepared["captured_banks"] == 2
        assert min(prepared["launch_counts"]) >= 6  # base, M/b, solve, FK, energy, gate
        assert graph.stats()["completed_steps"] == 0
        assert graph.stats()["graph_replays"] == 0
        _equal(_complete(graph), before)

        def forbidden(*args, **kwargs):
            pytest.fail("CUDA graph replay called the Python candidate builder")

        with monkeypatch.context() as patch:
            patch.setattr(graph, "_stage_step_candidate", forbidden)
            for _ in range(4):
                assert graph.step(H) == direct.step(H) == dict.fromkeys((17, 42, 91), True)
                _equal(_complete(graph), _complete(direct))
        assert graph.stats()["graph_replays"] == 4
        assert graph.stats()["step_graph"]["execution_ids"] == prepared["execution_ids"]
        _save(tmp_path, "graph-direct-complete", dict(prepared=prepared, stats=graph.stats(),
                                                       actual=_complete(graph)))


@pytest.mark.tyx
def test_real_graph_one_world_numerical_rejection_and_retry(cuda_only, tmp_path):
    program, initial = _program(_rr_model(), delay=1)
    worlds = [(w, _tree(program, initial)) for w in (7, 9, 23)]
    with (
        resident.TyxWorldBatch(worlds, "cuda", cache_root=tmp_path) as graph,
        resident.TyxWorldBatch(worlds, "cuda", cache_root=tmp_path) as direct,
    ):
        graph.prepare_step_graph(H)
        ordinary = _action(program, ff=(0.25, -0.125), effort=(1, 1 / 6))
        # Finite admitted input: the real coupled solve/coordinate gate rejects it.
        bad = _action(program, ff=(0.25, -0.125), effort=(1e30, 0))
        for batch in (graph, direct):
            batch.set_controls({7: bad, 9: ordinary, 23: ordinary})
        before = graph.snapshot()
        for _ in range(2):
            assert graph.step(H) == direct.step(H) == {7: False, 9: True, 23: True}
            assert graph.snapshot()[7] == before[7]
            _equal(_complete(graph), _complete(direct))
        failed = graph.snapshot()
        assert failed[9].tick == failed[23].tick == 2
        assert graph.tree_diagnostics()[7] is None
        for batch in (graph, direct):
            batch.set_controls({7: ordinary})
        assert graph.step(H) == direct.step(H) == {7: True, 9: True, 23: True}
        _equal(_complete(graph), _complete(direct))
        assert [graph.snapshot()[w].tick for w in (7, 9, 23)] == [1, 3, 3]
        _save(tmp_path, "graph-local-failure", dict(before=before, failed=failed,
                                                     actual=_complete(graph), stats=graph.stats()))


@pytest.mark.tyx
def test_real_graph_iteration_limit_and_require_all(cuda_only, tmp_path):
    program, initial = _program(_rr_model(), kp=(4, 8), kd=(1, 2), cap=(10, 10))
    worlds = [(7, _tree(program, initial, iterations=1)), (9, _tree(program, initial))]
    with resident.TyxWorldBatch(worlds, "cuda", cache_root=tmp_path) as batch:
        batch.prepare_step_graph(1 / 16)
        batch.set_controls(dict.fromkeys((7, 9), _action(program, ff=(0.25, 0.25))))
        before = batch.snapshot()
        with pytest.raises(resident.BatchStepRejected):
            batch.step(1 / 16, require_all=True)
        assert batch.snapshot() == before
        assert batch.step(1 / 16) == {7: False, 9: True}
        assert batch.snapshot()[7] == before[7]
        assert batch.tree_diagnostics()[9].iterations > 1


@pytest.mark.tyx
def test_replayed_candidate_late_failure_never_swaps_and_retry_is_clean(
    cuda_only, tmp_path, monkeypatch,
):
    program, initial = _program(_rr_model())
    worlds = [(7, _tree(program, initial)), (9, _tree(program, initial))]
    with (
        resident.TyxWorldBatch(worlds, "cuda", cache_root=tmp_path) as graph,
        resident.TyxWorldBatch(worlds, "cuda", cache_root=tmp_path) as direct,
    ):
        graph.prepare_step_graph(H)
        for batch in (graph, direct):
            batch.set_controls(dict.fromkeys((7, 9), _action(program, effort=(1, 1 / 6))))
        before = graph.snapshot()
        original = graph._trees.check_advance

        def fail_after_real_result(status):
            original(status)
            raise RuntimeError("after real graph result")

        with monkeypatch.context() as patch:
            patch.setattr(graph._trees, "check_advance", fail_after_real_result)
            with pytest.raises(RuntimeError, match="after real graph result"):
                graph.step(H)
        assert graph.snapshot() == before
        assert graph.step(H) == direct.step(H)
        _equal(_complete(graph), _complete(direct))


@pytest.mark.tyx
def test_graph_wrong_step_and_closed_owner_reject_before_replay(cuda_only, tmp_path):
    program, initial = _program(_rr_model())
    batch = resident.TyxWorldBatch([(7, _tree(program, initial))], "cuda", cache_root=tmp_path)
    try:
        batch.prepare_step_graph(H)
        before = batch.snapshot()
        for wrong in (H / 2, 0, float("nan")):
            with pytest.raises(ValueError):
                batch.step(wrong)
        assert batch.snapshot() == before
        assert batch.stats()["graph_replays"] == 0
    finally:
        batch.close()
    with pytest.raises(RuntimeError, match="closed"):
        batch.step(H)
    assert batch.stats()["device_owned_bytes"] == 0


@pytest.mark.tyx
def test_graph_scope_is_explicit_and_never_falls_back(cuda_only, tmp_path):
    with resident.TyxWorldBatch([(7, resident.FreeSphere(1, 0.1))], "cuda",
                               cache_root=tmp_path) as batch:
        with pytest.raises(ValueError, match="fixed.*tree"):
            batch.prepare_step_graph(H)
        assert batch.stats()["step_graph"] is None
