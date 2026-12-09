"""Early convergence on the eager path and device-only predicates on graph replay."""
import os
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("worlds, iterations, bodies, reads", [(3, 0, 0, 0), (3, 1, 1, 0), (3, 2, 2, 1), (2, 8, 2, 2)])
def test_eager_stops_only_after_a_complete_iteration(worlds, iterations, bodies, reads):
    condition = pytest.importorskip("mujoco_tyx._src.solver_condition")
    stream = SimpleNamespace(is_capturing=False)
    events = []
    remaining = worlds

    def body():
        nonlocal remaining
        events.append("iteration")
        remaining -= 1

    def snapshot(*, stream):
        assert stream is wp.get_stream()
        events.append("read")
        return np.array([remaining], dtype=np.int32)

    wp = SimpleNamespace(get_stream=lambda: stream)
    condition.run_device_while(wp, None, SimpleNamespace(numpy=snapshot), iterations, body, ())
    assert events.count("iteration") == bodies
    assert events.count("read") == reads
    assert not events or events[0] == "iteration"


@pytest.mark.cuda
@pytest.mark.tyx
@pytest.mark.skipif(os.environ.get("PHYMEO_G1_TYX_CUDA") != "1", reason="requires native TYX CUDA stream Graph")
def test_replay_uses_the_current_device_counter_and_keeps_its_condition_alive(monkeypatch):
    import gc
    import weakref
    import tyx as tx
    from tyx.compat import warp as wp
    from mujoco_tyx._src import solver_condition

    if solver_condition.conditional_api(wp) != "device_predicate":
        pytest.skip("public body/set_condition API is unavailable")

    @tx.kernel(gradient="unsupported")
    def decrement(value: tx.Array[tx.i32], count: tx.Array[tx.i32]):
        for i in tx.range(1):
            value[i] = value[i] - 1
            count[i] = count[i] + 1

    stream = tx.CudaStream()
    graph = None
    try:
        with tx.use_stream(stream):
            remaining = tx.full(1, 1, tx.i32, "cuda:0")
            count = tx.zeros(1, tx.i32, "cuda:0")
            predicate = solver_condition.SolverCondition(stream.device_ordinal)
            ref = weakref.ref(predicate)
            def body():
                decrement(remaining, count, mode="cuda", stream=stream)
            body()
            stream.synchronize()
            with monkeypatch.context() as guard:
                guard.setattr(type(remaining), "numpy", lambda *a, **k: pytest.fail("condition copied to host"))
                with tx.Graph(stream=stream, mode="cuda_stream") as graph:
                    solver_condition.run_device_while(wp, predicate, remaining, 7, body, (count,))
            del predicate
            gc.collect()
            assert ref() is not None
            for initial in (3, 0, 7):
                remaining.assign(np.array([initial], dtype=np.int32))
                count.zero_()
                with monkeypatch.context() as guard:
                    guard.setattr(type(remaining), "numpy", lambda *a, **k: pytest.fail("condition copied to host"))
                    graph.replay()
                assert int(count.numpy()[0]) == initial
                assert int(remaining.numpy()[0]) == 0
            graph.destroy()
            graph = None
            gc.collect()
            assert ref() is None
    finally:
        stream.synchronize()
        if graph is not None:
            graph.destroy()
        stream.close()
