"""Full-state restore must retain the same native CUDA graphs and physical bytes."""

from dataclasses import replace
from types import MappingProxyType

import pytest
from test_device_graph import H, _models


@pytest.mark.tyx
def test_graph_checkpoint_restore_replay_and_cross_owner_rejection(tyx_mode, tmp_path):
    from phymeo.sim._device_graph import DeviceGraphBatch

    if tyx_mode != "cuda":
        pytest.skip("real CUDA Graph required")
    models, controls = _models(tmp_path)
    options = dict(timestep=H, joint_limits="metadata_only", cache_root=tmp_path)
    with (DeviceGraphBatch(models, **options) as graph,
          DeviceGraphBatch(models, **options) as other):
        initial = graph.checkpoint()
        initial_restored = graph.restore(initial)
        assert all(frame.tick == 0 and frame.requested_dt_s is None and frame.effective_dt_s is None
                   for frame in initial_restored.values())
        graph.advance(controls)
        saved = graph.checkpoint()
        ids = graph.diagnostics()["batch"]["step_graph"]["execution_ids"]
        future = graph.advance(controls)
        with pytest.raises(ValueError, match="runtime"):
            other.restore(saved)
        restored = graph.restore(saved)
        assert all(frame.generation == 2 and frame.tick == 1 for frame in restored.values())
        assert ids == graph.diagnostics()["batch"]["step_graph"]["execution_ids"]
        replay = graph.advance(controls)
        for world in replay.frames:
            a, b = replay.frames[world], future.frames[world]
            assert (a.tick, a.time_s) == (b.tick, b.time_s)
            for name in ("q", "qd", "drive_effort", "generalized_applied"):
                assert getattr(a, name).tobytes() == getattr(b, name).tobytes()
        with pytest.raises(ValueError, match="generation"):
            graph.restore(saved)


@pytest.mark.tyx
@pytest.mark.parametrize("changed", ["time", "control"])
def test_graph_checkpoint_forgery_rejects_before_any_device_restore(tyx_mode, tmp_path, monkeypatch, changed):
    from phymeo.sim._device_graph import DeviceGraphBatch

    if tyx_mode != "cuda":
        pytest.skip("real CUDA Graph required")
    models, controls = _models(tmp_path)
    with DeviceGraphBatch(models, timestep=H, joint_limits="metadata_only", cache_root=tmp_path) as graph:
        graph.advance(controls)
        saved = graph.checkpoint()
        graph.advance(controls)
        before = graph.read_frames()
        if changed == "time":
            frames = dict(saved.frames)
            frames[17] = replace(frames[17], time_s=frames[17].time_s + H)
            forged = replace(saved, frames=MappingProxyType(frames))
        else:
            physical = dict(saved.physical)
            held = list(physical[17].control)
            row = list(held[0])
            row[2] += .125  # Held feedforward: valid shape, different physical continuation.
            held[0] = tuple(row)
            physical[17] = replace(physical[17], control=tuple(held))
            forged = replace(saved, physical=MappingProxyType(physical))

        with monkeypatch.context() as patch:
            def forbidden(*args, **kwargs):
                raise AssertionError("unsigned checkpoint reached physical restore")

            patch.setattr(graph._batch, "restore", forbidden)
            with pytest.raises(ValueError, match="issued|modified|signed"):
                graph.restore(forged)
        assert not graph.needs_reset
        assert all(graph.read_frames()[w] is before[w] for w in before)
        # A rejected forgery must not revoke the authentic original.
        restored = graph.restore(saved)
        assert all(frame.tick == 1 and frame.time_s == H for frame in restored.values())


def test_checkpoint_seal_covers_nested_history_and_does_not_retain_released_snapshots():
    import gc
    import weakref

    from phymeo.sim._device_graph import GraphBatchCheckpoint, _CheckpointSeals

    history = {17: {"history": ((1., 2., 3.),), "control": ((.1, .2, .3),)}}
    original = GraphBatchCheckpoint("owner", 0, MappingProxyType({}), MappingProxyType(history))
    seals = _CheckpointSeals()
    seals.issue(original)
    seals.verify(original)
    with pytest.raises(ValueError, match="issued"):
        seals.verify(replace(original))
    history[17]["history"] = ((1., 2., 4.),)
    with pytest.raises(ValueError, match="modified"):
        seals.verify(original)
    reference = weakref.ref(original)
    del original
    gc.collect()
    assert reference() is None
    assert len(seals._issued) == 0
