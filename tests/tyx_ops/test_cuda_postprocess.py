from threading import Thread

import pytest

from phymeo.training import CudaPostprocess


@pytest.fixture
def gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("a CUDA GPU is required")
    return torch


@pytest.mark.parametrize("enabled", [False, True])
def test_steps_consume_current_inputs_exactly_once_and_return_borrowed_outputs(gpu, enabled):
    torch = gpu
    stream = torch.cuda.Stream()
    calls = []
    with torch.cuda.stream(stream):
        delta = torch.zeros(3, device=stream.device)
        total = torch.zeros_like(delta)

        def compute():
            calls.append((torch.cuda.is_current_stream_capturing(), torch.is_grad_enabled()))
            total.add_(delta)
            return {"value": (total.square(),)}

        processor = CudaPostprocess(compute, stream=stream, enabled=enabled)
        snapshots = []
        returned = []
        for value in (1, 2, 4):
            delta.fill_(value)
            result = processor.run()["value"][0]
            returned.append(result)
            snapshots.append(result.clone())
        assert [row.tolist() for row in snapshots] == [[1]*3, [9]*3, [49]*3]
        assert processor.stats() == {
            "enabled": enabled, "eager_steps": 1 if enabled else 3,
            "captures": int(enabled), "replays": 2 if enabled else 0,
        }
        if enabled:
            assert returned[1] is returned[2]
            assert calls == [(False, False), (True, False)]
        else:
            assert calls == [(False, False)] * 3
    processor.close()
    processor.close()
    with pytest.raises(RuntimeError, match="closed"):
        processor.run()


def test_rejects_wrong_stream_and_external_capture_before_invoking_compute(gpu):
    torch = gpu
    with pytest.raises(ValueError, match="non-default"):
        CudaPostprocess(lambda: None, stream=torch.cuda.default_stream())
    stream = torch.cuda.Stream()
    processor = CudaPostprocess(lambda: None, stream=stream)
    with pytest.raises(RuntimeError, match="current"):
        processor.run()
    with torch.cuda.stream(stream):
        value = torch.zeros(1, device=stream.device)
        outer = torch.cuda.CUDAGraph()
        outer.capture_begin(capture_error_mode="thread_local")
        try:
            value.add_(1)
            with pytest.raises(RuntimeError, match="capture"):
                processor.run()
        finally:
            outer.capture_end()
        outer.reset()
    assert processor.stats()["eager_steps"] == 0
    processor.close()


def test_failed_capture_is_discarded_and_never_executed_eagerly_again(gpu):
    torch = gpu
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        total = torch.zeros(1, device=stream.device)

        def fail_after_recording_a_write():
            total.add_(1)
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("reject this captured computation")

        processor = CudaPostprocess(fail_after_recording_a_write, stream=stream)
        processor.run()
        with pytest.raises(ValueError, match="reject this"):
            processor.run()
        with pytest.raises(RuntimeError, match="failed"):
            processor.run()
        assert total.item() == 1
        assert processor.stats() == dict(enabled=True, eager_steps=1, captures=0, replays=0)
    processor.close()


def test_independent_viewer_stream_and_no_global_capture_helpers(gpu, monkeypatch):
    torch = gpu
    producer = torch.cuda.Stream()
    viewer = torch.cuda.Stream()
    with torch.cuda.stream(viewer):
        pixels = torch.zeros(1, device=viewer.device)
    errors = []

    def render():
        try:
            with torch.cuda.stream(viewer):
                pixels.add_(2)
                viewer.synchronize()
        except BaseException as exc:
            errors.append(exc)

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected whole-device synchronization or allocator flush")

    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    monkeypatch.setattr(torch.cuda, "empty_cache", forbidden)
    with torch.cuda.stream(producer):
        state = torch.zeros(1, device=producer.device)

        def compute():
            state.add_(3)
            if torch.cuda.is_current_stream_capturing():
                worker = Thread(target=render)
                worker.start()
                worker.join(timeout=5)
                assert not worker.is_alive()

        processor = CudaPostprocess(compute, stream=producer)
        try:
            processor.run()
            processor.run()
            assert not errors
            assert state.item() == 6 and pixels.item() == 2
        finally:
            processor.close()
