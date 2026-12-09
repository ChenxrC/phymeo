"""Capture fixed-shape Torch postprocessing on its existing simulation stream."""

from contextlib import contextmanager
from threading import Lock


class CudaPostprocess:
    """Run a zero-argument, GPU-only computation once per call, without autograd.

    Call `run()` on the supplied non-default Torch CUDA stream. The first call
    executes eagerly to warm operators. The second records one CUDA graph and
    replays it once. Subsequent calls replay without invoking Python. With
    `enabled=False`, every call executes the same closure eagerly.

    Keep captured buffers, shapes, devices and Python control flow fixed.
    Refresh inputs in place on the producer stream before calling. The closure
    may allocate fixed-shape temporaries and return CUDA tensors, tuples, lists,
    dictionaries of tensors, or None. Python side effects only occur when the
    closure itself runs. The graph owns its result buffers: clone an output
    before the next run if it must survive, including for a concurrent viewer.
    A consumer on another stream must wait for the producer's event.

    Counters describe successful submissions. An eager, capture or replay
    failure invalidates this instance; dispose of it with `close()`. A failed
    eager submission can already have changed device state. This wrapper never
    retries the closure. Close before destroying the stream or recycling the
    inputs. It waits only for work on this producer stream.
    """

    def __init__(self, compute, *, stream, enabled=True):
        if not callable(compute):
            raise TypeError("compute must be callable without arguments")
        if type(enabled) is not bool:
            raise TypeError("enabled must be bool")
        import torch

        if not isinstance(stream, torch.cuda.Stream) or stream.cuda_stream in (0, 1, 2):
            raise ValueError("a non-default Torch CUDA stream is required")
        self._torch = torch
        self._stream = stream
        self._compute = compute
        self._enabled = enabled
        self._lock = Lock()
        self._closed = False
        self._failed = False
        self._capture_open = False
        self._graph = None
        self._output = None
        self._eager_steps = self._captures = self._replays = 0

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("concurrent run or close on the same CUDA postprocess")
        try:
            yield
        finally:
            self._lock.release()

    def _check_output(self, value):
        if value is None:
            return
        if self._torch.is_tensor(value):
            if value.device != self._stream.device:
                raise ValueError("postprocess outputs must stay on the configured CUDA device")
            return
        if isinstance(value, dict):
            value = value.values()
        elif not isinstance(value, (tuple, list)):
            raise TypeError("postprocess outputs must be CUDA tensors, tensor containers, or None")
        for part in value:
            self._check_output(part)

    def _capture(self):
        # torch.cuda.graph.__enter__ synchronizes the whole device and flushes
        # allocator caches. A concurrent viewer owns a separate stream.
        graph = self._graph = self._torch.cuda.CUDAGraph()
        graph.capture_begin(capture_error_mode="thread_local")
        self._capture_open = True
        try:
            self._output = self._compute()
            self._check_output(self._output)
        except BaseException as failure:
            try:
                graph.capture_end()
                self._capture_open = False
            except BaseException as cleanup:
                failure.add_note(f"CUDA capture_end also failed: {cleanup}")
            raise
        graph.capture_end()
        self._capture_open = False
        self._captures += 1

    def run(self):
        """Submit one logical step and return its borrowed device result."""
        with self._exclusive():
            if self._closed or self._failed:
                raise RuntimeError("CUDA postprocess is closed or failed")
            cuda = self._torch.cuda
            current = cuda.current_stream()
            if current.device != self._stream.device or current.cuda_stream != self._stream.cuda_stream:
                raise RuntimeError("run requires the supplied non-default stream to be current")
            if cuda.is_current_stream_capturing():
                raise RuntimeError("cannot run inside an existing CUDA capture")
            try:
                with self._torch.no_grad():
                    if not self._enabled or self._eager_steps == 0:
                        output = self._compute()
                        self._check_output(output)
                        self._eager_steps += 1
                        return output
                    if self._graph is None:
                        self._capture()
                    self._graph.replay()
                    self._replays += 1
                    return self._output
            except BaseException:
                self._failed = True
                raise

    def stats(self):
        return dict(enabled=self._enabled, eager_steps=self._eager_steps,
                    captures=self._captures, replays=self._replays)

    def close(self):
        """Release the graph and its buffer owners. May be called from another thread after run returns."""
        with self._exclusive():
            if self._closed:
                return
            cuda = self._torch.cuda
            with cuda.device(self._stream.device), cuda.stream(self._stream):
                if cuda.is_current_stream_capturing():
                    if not self._capture_open:
                        raise RuntimeError("cannot close inside someone else's CUDA capture")
                    self._graph.capture_end()
                self._capture_open = False
                self._failed = True
                self._stream.synchronize()
                if self._graph is not None:
                    self._graph.reset()
                    self._graph = None
                self._output = self._compute = None
                self._closed = True
