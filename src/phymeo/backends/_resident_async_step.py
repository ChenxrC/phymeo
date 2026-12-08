"""Exclusive CUDA submission lane for the ordinary resident fixed-tree law.

The owning sim adapter never exposes this batch to another writer. Both paths
use TyxWorldBatch's complete candidate kernels, acceptance validation and commit.
Only submission/completion scheduling differs; no worker thread or HOST physics
is involved. An event proves completion, not numerical acceptance.
"""

import numpy as np

from ._resident_cleanup import ReleaseStack, cleanup_failed_init
from ._world_step_layout import as_fp32


class ResidentAsyncStep:
    """Internal, exclusively owned CUDA lane; caller serializes with batch._lock."""

    def __init__(self, batch):
        batch._check_open()
        if (
            batch._mode != "cuda"
            or batch._count != 1
            or len(batch._tree_specs) != 1
            or batch._trees is None
            or batch._affine_specs
            or batch._floating_specs
            or batch._floating_affine_specs
            or batch._step_graph is not None
        ):
            raise ValueError("async lane requires one ordinary CUDA fixed tree")
        self.batch = batch
        self._resources = ReleaseStack()
        self.stream = self.event = None
        self.pending = None
        self.failed = self.closed = False
        self._drained = True
        self.submissions = self.event_waits = 0
        try:
            with batch._tx.use_runtime(batch._runtime):
                self.stream = batch._tx.cuda_stream(device=batch._runtime.device)
                self._resources.callback(self._destroy_stream)
                self.event = batch._tx.cuda_event(device=batch._runtime.device)
                self._resources.callback(self._destroy_event)
        except BaseException as error:
            cleanup_failed_init(self, error)
            raise

    def _destroy_stream(self):
        self.stream.destroy()

    def _destroy_event(self):
        self.event.destroy()

    def submit(self, h):
        b = self.batch
        with b._lock:
            b._check_open()
            if self.closed or self.failed or self.pending is not None:
                raise RuntimeError("async lane is closed, failed or already pending")
            dt = float(as_fp32(h, "physical substep", ()))
            if dt <= 0:
                raise ValueError("physical substep must be positive")
            src, dst = b._active, 1 - b._active
            for _, storage in b._tree_storages():
                storage.invalidate_diagnostics()
            try:
                with b._device(), np.errstate(all="ignore"):
                    if b._dirty:
                        b._upload(b._commands, b._held, "control")
                    for _, storage in b._tree_storages():
                        storage.upload_controls()
                    b._dirty = False
                    for _, storage in b._tree_storages():
                        storage.controls_uploaded()
                    # H2D above is synchronous. Every candidate kernel below is
                    # enqueued in this explicit stream, followed by its event.
                    self._drained = False
                    b._graph_record_stream = self.stream
                    try:
                        b._stage_step_candidate(dt, src, dst)
                    finally:
                        b._graph_record_stream = None
                    self.event.record(self.stream)
                self.pending = (src, dst)
                self.submissions += 1
            except BaseException:
                self.failed = True
                b._counts["failed_steps"] += 1
                raise

    def wait(self):
        b = self.batch
        with b._lock:
            if self.closed or self.failed or self.pending is None:
                raise RuntimeError("async lane has no waitable submission")
            src, dst = self.pending
            try:
                with b._device():
                    self.event.synchronize()
                    self.event_waits += 1
                    self._drained = True
                    if b._active != src:
                        raise RuntimeError("async input bank changed before publication")
                    status = b._read_status()
                    for _, storage in b._tree_storages():
                        storage.check_advance(status)
                # The original finalize kernel retains rejected worlds in dst.
                # No HOST read of q/qd/history/FK is necessary for this commit.
                result = {
                    row.world: bool(value) for row, value in zip(b._bindings, status, strict=True)
                }
                b._publish_step_candidate(dst, status)
                self.pending = None
                return result
            except BaseException:
                self.pending = None
                self.failed = True
                for _, storage in b._tree_storages():
                    storage.invalidate_diagnostics()
                b._counts["failed_steps"] += 1
                raise

    def close(self):
        if self.closed:
            return
        if self.pending is not None:
            raise RuntimeError("wait for the pending async submission before close")
        # A failed launch/event may have queued work. Never release its state or
        # stream until completion is established. A failed drain is retryable.
        if not self._drained:
            self.stream.synchronize()
            self._drained = True
        self._resources.close()
        self.closed = True
