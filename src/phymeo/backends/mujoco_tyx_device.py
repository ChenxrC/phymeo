"""Resident MuJoCo-TYX transactions using public TYX buffers and one Graph.

State is committed on device only after structural checks. The fixed native
workspace is scratch; rejection leaves the live state (including warmstart and
activation) untouched. Independent checkpoints are explicit device copies.
"""

from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np

from ..core.articulation import ArticulationState
from ..core.device_state import (
    DeviceArticulationInputs,
    DeviceArticulationState,
    DeviceStepReport,
)
from ..core.result import StepReport, StepResult
from ._mujoco_gpu import _HOST_LOCK, _INPUT_FIELDS, _STATE_FIELDS

_REASONS = {
    1: "non-finite device input state", 2: "non-finite device control input",
    3: "device quaternion must have unit length", 4: "non-finite candidate state",
    5: "contact/constraint capacity reached", 6: "candidate time did not advance by one step",
}


@dataclass(frozen=True)
class DeviceCheckpoint:
    execution: object
    state: dict
    inputs: dict


def _field_batches(table, widths):
    # TYX CUDA range indices are signed 32-bit. Packing several large, valid
    # arrays into one rectangular launch must not wrap its thread count.
    width = max(widths)
    limit = (2**31 - 1) // width
    if not limit:
        raise ValueError("a flattened device field exceeds the TYX int32 extent")
    if len(widths) <= limit:
        return ((table, len(widths), width),)
    batches = []
    for start in range(0, len(widths), limit):
        stop = min(start + limit, len(widths))
        batches.append((table[start:stop], stop - start, max(widths[start:stop])))
    return tuple(batches)


class MuJoCoTyxDeviceExecution:
    def __init__(self, solver):
        from . import _device_transaction_kernels as kernels

        self.solver, self.model = solver, solver.model
        self.tx, self.stream = solver._tx, solver._stream
        self._kernels = kernels
        self._generation = 0
        self._closed = False
        self.graph = None
        self._frame_graph = None
        self._frame_length = 0
        tx = self.tx
        with self._scope():
            # The solver's persistent workspace is never exposed as live state.
            # Initial snapshots already validated during model preparation.
            self._state = {key: tx.clone(getattr(solver._data, key)) for key in _STATE_FIELDS}
            self._inputs = {key: tx.clone(getattr(solver._data, key)) for key in _INPUT_FIELDS}
            self._safe = {key: tx.clone(value) for key, value in (self._state | self._inputs).items()}
            self.status = tx.zeros((4,), dtype=tx.i32, device=solver._device)
            self.counts = tx.zeros((4,), dtype=tx.i64, device=solver._device)
            self._restore_mask = tx.zeros((self.model.nworld,), dtype=tx.bool1, device=solver._device)
            self._qstarts = tx.array(np.asarray(self.model.quaternion_starts, dtype=np.int32),
                                    dtype=tx.i32, device=solver._device)
            self._mstarts = tx.array(np.arange(self.model.nmocap, dtype=np.int32) * 4,
                                    dtype=tx.i32, device=solver._device)
            self._flat_state = {k: self._flat(v) for k, v in self._state.items()}
            self._flat_inputs = {k: self._flat(v) for k, v in self._inputs.items()}
            self._flat_safe = {k: self._flat(v) for k, v in self._safe.items()}
            self._flat_work = {k: self._flat(getattr(solver._data, k))
                               for k in _STATE_FIELDS + _INPUT_FIELDS}
            # State rows come first, so the output check and commit can use the
            # same descriptors without touching controls. 'time' is always present.
            fields = []
            widths = []
            for name, live in (self._flat_state | self._flat_inputs).items():
                if live.size and name != "eq_active":
                    fields.append(kernels.FloatField(live=live, safe=self._flat_safe[name],
                                                     work=self._flat_work[name],
                                                     input_error=1 if name in self._state else 2))
                    widths.append(live.size)
            state_count = sum(bool(v.size) for v in self._flat_state.values())
            table = tx.Array(fields, dtype=kernels.FloatField, device=solver._device)
            self._all_batches = _field_batches(table, widths)
            self._state_batches = _field_batches(table, widths[:state_count])
            # Warm compilation, including all checks, outside CUDA capture.
            self._record()
            self.stream.synchronize()
            for key, value in self._state.items():
                value.assign(self._safe[key])
            self.status.zero_()
            self.counts.zero_()
            self.graph = tx.Graph(stream=self.stream, mode="cuda_stream")
            try:
                with self.graph:
                    self._record()
            except BaseException:
                self.graph.destroy()
                self.graph = None
                raise
            self.stream.synchronize()
        self.state = DeviceArticulationState(self, self._state)
        self.inputs = DeviceArticulationInputs(self, self._inputs)

    def _scope(self):
        stack = ExitStack()
        stack.enter_context(_HOST_LOCK)
        stack.enter_context(self.tx.use_device(self.solver._device))
        stack.enter_context(self.tx.use_stream(self.stream))
        return stack

    def _flat(self, value):
        if value.dtype == self.tx.bool1:
            return value.reshape((value.size,))
        return value.view(self.tx.f32).flatten()

    def _prepare(self, status):
        """Copy validated live state into scratch, for either step or observations."""
        k = self._kernels
        k.reset_status(status, mode="cuda")
        for table, count, width in self._all_batches:
            k.check_fields(table, count, width, False, status, mode="cuda")
        if self._qstarts.size:
            k.check_quaternions(self._state["qpos"], self._qstarts, status, 3, mode="cuda")
        if self._mstarts.size:
            values = self._inputs["mocap_quat"].view(self.tx.f32).reshape((self.model.nworld, -1))
            k.check_quaternions(values, self._mstarts, status, 3, mode="cuda")
        for table, _, width in self._all_batches:
            k.prepare_fields(table, width, status, mode="cuda")
        switches = self._flat_inputs["eq_active"]
        if switches.size:
            k.prepare_bool(switches, self._flat_safe["eq_active"], self._flat_work["eq_active"], status, mode="cuda")

    def _record(self):
        k, d = self._kernels, self.solver._data
        self._prepare(self.status)
        # Record the selected provider's step into the same GPU transaction.
        self.solver._mjw.step(self.solver._device_model, d)
        for table, count, width in self._state_batches:
            k.check_fields(table, count, width, True, self.status, mode="cuda")
        if self._qstarts.size:
            k.check_quaternions(d.qpos, self._qstarts, self.status, 3, mode="cuda")
        k.check_output(self._state["time"], d.time, self.model.timestep,
                       d.nacon, d.nefc, d.solver_niter, self.solver._contact_rejection_count, self.solver._constraint_rejection_count,
                       self.status, mode="cuda")
        for table, count, width in self._state_batches:
            k.commit_fields(table, count, width, self.status, mode="cuda")
        k.count_outcome(self.status, self.counts, mode="cuda")

    def _ensure_open(self):
        if self._closed or self.solver._closed:
            raise RuntimeError("device solver session is closed")

    def validate_binding(self, model, state, inputs, dt):
        self._ensure_open()
        if model != self.model or state is not self.state or inputs is not self.inputs:
            raise ValueError("device state and inputs must belong to this solver session")
        if isinstance(dt, (bool, np.bool_)) or dt != self.model.timestep:
            raise ValueError("dt must equal the prepared model timestep")

    def _capture_frame(self, substeps):
        with self._scope():
            self.stream.synchronize()
            graph = self.tx.Graph(stream=self.stream, mode="cuda_stream")
            try:
                with graph:
                    for _ in range(substeps):
                        self._record()
            except BaseException:
                graph.destroy()
                raise
            if self._frame_graph is not None:
                self._frame_graph.destroy()
            self._frame_graph = graph
            self._frame_length = substeps

    def submit(self, model, state, inputs, dt, *, substeps=1):
        with _HOST_LOCK:
            self.validate_binding(model, state, inputs, dt)
            if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
                raise ValueError("substeps must be a positive integer")
            graph = self.graph
            if substeps > 1:
                if substeps != self._frame_length:
                    self._capture_frame(substeps)
                graph = self._frame_graph
            graph.replay()
            self._generation += substeps
            return StepResult(self.state, DeviceStepReport(self, self._generation))

    def readback(self):
        self._ensure_open()
        with self._scope():
            self.stream.synchronize()
            return ArticulationState(model_key=self.model.key,
                                     **{k: v.numpy() for k, v in self._state.items()})

    def checkpoint(self):
        self._ensure_open()
        with self._scope():
            return DeviceCheckpoint(self, {k: self.tx.clone(v) for k, v in self._state.items()},
                                     {k: self.tx.clone(v) for k, v in self._inputs.items()})

    def restore(self, checkpoint, *, mask=None):
        self._ensure_open()
        if not isinstance(checkpoint, DeviceCheckpoint) or checkpoint.execution is not self:
            raise ValueError("checkpoint belongs to another device session")
        if mask is not None and not isinstance(mask, self.tx.Array):
            # Public TYX native factories may return device storage directly.
            # Wrap that storage with the existing public descriptor, without a copy.
            try:
                mask = self.tx.Array.from_storage(mask)
            except (TypeError, ValueError):
                raise ValueError("mask must be a TYX boolean array [nworld] on the solver device") from None
        if mask is not None and (not isinstance(mask, self.tx.Array)
                                 or mask.dtype != self.tx.bool1
                                 or mask.shape != (self.model.nworld,)
                                 or mask.device != self.solver._device):
            raise ValueError("mask must be a TYX boolean array [nworld] on the solver device")
        with self._scope():
            if mask is not None:
                # Snapshot the selection before any targets change, even if mask aliases inputs.
                self._restore_mask.assign(mask)
            for targets, sources in ((self._state, checkpoint.state), (self._inputs, checkpoint.inputs)):
                for key, value in targets.items():
                    if not value.size:
                        continue
                    if mask is None:
                        value.assign(sources[key])
                    else:
                        target, source = self._flat(value), self._flat(sources[key])
                        kernel = (self._kernels.restore_masked_bool if key == "eq_active"
                                  else self._kernels.restore_masked_float)
                        kernel(source, target, self._restore_mask, target.size // self.model.nworld,
                               mode="cuda")
            self._generation += 1  # prior last-step tickets no longer describe live state

    def resolve(self, generation):
        self._ensure_open()
        with self._scope():
            if generation != self._generation:
                raise RuntimeError("stale device report; resolve before another submission or restore")
            self.stream.synchronize()
            code, iterations, _, _ = self.status.numpy().tolist()
            return StepReport(accepted=code == 0, iterations=iterations,
                              max_residual=None, max_constraint_error=None,
                              reason=_REASONS.get(code), backend=self.solver.capabilities.backend,
                              validation_scope="structural")

    def diagnostics(self):
        self._ensure_open()
        with self._scope():
            self.stream.synchronize()
            attempts, accepted, rejected, first_code = self.counts.numpy().tolist()
            return {"attempted": attempts, "accepted": accepted, "rejected": rejected,
                    "first_rejection": _REASONS.get(first_code), "first_rejection_code": first_code}

    def close(self):
        if not self._closed:
            self.stream.synchronize()
            if self.graph is not None:
                self.graph.destroy()
            if self._frame_graph is not None:
                self._frame_graph.destroy()
            self._closed = True
