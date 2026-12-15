"""Real CUDA submit/wait and scoped resident reads for one fixed R/P robot.

This is the existing resident TYX physical law, with its explicit FP32 and
metadata-only joint-limit contract. It is not an async wrapper around HOST
stepping. Full state D2H occurs only at construction/reset or explicit snapshot.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType
from uuid import uuid4

import numpy as np

from ..backends._resident_async_step import ResidentAsyncStep
from ..backends._resident_cleanup import ReleaseStack, cleanup_failed_init, close_dependencies
from ..backends.tyx_world_batch import FixedRobotTree, TyxWorldBatch
from ..core.validation import finite_real
from ..solvers.driven_robot import DrivenRobotProgram
from ._buffers import Control
from ._device_tyx import DeviceFrame, _native_frame_bytes
from ._host_common import prepare_host

_COLUMNS = {"q": 0, "qd": 1, "drive_effort": 2, "generalized_applied": 3}


class AsyncDeviceBusy(RuntimeError):
    """A pending submission or live reader prevents reuse of resident storage."""


@dataclass(frozen=True, eq=False, slots=True)
class AsyncStepTicket:
    """Identity-bound wait authority, never evidence of physical acceptance."""

    runtime_id: str
    generation: int
    sequence: int


@dataclass(frozen=True, slots=True)
class AsyncStepReceipt:
    """Completed numerical decision. Rejection retains the previous tick/time."""

    runtime_id: str
    model_id: str
    world: int
    generation: int
    sequence: int
    accepted: bool
    tick: int
    time_s: float
    requested_dt_s: float
    effective_dt_s: float


def _fields(value):
    if isinstance(value, str):
        raise TypeError("fields must be a sequence of field names")
    result = tuple(value)
    if (
        not result
        or any(type(name) is not str or name not in _COLUMNS for name in result)
        or len(set(result)) != len(result)
    ):
        raise ValueError(f"fields must be unique names from {tuple(_COLUMNS)}")
    return result


@dataclass(frozen=True, eq=False)
class HostFieldSnapshot(Mapping):
    """Owned HOST field selection; every array access returns a fresh header."""

    frame: DeviceFrame
    fields: tuple

    def __getitem__(self, name):
        if name not in self.fields:
            raise KeyError(name)
        return getattr(self.frame, name)

    def __iter__(self):
        return iter(self.fields)

    def __len__(self):
        return len(self.fields)


@dataclass(frozen=True, eq=False, slots=True)
class _ReadOnlyCudaField:
    _lease: object
    _field: str

    @property
    def __cuda_array_interface__(self):
        lease = self._lease
        with lease._owner._lock:
            lease._check()
            # Shape/strides/data are new immutable values, not a mutable TYX
            # array header. CAI consumers must honor the read-only data flag.
            return {
                "shape": (lease._owner._model.nq,),
                "strides": (7 * 4,),
                "typestr": np.dtype(np.float32).str,
                "data": (lease._pointer + 4 * _COLUMNS[self._field], True),
                "version": 3,
                "stream": None,
            }


class DeviceReadLease(Mapping):
    """Read-only accepted device fields, valid only until close/context exit.

    Submit consumers on the supplied stream and keep the lease alive until all
    submissions are queued. close records/waits for that stream's event before
    releasing the bank. Using cached pointers after close, writing through an
    alias or launching consumers on another stream violates the lease contract.
    """

    __hash__ = object.__hash__
    __eq__ = object.__eq__

    def __init__(self, owner, fields, stream, event):
        self._owner, self._fields = owner, fields
        self._stream, self._event = stream, event
        self._closed = self._recorded = self._drained = False
        self._resources = ReleaseStack()
        # Retaining this bound method also retains the leased bank's owner if a
        # native destruction outcome is unknown and the ledger quarantines it.
        self._resources.callback(self._destroy_event)
        self._pointer = int(owner._batch._trees.states[owner._batch._active].device_ptr)
        self._metadata = MappingProxyType(owner._metadata())

    @property
    def metadata(self):
        return self._metadata

    def _check(self):
        if self._closed:
            raise RuntimeError("device read lease is closed")
        if self._recorded:
            raise RuntimeError("device read lease is draining")

    def __getitem__(self, name):
        with self._owner._lock:
            self._check()
            if name not in self._fields:
                raise KeyError(name)
            return _ReadOnlyCudaField(self, name)

    def __iter__(self):
        self._check()
        return iter(self._fields)

    def __len__(self):
        self._check()
        return len(self._fields)

    def _destroy_event(self):
        self._event.destroy()

    def close(self):
        with self._owner._lock:
            if self._closed:
                return
            try:
                if not self._drained:
                    if not self._recorded:
                        self._event.record(self._stream)
                        self._recorded = True
                    self._event.synchronize()
                    self._drained = True
                self._resources.close()
            except BaseException:
                # Keep both the bank and reader lifetime pinned. The caller may
                # retry draining this same lease; owner reset/close remain busy.
                self._owner._needs_reset = True
                raise
            self._closed = True
            self._owner._leases.remove(self)

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


class AsyncDeviceTyx:
    """One exclusive CUDA owner with at most one admitted physical submission.

    submit validates/fixes controls, uploads them, and enqueues complete physical
    kernels plus an event. It does not wait, read state, or publish a new frame.
    wait verifies the event and the small acceptance/status buffers, then commits
    exactly once. No-contact fixed R/P dynamics use FP32; joint bounds are only
    authoring/control metadata. There is no fallback, MUSA, graph, AOT, contact,
    arbitrary State input, or multi-world support in this bounded entry.

    Normal controls and dt use the original normal-FP32-or-zero mapping. time_s
    accumulates the effective FP32 step in an FP64 HOST clock. Requested and
    effective dt are both exposed. Unknown post-admission faults require reset;
    a numerical rejection is a valid receipt and may be retried without reset.
    """

    def __init__(
        self,
        model,
        *,
        timestep,
        mode="cuda",
        precision="float32",
        joint_limits="enforce",
        contact_mode="none",
        precompile=False,
        cache_root=None,
    ):
        if mode != "cuda" or precision != "float32":
            raise ValueError("AsyncDeviceTyx requires real CUDA FP32; no fallback")
        if joint_limits != "metadata_only":
            raise ValueError("TYX joint limits require explicit metadata_only")
        if contact_mode != "none" or precompile is not False:
            raise ValueError("only JIT no-contact async execution is supported")
        requested = finite_real(timestep, "async timestep")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            effective = float(np.float32(requested))
        if requested <= 0 or not np.isfinite(effective) or effective < np.finfo(np.float32).tiny:
            raise ValueError("timestep must remain normal, positive and finite in FP32")
        spec = prepare_host(model, resident=True)
        if model.rigid_pairs or model.coupled_pairs:
            raise ValueError("AsyncDeviceTyx cannot discard declared contact pairs")
        self._model, self._spec = model, spec
        self._program = DrivenRobotProgram(
            spec.asset.model, kp=spec.kp, kd=spec.kd, effort_limit=spec.effort_limit
        )
        self._worlds = (
            (
                spec.world,
                FixedRobotTree(self._program, self._program.initial_state(spec.initial_state)),
            ),
        )
        self._requested, self._effective = requested, effective
        self._cache_root, self._runtime_id = cache_root, uuid4().hex
        self._lock = RLock()
        self._generation = self._sequence = self._tick = 0
        self._time = 0.0
        self._closed = self._needs_reset = False
        self._batch = self._lane = self._pending = self._last_ticket = self._receipt = None
        self._leases = set()
        try:
            self._open()
        except BaseException as error:
            cleanup_failed_init(self, error)
            raise

    def _control(self, value):
        packet = value.freeze() if isinstance(value, Control) else value
        command = self._spec.command(packet)
        if np.any(command.target_q < np.asarray(self._spec.asset.lower)) or np.any(
            command.target_q > np.asarray(self._spec.asset.upper)
        ):
            raise ValueError("command target outside asset metadata limits")
        speed = np.asarray([np.inf if x is None else x for x in self._spec.asset.velocity_limit])
        if np.any(np.abs(command.target_velocity) > speed):
            raise ValueError("command velocity outside asset metadata limits")
        if not np.array_equal(command.effort_limit, self._spec.effort_limit):
            raise ValueError("dynamic effort caps differ from the frozen fixed-tree model")
        return self._program.inputs(
            command.target_q, command.target_velocity, feedforward=command.feedforward
        )

    def _open(self):
        controls = {self._spec.world: self._control(self._model.control())}
        self._batch = TyxWorldBatch(
            self._worlds, "cuda", initial_controls=controls, cache_root=self._cache_root
        )
        self._lane = ResidentAsyncStep(self._batch)
        # The original constructor already acquired its full reset checkpoint.
        # Validate that exact baseline; no additional device state read is made.
        raw = self._batch._initial[self._spec.world]
        frame = self._frame(raw)
        if (
            frame.tick != 0
            or not np.array_equal(frame.q, self._model.initial_q.astype(np.float32))
            or not np.array_equal(frame.qd, self._model.initial_qd.astype(np.float32))
        ):
            raise ValueError("async initialization differs from the declared FP32 state")

    def _check(self, *, ready=True):
        if self._closed:
            raise RuntimeError("AsyncDeviceTyx is closed")
        if ready and self._needs_reset:
            raise RuntimeError("AsyncDeviceTyx requires reset")

    def _idle(self):
        if self._pending is not None or self._leases:
            raise AsyncDeviceBusy("pending submission or device read lease; wait/close it first")

    @property
    def needs_reset(self):
        return self._needs_reset

    @property
    def device_ordinal(self):
        with self._lock:
            self._check()
            return self._batch._runtime.device

    def _metadata(self):
        return dict(
            runtime_id=self._runtime_id,
            model_id=self._model.model_id,
            world=self._spec.world,
            generation=self._generation,
            tick=self._tick,
            time_s=self._time,
            precision="float32",
        )

    def submit(self, control):
        with self._lock:
            self._check()
            self._idle()
            inputs = self._control(control)
            if self._tick >= np.iinfo(np.int32).max or not np.isfinite(
                self._time + self._effective
            ):
                raise ValueError("async tick/time domain would overflow")
            # set_controls validates all FP32 inputs before modifying held data.
            self._batch.set_controls({self._spec.world: inputs})
            ticket = AsyncStepTicket(self._runtime_id, self._generation, self._sequence + 1)
            try:
                self._lane.submit(self._effective)
            except BaseException:
                self._needs_reset = True
                raise
            self._sequence += 1
            self._pending = ticket
            return ticket

    def wait(self, ticket):
        with self._lock:
            self._check()
            if ticket is self._last_ticket and self._receipt is not None:
                return self._receipt
            if ticket is not self._pending or ticket is None:
                raise ValueError("ticket is foreign, stale or was not issued by this owner")
            try:
                accepted = self._lane.wait()[self._spec.world]
                if accepted:
                    self._tick += 1
                    self._time += self._effective
                receipt = AsyncStepReceipt(
                    self._runtime_id,
                    self._model.model_id,
                    self._spec.world,
                    self._generation,
                    ticket.sequence,
                    accepted,
                    self._tick,
                    self._time,
                    self._requested,
                    self._effective,
                )
            except BaseException:
                self._needs_reset = True
                self._pending = None
                raise
            self._pending = None
            self._last_ticket, self._receipt = ticket, receipt
            return receipt

    def _frame(self, raw):
        if raw.world != self._spec.world or raw.tick != self._tick:
            raise ValueError("async snapshot world/tick differs from confirmed metadata")
        payload = _native_frame_bytes(raw, self._model.nq, self._model.nv)
        return DeviceFrame(
            self._runtime_id,
            self._model.model_id,
            self._spec.world,
            self._generation,
            self._tick,
            self._time,
            self._requested if self._tick else None,
            self._effective if self._tick else None,
            *payload,
        )

    def snapshot(self):
        """Explicit full original checkpoint D2H, returned as owned FP32 fields."""
        with self._lock:
            self._check()
            self._idle()
            try:
                return self._frame(self._batch.snapshot()[self._spec.world])
            except BaseException:
                self._needs_reset = True
                raise

    def read_fields(self, fields=("q", "qd"), *, copy_to_host=False, stream=None):
        """Select immutable HOST fields or a scoped zero-D2H CUDA read lease.

        HOST selection currently downloads the full original checkpoint, not a
        claimed partial transfer. Device selection needs an explicit same-device
        TYX CudaStream (including its supported external-stream wrapper).
        """
        with self._lock:
            self._check()
            fields = _fields(fields)
            if type(copy_to_host) is not bool:
                raise TypeError("copy_to_host must be bool")
            if copy_to_host:
                if stream is not None:
                    raise ValueError("HOST snapshots do not accept a consumer stream")
                return HostFieldSnapshot(self.snapshot(), fields)
            if self._pending is not None:
                raise AsyncDeviceBusy("wait before reading the accepted device frame")
            tx = self._batch._tx
            if not isinstance(stream, tx.CudaStream):
                raise TypeError("device reads require an explicit TYX CudaStream")
            stream._ensure_alive()
            if stream.device_ordinal != self.device_ordinal:
                raise ValueError("consumer stream belongs to another CUDA device")
            event = tx.cuda_event(device=self.device_ordinal)
            lease = DeviceReadLease(self, fields, stream, event)
            self._leases.add(lease)
            return lease

    def diagnostics(self):
        """HOST counters/metadata only; no device state read or synchronization."""
        with self._lock:
            self._check(ready=False)
            return {
                **self._metadata(),
                "needs_reset": self._needs_reset,
                "pending": self._pending is not None,
                "live_leases": len(self._leases),
                "submissions": None if self._lane is None else self._lane.submissions,
                "event_waits": None if self._lane is None else self._lane.event_waits,
                "batch": None if self._batch is None else self._batch.stats(),
            }

    def reset(self):
        """Drain/release old resources, then rebuild the original authored state."""
        with self._lock:
            self._check(ready=False)
            self._idle()
            self._needs_reset = True
            self._release()
            self._tick, self._time = 0, 0.0
            self._last_ticket = self._receipt = None
            self._generation += 1
            try:
                self._open()
            except BaseException as error:
                # Failed owners remain retained for close/reset cleanup retries.
                dependency = getattr(error, "cleanup_owner", None)
                if dependency is not None:
                    self._cleanup_dependencies = [dependency]
                raise
            self._needs_reset = False

    def _release(self):
        close_dependencies(self)
        if self._lane is not None:
            self._lane.close()
            self._lane = None
        if self._batch is not None:
            self._batch.close()
            self._batch = None

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._idle()
            self._needs_reset = True
            self._release()
            self._closed = True

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
