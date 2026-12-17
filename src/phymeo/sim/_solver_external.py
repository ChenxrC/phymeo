"""A synchronous solver for a replayable external system with named Real signals."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isclose
from threading import RLock
from types import MappingProxyType
from uuid import uuid4

from ..backends import Capabilities, ExternalBackend, ExternalResult
from ..backends.external._memory import Memory, checked_memory, same_memory_layout
from ..core.validation import finite_real
from ._interval import duration, interval_steps
from ._publication import KnownRejection
from ._receipt import CommitStamp, StepReceipt, WorldProgress, WorldStatus


def _signals(values, label):
    if not isinstance(values, Mapping) or not all(isinstance(k, str) and k for k in values):
        raise TypeError(f"expected named external {label}")
    return MappingProxyType({k: finite_real(v, k) for k, v in values.items()})


@dataclass(frozen=True, slots=True)
class _Variables:
    inputs: Mapping[str, str]
    outputs: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class _Frame:
    stamp: CommitStamp
    time: float
    outputs: Mapping[str, float]
    memory: Memory


class _State:
    """Caller-owned buffer. Replace a complete frame only after all substeps succeed."""

    __slots__ = ("_frame",)

    def __init__(self, frame):
        self._frame = frame

    @property
    def time(self):
        return self._frame.time

    @property
    def outputs(self):
        return self._frame.outputs

    @property
    def stamp(self):
        return self._frame.stamp


class SolverExternal:
    """Borrow a replayable backend and exchange scalar variables in the file's units.

    No mechanical port is required. The backend owner controls its lifetime.
    Initialize feedback explicitly if the first exchange needs outputs at time zero.
    """

    def __init__(self, backend, *, timestep, initial_outputs=None, world_key=0):
        if not isinstance(backend, ExternalBackend):
            raise TypeError("expected a replayable ExternalBackend")
        self._lock = RLock()
        self._backend = backend
        self._timestep = duration(timestep, None)
        metadata = backend.port_metadata() or {}
        self._inputs = tuple(metadata.get("inputs", {}))
        self._outputs = tuple(metadata.get("outputs", {}))
        self._check_inputs = "inputs" in metadata
        self._check_outputs = "outputs" in metadata
        backend.validate(
            _Variables(
                MappingProxyType({k: k for k in self._inputs}),
                MappingProxyType({k: k for k in self._outputs}),
            )
        )
        self._initial_outputs = _signals(
            {} if initial_outputs is None else initial_outputs, "outputs"
        )
        if self._check_outputs and not self._initial_outputs.keys() <= set(self._outputs):
            raise ValueError("unknown initial external output")
        caps = backend.capabilities
        self.capabilities = Capabilities(
            variable_dt=caps.variable_dt,
            substepping=caps.substepping,
            trial_step=caps.trial_step,
            reset=True,
        )
        self._initial = self._current = _Frame(
            CommitStamp(uuid4().hex, world_key, 0, 0, 0),
            0.0,
            self._initial_outputs,
            checked_memory(backend.initial_memory()),
        )

    @property
    def timestep(self):
        return self._timestep

    def state(self):
        return _State(self._initial)

    def control(self):
        """Writable held inputs. Metadata-free adapters accept a user-populated mapping."""
        return dict.fromkeys(self._inputs, 0.0)

    def reset(self):
        with self._lock:
            old = self._initial
            stamp = old.stamp
            self._initial = self._current = _Frame(
                CommitStamp(stamp.runtime_id, stamp.world_key, stamp.generation + 1, 0, 0),
                0.0,
                old.outputs,
                old.memory,
            )
            return self.state()

    def step(self, a, out, control, contacts=None, *, dt=None):
        return self._advance(a, out, control, contacts, dt, trial=False)

    def trial_step(self, a, out, control, contacts=None, *, dt=None):
        """Return a detached candidate. A regular step publishes the accepted frame."""
        if not self.capabilities.trial_step:
            raise NotImplementedError("external backend does not advertise trial_step")
        return self._advance(a, out, control, contacts, dt, trial=True)

    def _advance(self, a, out, control, contacts, dt, *, trial):
        dt = duration(dt, self.timestep)
        count = interval_steps(self, dt)
        if contacts is not None:
            raise ValueError("external signal solvers do not accept contact buffers")
        with self._lock:
            if not isinstance(a, _State) or not isinstance(out, _State) or a is out:
                raise TypeError("expected distinct external state buffers")
            old = self._current
            stamp = old.stamp
            if a._frame is not old or (out.stamp.runtime_id, out.stamp.generation) != (
                stamp.runtime_id,
                stamp.generation,
            ):
                raise ValueError(
                    "expected the current external frame and matching solver generation"
                )
            inputs = _signals(control, "inputs")
            if self._check_inputs and inputs.keys() != set(self._inputs):
                raise ValueError("external inputs do not match backend declarations")
            end = finite_real(old.time + dt, "external time")
            if end <= old.time:
                raise ValueError("dt must advance the external clock")
            memory = old.memory
            whole = isclose(dt / self.timestep, count, abs_tol=1e-12, rel_tol=1e-14)
            try:
                for i in range(count):
                    h = self.timestep if whole or i + 1 < count else dt - i * self.timestep
                    result = self._backend.evaluate(inputs, memory, h)
                    if not isinstance(result, ExternalResult):
                        raise TypeError("external backend must return ExternalResult")
                    outputs = _signals(result.outputs, "outputs")
                    if self._check_outputs and outputs.keys() != set(self._outputs):
                        raise ValueError("external outputs do not match backend declarations")
                    memory = checked_memory(result.memory)
                    if not same_memory_layout(old.memory, memory):
                        raise ValueError("external state layout changed")
            except KnownRejection as exc:
                return StepReceipt(
                    (WorldProgress(stamp, stamp.tick, 0, WorldStatus.REJECTED, 0.0),), str(exc)
                )
            if trial:
                return _State(_Frame(stamp, end, outputs, memory))
            next_stamp = CommitStamp(
                stamp.runtime_id, stamp.world_key, stamp.generation, stamp.epoch + 1, stamp.tick + 1
            )
            frame = _Frame(next_stamp, end, outputs, memory)
            row = WorldProgress(next_stamp, stamp.tick, count, WorldStatus.FULL_FRAME, dt)
            receipt = StepReceipt((row,))
            self._current = out._frame = frame
            return receipt
