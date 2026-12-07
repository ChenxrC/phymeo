"""Single-world, synchronous FP64 publication boundary for the future HOST adapters."""

from dataclasses import dataclass, replace
from threading import RLock
from uuid import uuid4

import numpy as np

from ..core.validation import finite_real
from ._buffers import Control, State, _Frame, _locked_states, _snapshot
from ._model import Model, _integer, _vector
from ._receipt import CommitStamp, StepReceipt, WorldProgress, WorldStatus


class KnownRejection(Exception):
    """The adapter has established that its backend did not advance."""


@dataclass(frozen=True, slots=True)
class HostFrame:
    """Joint and clock readback supplied after a complete HOST step or reset."""

    q: np.ndarray
    qd: np.ndarray
    time_s: float
    tick: int
    drive_effort: np.ndarray | None = None
    contact_effort: np.ndarray | None = None


class FramePublisher:
    """Adapter-owned admission and publication. Never integrates a physical state."""

    def __init__(self, model: Model):
        if len(model.world_keys) != 1:
            raise ValueError("the HOST frame publisher requires exactly one world")
        self.model = model
        self._lock = RLock()
        self._stamp = CommitStamp(uuid4().hex, model.world_keys[0], 0, 0, 0)
        self._current = None
        self._confirmed = None
        self._busy = False
        self._needs_reset = False

    def _authorize(self, state, frame):
        state._frame = frame
        state._pristine = False
        state._ticket = frame.stamps[0]
        self._current = state
        self._confirmed = frame

    def bind_initial(self, readback):
        """Check a new backend before exposing a solver or accepting its first input."""
        with self._lock:
            if self._confirmed is not None or self._busy:
                raise RuntimeError("runtime already bound")
            self._confirmed = self._initial_frame(readback, self._stamp)

    def snapshot(self):
        """Return an owned observation from the last complete physical publication."""
        with self._lock:
            if self._confirmed is None:
                raise RuntimeError("no confirmed physical frame")
            return _snapshot(self.model, self._confirmed)

    def _initial_frame(self, readback, stamp):
        frame = self._read_frame(readback, stamp, 0.0)
        if not np.array_equal(np.frombuffer(frame.q, np.float64), self.model.initial_q) or (
            not np.array_equal(np.frombuffer(frame.qd, np.float64), self.model.initial_qd)
        ):
            raise ValueError("reset readback differs from the frozen initial coordinates")
        return frame

    def reset(self, reset_backend):
        """Reset and verify the readback while holding the same lock as a step."""
        if not callable(reset_backend):
            raise TypeError("reset_backend must reset the owner and return a HOST frame")
        with self._lock:
            if self._busy:
                raise RuntimeError("cannot reset during a step")
            state = self.model.state()
            stamp = replace(self._stamp, generation=self._stamp.generation + 1, epoch=0, tick=0)
            self._busy = self._needs_reset = True
            try:
                frame = self._initial_frame(reset_backend(), stamp)
                self._authorize(state, frame)
                self._stamp = stamp
                self._needs_reset = False
                return state
            finally:
                self._busy = False

    def _preflight(self, a, out, control):
        if self._needs_reset or self._busy:
            raise RuntimeError("runtime requires recovery or already has a step in flight")
        if a is out or a._lease or out._lease:
            raise ValueError("step requires two distinct available state buffers")
        if any(x._model is not self.model for x in (a, out, control)):
            raise ValueError("step operands must belong to this model")
        if self._current is None:
            if not a._pristine or a.stamps:
                raise ValueError("first input must be a fresh model initial state")
        elif a is not self._current or a._ticket is not self._stamp:
            raise ValueError("input must be the current authorized frame of this runtime")
        if out.stamps:
            stamp = out.stamps[0]
            if (stamp.runtime_id, stamp.generation) != (
                self._stamp.runtime_id,
                self._stamp.generation,
            ):
                raise ValueError("output belongs to another runtime or generation")

    def apply(self, a, out, control, dt, advance):
        """Validate before calling advance(packet, dt); ambiguous backend failures poison the run."""
        if not (isinstance(a, State) and isinstance(out, State) and isinstance(control, Control)):
            raise TypeError("expected input/output State and Control")
        if not callable(advance):
            raise TypeError("advance must be a bound backend callback")
        dt = finite_real(dt, "dt")
        with self._lock, _locked_states(a, out):
            self._preflight(a, out, control)
            end = a.time[0] + dt
            if dt <= 0 or not np.isfinite(end) or end <= a.time[0]:
                raise ValueError("dt must produce a finite positive time increment")
            packet = control.freeze()
            if self._current is None:
                self._authorize(a, self._confirmed or replace(a._frame, stamps=(self._stamp,)))
            a._lease = out._lease = self._busy = True
            try:
                try:
                    readback = advance(packet, dt)
                except KnownRejection as exc:
                    row = WorldProgress(self._stamp, self._stamp.tick, 0, WorldStatus.REJECTED, 0.0)
                    return StepReceipt(
                        (row,), reason=str(exc), diagnostics={"exception": type(exc).__name__}
                    )
                return self._publish(out, readback, end, dt)
            except Exception as exc:
                # Includes successful backend work followed by invalid or incomplete readback.
                self._needs_reset = True
                row = WorldProgress(
                    self._stamp, self._stamp.tick, None, WorldStatus.UNKNOWN, None, True
                )
                return StepReceipt(
                    (row,), reason=str(exc), diagnostics={"exception": type(exc).__name__}
                )
            except BaseException:
                self._needs_reset = True
                raise
            finally:
                a._lease = out._lease = self._busy = False

    def _read_frame(self, frame, stamp, end):
        if not isinstance(frame, HostFrame):
            raise TypeError("backend must return a complete HOST frame")
        tick = _integer(frame.tick, "published tick")
        if tick != stamp.tick or finite_real(frame.time_s, "published time") != end:
            raise ValueError("backend readback does not confirm the expected tick and time")
        if any(np.asarray(x).dtype != np.float64 for x in (frame.q, frame.qd)):
            raise ValueError("backend readback requires FP64 joint fields")
        q = _vector(frame.q, self.model.nq, "published q")
        qd = _vector(frame.qd, self.model.nv, "published qd")
        efforts = []
        for key in ("drive_effort", "contact_effort"):
            value = getattr(frame, key)
            if value is not None:
                if np.asarray(value).dtype != np.float64:
                    raise ValueError(f"{key} readback requires FP64")
                value = _vector(value, self.model.nv, key).tobytes()
            efforts.append(value)
        return _Frame(q.tobytes(), qd.tobytes(), (end,), (stamp,), *efforts)

    def _publish(self, out, readback, end, dt):
        stamp = replace(self._stamp, epoch=self._stamp.epoch + 1, tick=self._stamp.tick + 1)
        frame = self._read_frame(readback, stamp, end)
        row = WorldProgress(stamp, self._stamp.tick, None, WorldStatus.FULL_FRAME, dt)
        receipt = StepReceipt((row,))
        self._authorize(out, frame)
        self._stamp = stamp
        return receipt
