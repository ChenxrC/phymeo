"""Synchronous FP64 state publication with per-world commit stamps."""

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
    time_s: float | tuple[float, ...]
    tick: int | tuple[int, ...]
    drive_effort: np.ndarray | None = None
    contact_effort: np.ndarray | None = None


class FramePublisher:
    """Adapter-owned admission and publication. Never integrates a physical state."""

    def __init__(self, model: Model, *, allow_batch=False):
        if not allow_batch and len(model.world_keys) != 1:
            raise ValueError("the HOST frame publisher requires exactly one world")
        self.model = model
        self._lock = RLock()
        self._stamp = CommitStamp(uuid4().hex, model.world_keys[0], 0, 0, 0)
        self._other_stamps = tuple(replace(self._stamp, world_key=k) for k in model.world_keys[1:])
        self._current = None
        self._confirmed = None
        self._awaiting_commit = None
        self._busy = False
        self._needs_reset = False

    @property
    def _stamps(self):
        return (self._stamp, *self._other_stamps)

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
            self._confirmed = self._initial_frame(readback, self._stamps)

    def snapshot(self):
        """Return an owned observation from the last complete physical publication."""
        with self._lock:
            if self._confirmed is None:
                raise RuntimeError("no confirmed physical frame")
            return _snapshot(self.model, self._confirmed)

    def _initial_frame(self, readback, stamps):
        frame = self._read_frame(readback, stamps, (0.,) * len(stamps))
        if not np.array_equal(np.frombuffer(frame.q, np.float64), self.model.initial_q) or (
            not np.array_equal(np.frombuffer(frame.qd, np.float64), self.model.initial_qd)
        ):
            raise ValueError("reset readback differs from the frozen initial coordinates")
        return frame

    def reset(self, reset_backend, *, worlds=None):
        """Reset and verify the readback while holding the same lock as a step."""
        if not callable(reset_backend):
            raise TypeError("reset_backend must reset the owner and return a HOST frame")
        with self._lock:
            self._check_actuation_commit()
            if self._busy:
                raise RuntimeError("cannot reset during a step")
            state = self.model.state()
            selected = set(self.model.world_keys if worlds is None else worlds)
            if not selected or not selected.issubset(self.model.world_keys):
                raise ValueError("reset requires known world keys")
            partial = len(selected) != len(self.model.world_keys)
            if partial and self._needs_reset:
                raise RuntimeError("unknown progress requires a full reset")
            stamps = tuple(replace(s, generation=s.generation + 1, epoch=0, tick=0)
                           if s.world_key in selected else s for s in self._stamps)
            self._busy = self._needs_reset = True
            try:
                data = reset_backend()
                if partial:
                    end = tuple(0. if k in selected else t for k,t in
                                zip(self.model.world_keys, self._confirmed.time, strict=True))
                    frame = self._read_frame(data, stamps, end)
                    frame = replace(frame, actuation=self.model.actuation.merge(
                        self._confirmed.actuation, self.model.actuation.initial, selected
                    ))
                    for field, starts, initial in (("q", self.model.world_q_starts, self.model.initial_q),
                                                   ("qd", self.model.world_v_starts, self.model.initial_qd)):
                        old = np.frombuffer(getattr(self._confirmed, field), np.float64)
                        actual = np.frombuffer(getattr(frame, field), np.float64)
                        for i,k in enumerate(self.model.world_keys):
                            rows = slice(starts[i], starts[i+1])
                            expected = initial if k in selected else old
                            if not np.array_equal(actual[rows], expected[rows]):
                                raise ValueError("partial reset readback differs from expected coordinates")
                else:
                    frame = self._initial_frame(data, stamps)
                self._authorize(state, frame)
                self._stamp, self._other_stamps = stamps[0], stamps[1:]
                self._needs_reset = False
                return state
            finally:
                self._busy = False

    def _check_actuation_commit(self):
        if self._awaiting_commit is not None:
            if self._awaiting_commit.phase != "committed":
                raise RuntimeError("call actuation.commit() before advancing or resetting")
            self._awaiting_commit = None

    def _preflight(self, a, out, control):
        self._check_actuation_commit()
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
            if any(
                stamp.runtime_id != current.runtime_id or stamp.generation != current.generation
                for stamp, current in zip(out.stamps, self._stamps, strict=True)
            ):
                raise ValueError("output belongs to another runtime or generation")

    def apply(self, a, out, control, dt, advance, *, supports_external_joint_effort=False):
        """Validate before calling advance(packet, dt); ambiguous backend failures poison the run."""
        if not (isinstance(a, State) and isinstance(out, State) and isinstance(control, Control)):
            raise TypeError("expected input/output State and Control")
        if not callable(advance):
            raise TypeError("advance must be a bound backend callback")
        dt = finite_real(dt, "dt")
        with self._lock, _locked_states(a, out):
            self._preflight(a, out, control)
            end = tuple(t + dt for t in a.time)
            if dt <= 0 or any(not np.isfinite(e) or e <= t for e, t in zip(end, a.time)):
                raise ValueError("dt must produce a finite positive time increment")
            with control._lock:
                packet = control.freeze()
                if packet.external_joint_efforts and not supports_external_joint_effort:
                    raise ValueError("this solver does not support external joint effort")
                prepared = control._prepared
                if prepared is not None:
                    prepared.claim(a, packet, dt)
                    packet, candidate = prepared.packet, prepared.candidate
                elif self.model.actuators:
                    packet, candidate = self.model.actuation.evaluate(a, packet, dt)
                else:
                    candidate = ()
            if self._current is None:
                self._authorize(a, self._confirmed or replace(a._frame, stamps=self._stamps))
            a._lease = out._lease = self._busy = True
            try:
                try:
                    readback = advance(packet, dt)
                except KnownRejection as exc:
                    rows = tuple(WorldProgress(s, s.tick, 0, WorldStatus.REJECTED, 0.) for s in self._stamps)
                    return StepReceipt(
                        rows, reason=str(exc), diagnostics={"exception": type(exc).__name__}
                    )
                receipt = self._publish(out, readback, end, dt, candidate)
                self._awaiting_commit = prepared
                return receipt
            except Exception as exc:
                # Includes successful backend work followed by invalid or incomplete readback.
                self._needs_reset = True
                rows = tuple(WorldProgress(s, s.tick, None, WorldStatus.UNKNOWN, None, True)
                             for s in self._stamps)
                return StepReceipt(
                    rows, reason=str(exc), diagnostics={"exception": type(exc).__name__}
                )
            except BaseException:
                self._needs_reset = True
                raise
            finally:
                if prepared is not None:
                    prepared.finish(self._awaiting_commit is prepared)
                a._lease = out._lease = self._busy = False

    def _read_frame(self, frame, stamps, end):
        if not isinstance(frame, HostFrame):
            raise TypeError("backend must return a complete HOST frame")
        # Some HOST adapters also validate a single candidate directly.
        if isinstance(stamps, CommitStamp):
            stamps, end = (stamps,), (end,)
        ticks = frame.tick if isinstance(frame.tick, tuple) else (frame.tick,)
        times = frame.time_s if isinstance(frame.time_s, tuple) else (frame.time_s,)
        if (tuple(_integer(t, "published tick") for t in ticks) != tuple(s.tick for s in stamps)
                or tuple(finite_real(t, "published time") for t in times) != end):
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
        return _Frame(q.tobytes(), qd.tobytes(), end, stamps, *efforts, self.model.actuation.initial)

    def _publish(self, out, readback, end, dt, candidate=()):
        stamps = tuple(replace(s, epoch=s.epoch + 1, tick=s.tick + 1) for s in self._stamps)
        frame = self._read_frame(readback, stamps, end)
        if candidate:
            frame = replace(frame, actuation=candidate)
        receipt = StepReceipt(tuple(WorldProgress(s, s.tick - 1, None, WorldStatus.FULL_FRAME, dt)
                                    for s in stamps))
        self._authorize(out, frame)
        self._stamp, self._other_stamps = stamps[0], stamps[1:]
        return receipt
