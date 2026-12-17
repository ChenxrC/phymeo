"""Explicit exchange between borrowed synchronous solvers with independent frame owners."""

from collections.abc import Mapping
from math import isclose
from threading import RLock
from types import MappingProxyType

from ._interval import advance_interval, duration, interval_steps
from ._receipt import StepReceipt, StepStatus


class _SolverGroup:
    """Keep each participant's actual progress. Never manufacture a common runtime stamp."""

    def __init__(self, solvers, method):
        if not isinstance(solvers, Mapping) or len(solvers) < 2:
            raise ValueError("provide at least two named solvers")
        if any(not isinstance(name, str) or not name.strip() for name in solvers):
            raise ValueError("each solver needs a nonempty name")
        if len(set(map(id, solvers.values()))) != len(solvers):
            raise ValueError("a solver may only participate once")
        if not all(callable(getattr(s, "step", None)) for s in solvers.values()):
            raise TypeError("each synchronous solver must provide step()")
        self.solvers = MappingProxyType(dict(solvers))
        if not callable(getattr(method, "phases", None)):
            raise TypeError(
                "independent solvers require an explicit exchange method such as Jacobi or GaussSeidel"
            )
        phases = tuple(tuple(group) for group in method.phases(tuple(solvers)))
        order = [name for phase in phases for name in phase]
        if not all(phases) or set(order) != solvers.keys() or len(order) != len(solvers):
            raise ValueError("each solver must occur exactly once across exchange phases")
        if not callable(getattr(method, "exchange", None)):
            raise TypeError("method must supply exchange(name, states, control)")
        self._phases = phases
        self.method = method
        self._lock = RLock()
        self._receipts = dict.fromkeys(solvers)
        self._needs_reset = False
        self._pending = None

    @property
    def last_receipts(self):
        """A missing receipt after an exception is not proof of zero progress."""
        with self._lock:
            return MappingProxyType(self._receipts.copy())

    @property
    def needs_reset(self):
        with self._lock:
            return self._needs_reset

    def reset(self):
        """Reset borrowed solvers together and return their new input frames."""
        with self._lock:
            if not all(callable(getattr(s, "reset", None)) for s in self.solvers.values()):
                raise NotImplementedError("one or more solvers require recreation instead of reset")
            self._needs_reset = True
            frames = {name: solver.reset() for name, solver in self.solvers.items()}
            if callable(getattr(self.method, "reset", None)):
                self.method.reset()
            self._pending = None
            self._receipts = dict.fromkeys(self.solvers)
            self._needs_reset = False
            return frames

    def _preflight(self, inputs, outputs, controls, contacts, dt):
        for buffers in (inputs, outputs, controls):
            if not isinstance(buffers, Mapping) or buffers.keys() != self.solvers.keys():
                raise ValueError("state and control mappings must match the named solvers")
        if not isinstance(contacts, Mapping) or not contacts.keys() <= self.solvers.keys():
            raise ValueError("contacts must be keyed by participating solvers")
        frames = tuple(b[name] for name in self.solvers for b in (inputs, outputs))
        if len(set(map(id, frames))) != len(frames):
            raise ValueError("each solver requires distinct input and output states")
        if len(set(map(id, controls.values()))) != len(controls):
            raise ValueError("each solver requires its own control buffer")
        if self._pending is not None:
            previous_dt, previous = self._pending
            if previous_dt != dt or any(a is not b for a, b in zip(previous, frames, strict=True)):
                raise ValueError(
                    "finish the outstanding interval with the same dt and state buffers"
                )
        for name, solver in self.solvers.items():
            try:
                interval_steps(solver, dt)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
        return frames

    def step(self, state_in, state_out, control, contacts=None, *, dt):
        """Prepare inputs per phase and stop at the first incomplete participant.

        Retry a known rejection with the same frames and interval. Participants
        that already accepted are never advanced twice. Exchange callbacks must
        assign their inputs and treat all borrowed states as read-only.
        """
        dt = duration(dt, None)
        contacts = {} if contacts is None else contacts
        with self._lock:
            if self._needs_reset:
                raise RuntimeError(
                    "reset or recreate the group after uncertain or partial progress"
                )
            frames = self._preflight(state_in, state_out, control, contacts, dt)
            if self._pending is None:
                self._receipts = dict.fromkeys(self.solvers)
            visible = dict(state_in)
            for phase in self._phases:
                todo = [
                    name
                    for name in phase
                    if self._receipts[name] is None
                    or self._receipts[name].status is not StepStatus.ACCEPTED
                ]
                states = MappingProxyType(visible.copy())
                for name in todo:
                    self.method.exchange(name, states, control[name])
                for name in todo:
                    options = {} if name not in contacts else {"contacts": contacts[name]}
                    # Until the solver returns evidence, even an exception may
                    # have occurred after an irreversible physical advance.
                    self._receipts[name] = None
                    self._needs_reset = True
                    receipt = advance_interval(
                        self.solvers[name],
                        state_in[name],
                        state_out[name],
                        control[name],
                        dt=dt,
                        **options,
                    )
                    if not isinstance(receipt, StepReceipt):
                        raise TypeError(f"{name}: expected a synchronous StepReceipt")
                    self._receipts[name] = receipt
                    if receipt.status is StepStatus.ACCEPTED:
                        if not all(isclose(t, dt, rel_tol=1e-12) for t in receipt.advanced_dt):
                            raise RuntimeError(
                                f"{name}: accepted a different communication duration"
                            )
                        self._pending = dt, frames
                    self._needs_reset = receipt.status in (
                        StepStatus.PARTIAL,
                        StepStatus.UNKNOWN,
                    ) or any(receipt.reset_required)
                    if self._needs_reset or receipt.status is not StepStatus.ACCEPTED:
                        return self.last_receipts
                visible.update((name, state_out[name]) for name in phase)
            self._pending = None
            return self.last_receipts
