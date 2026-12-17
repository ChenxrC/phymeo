"""Optional step orchestration for registered drives and one mechanical solver."""

from collections.abc import Mapping
from threading import RLock
from types import MappingProxyType

from ..core.capabilities import Capabilities
from ..core.validation import finite_real
from ..coupling import CouplingAlgorithm, GaussSeidel
from ._buffers import Control, State
from ._interval import duration, interval_steps
from ._receipt import StepReceipt, StepStatus


class SolverCoupled:
    """Borrow an existing mechanical solver and drive registrations.

    Each actuator owns its period. An unclocked drive runs once per exchange.
    Legacy actuator_dt can supply missing periods, never override them.
    """

    @staticmethod
    def from_solvers(solvers, *, method):
        """Coordinate named synchronous solvers with their own state and input types.

        The group borrows its solvers. step() takes mappings keyed like solvers
        and returns a mapping of original receipts, or None for unattempted entries.
        """
        from ._solver_group import _SolverGroup

        return _SolverGroup(solvers, method)

    def __init__(self, solver, actuators=None, *, actuator_dt=None, method=None):
        if not callable(getattr(solver, "step", None)):
            raise TypeError("solver must provide step()")
        if actuator_dt is not None and not isinstance(actuator_dt, Mapping):
            raise TypeError("actuator_dt must map each actuator to its period in seconds")
        rates = dict(actuator_dt or {})
        selected = tuple(rates if actuators is None else actuators)
        if not selected or not rates.keys() <= set(selected):
            raise ValueError("select at least one actuator and include every actuator_dt key")
        periods, seen = {}, set()
        for drive in selected:
            members = getattr(drive, "members", ())
            if not members or any(a.name is None for a in members):
                raise ValueError("select registered actuators or finalized batches")
            if seen.intersection(members):
                raise ValueError("a drive may only be scheduled once, including batch members")
            seen.update(members)
            h = drive.timestep
            if drive in rates:
                legacy = finite_real(rates[drive], "actuator_dt")
                if legacy <= 0:
                    raise ValueError("actuator_dt must be positive")
                if h is not None and legacy != h:
                    raise ValueError("actuator_dt conflicts with the actuator timestep")
                h = legacy
            periods[drive] = h
        self.solver = solver
        self.actuators = MappingProxyType(periods)
        self.method = GaussSeidel() if method is None else method
        if not isinstance(self.method, CouplingAlgorithm):
            raise TypeError("method must implement CouplingAlgorithm")
        self.method.validate(solver, self.actuators)
        self._model = getattr(solver, "_model", getattr(solver, "model", None))
        self._lock = RLock()
        self._needs_reset = False
        if self._model is not None:
            self._validate_model(self._model)

    @property
    def capabilities(self):
        # Trial support of a participant does not imply a reversible outer step.
        backend = getattr(self.solver, "capabilities", Capabilities())
        variable = backend.variable_dt and all(
            period is not None or all(a.capabilities.variable_dt for a in drive.members)
            for drive, period in self.actuators.items()
        )
        return Capabilities(
            variable_dt=variable, substepping=backend.substepping, reset=backend.reset
        )

    def _validate_model(self, model):
        for drive in self.actuators:
            for member in drive.members:
                model.actuation.index(member)

    @property
    def timestep(self):
        """Default communication duration follows the mechanical participant."""
        return getattr(self.solver, "timestep", None)

    def step(self, state_in, state_out, control, contacts=None, *, dt=None):
        """Advance one interval. Swap the caller's state buffers only on ACCEPTED."""
        dt = duration(dt, self.timestep)
        if (
            not isinstance(state_in, State)
            or not isinstance(state_out, State)
            or not isinstance(control, Control)
        ):
            raise TypeError("expected two simulation states and a Control")
        with self._lock:
            if self._needs_reset:
                raise RuntimeError("unknown mechanical progress; reset the coupled solver")
            model = control._model
            if (
                state_in is state_out
                or state_in._model is not model
                or state_out._model is not model
            ):
                raise ValueError("expected distinct states and control from the same model")
            if self._model is None:
                self._validate_model(model)
                self._model = model
            if model is not self._model:
                raise ValueError("solver and buffers must use the same model")
            if (
                control._prepared is not None
                or state_in._trial is not None
                or state_out._trial is not None
            ):
                raise ValueError(
                    "pending actuator loads; do not also call actuator.step before SolverCoupled"
                )
            interval_steps(self.solver, dt)
            try:
                receipt = self.method.step(
                    self.solver,
                    self.actuators,
                    state_in,
                    state_out,
                    control,
                    dt=dt,
                    contacts=contacts,
                )
            finally:
                # A failed prediction, exchange or mechanical preflight must
                # leave the caller free to replay from the original input.
                control.clear_actuation()
            if not isinstance(receipt, StepReceipt):
                raise TypeError("coupling algorithm must return StepReceipt")
            self._needs_reset = receipt.status is StepStatus.UNKNOWN or any(receipt.reset_required)
            try:
                if receipt.status is StepStatus.ACCEPTED:
                    self.method.update(state_in, state_out, dt=dt)
                elif receipt.status in (StepStatus.PARTIAL, StepStatus.UNKNOWN):
                    self.method.reset()
            except Exception as exc:
                # A plugin failure after publication must never look like a rejected
                # physics step. Preserve the actual receipt and prevent a silent retry.
                self._needs_reset = True
                diagnostics = receipt.diagnostics
                if not isinstance(diagnostics, dict):
                    diagnostics = {"mechanics": diagnostics}
                diagnostics["coupling_history_error"] = f"{type(exc).__name__}: {exc}"
                return StepReceipt(receipt.progress, receipt.reason, diagnostics)
            return receipt

    def reset(self):
        """Reset the borrowed solver and the method's learned history together."""
        with self._lock:
            state = self.solver.reset()
            self.method.reset()
            self._needs_reset = False
            return state
