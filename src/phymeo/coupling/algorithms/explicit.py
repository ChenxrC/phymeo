"""One-way passes with independent actuator clocks and editable projected loads."""

from types import MappingProxyType

from ..effort import EffortTransfer
from ._drive import _DriveCoupling, _mechanics, _schedule, _serial_transfer


class Explicit(_DriveCoupling):
    """Advance each drive on held or predicted motion, then solve mechanics once.

    No predictor is required. By default each drive sees the accepted pose and
    its last effort drives mechanics. exchange(samples, control) runs after
    effort transfer and can edit joint_f/site_f before the mechanical solve.
    """

    def phases(self, names):
        """In a solver group, exchange before each solve in declaration order."""
        self._validate_exchange()
        return tuple((name,) for name in names)

    def step(self, solver, actuators, state_in, state_out, control, *, dt, contacts=None):
        schedule = _schedule(actuators, state_in, dt)
        interval = self._interval(schedule, state_in, control, dt)
        end = self._predict(state_in, dt) if any(s[2] for s in schedule) else state_in
        self._advance(schedule, state_in, control, end, dt, interval)
        options = {} if contacts is None else {"contacts": contacts}
        receipt = _mechanics(solver, state_in, state_out, control, dt=dt, **options)
        return self._finish(
            receipt, interval, method=type(self).__name__, substeps=tuple(s[2] for s in schedule)
        )


class GaussSeidel(Explicit):
    """Drive first. Pass its last or time-averaged projected load to mechanics."""

    def __init__(
        self, *, average_effort=False, motion_predictor=None, interpolation=None, exchange=None
    ):
        super().__init__(
            effort_transfer=_serial_transfer(average_effort),
            motion_predictor=motion_predictor,
            interpolation=interpolation,
            exchange=exchange,
        )


class Jacobi(_DriveCoupling):
    """Freeze both sides' inputs before either engine advances."""

    _default_transfer = EffortTransfer.START

    def phases(self, names):
        """All solver inputs are prepared from the same interval-start states."""
        self._validate_exchange()
        return (tuple(names),)

    def __init__(
        self, *, motion_predictor=None, effort_predictor=None, interpolation=None, exchange=None
    ):
        super().__init__(
            motion_predictor=motion_predictor,
            effort_predictor=effort_predictor,
            effort_transfer=(
                EffortTransfer.START if effort_predictor is None else EffortTransfer.PREDICTED_MEAN
            ),
            interpolation=interpolation,
            exchange=exchange,
        )

    def step(self, solver, actuators, state_in, state_out, control, *, dt, contacts=None):
        schedule = _schedule(actuators, state_in, dt)
        interval = self._interval(schedule, state_in, control, dt)
        end = self._predict(state_in, dt) if any(s[2] for s in schedule) else state_in
        trial = control._stage_held_actuation(state_in)
        samples = {}
        for member, row in interval.slices.items():
            samples[member] = state_in.actuator(member)
            trial.select_effort(member, interval.selected[row])
        if self.exchange is not None:
            self.exchange(MappingProxyType(samples), control)
            if control.freeze() is not trial.held or control._pending_actuation() is not trial:
                raise ValueError("Jacobi exchange may edit loads only")
        trial.freeze_loads()
        self._advance(schedule, state_in, control, end, dt, interval, frozen=True)
        options = {} if contacts is None else {"contacts": contacts}
        receipt = _mechanics(solver, state_in, state_out, control, dt=dt, **options)
        return self._finish(
            receipt, interval, method="Jacobi", substeps=tuple(s[2] for s in schedule)
        )
