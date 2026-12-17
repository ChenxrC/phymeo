"""Repeat a single mechanical interval against an estimated endpoint."""

import numpy as np

from ...core.validation import finite_real
from ._drive import _DriveCoupling, _mechanics, _schedule, _serial_transfer


class FixedPoint(_DriveCoupling):
    """Iterate scalar joint motion via reversible mechanical trials.

    trial_step(a, out, control, *, dt) returns a detached StateSnapshot or
    a rejected StepReceipt. Pure previews leave the solver and loads intact.
    An adapter advertising rollback owns a pending trial until commit() or
    rollback(). Both paths publish once on convergence.
    """

    def __init__(
        self,
        *,
        max_iterations=20,
        tolerance=1e-6,
        velocity_tolerance=None,
        relaxation=1.0,
        motion_predictor=None,
        effort_predictor=None,
        average_effort=False,
        effort_transfer=None,
        predictor=None,
        interpolation=None,
        exchange=None,
    ):
        super().__init__(
            motion_predictor=motion_predictor,
            effort_predictor=effort_predictor,
            effort_transfer=_serial_transfer(average_effort, effort_transfer),
            predictor=predictor,
            interpolation=interpolation,
            exchange=exchange,
        )
        if type(max_iterations) is not int or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        self.max_iterations = max_iterations
        self.tolerance = finite_real(tolerance, "tolerance")
        self.velocity_tolerance = (
            self.tolerance
            if velocity_tolerance is None
            else finite_real(velocity_tolerance, "velocity_tolerance")
        )
        if min(self.tolerance, self.velocity_tolerance) <= 0:
            raise ValueError("positive convergence tolerances required")
        if not callable(relaxation) and not 0 < finite_real(relaxation, "relaxation") <= 1:
            raise ValueError("constant relaxation must be in (0, 1]")
        self.relaxation = relaxation

    def validate(self, solver, actuators):
        caps = getattr(solver, "capabilities", None)
        if not getattr(caps, "trial_step", False) or not callable(
            getattr(solver, "trial_step", None)
        ):
            raise ValueError(f"FixedPoint requires trial_step on {type(solver).__name__}")
        if caps.rollback and not all(
            callable(getattr(solver, op, None)) for op in ("commit", "rollback")
        ):
            raise ValueError("pending trials require commit() and rollback()")
        for drive in actuators:
            for member in drive.members:
                if not (member.capabilities.trial_step and member.capabilities.rollback):
                    raise ValueError(
                        f"FixedPoint requires trial_step and rollback for {member.name}"
                    )

    def step(self, solver, actuators, state_in, state_out, control, *, dt, contacts=None):
        from ...sim._receipt import StepReceipt, WorldProgress, WorldStatus

        if state_in.joint_q.shape != state_in.joint_qd.shape:
            raise ValueError("FixedPoint requires scalar joint coordinates")
        schedule = _schedule(actuators, state_in, dt)
        interval = self._interval(schedule, state_in, control, dt)
        options = {} if contacts is None else {"contacts": contacts}
        if not any(s[2] for s in schedule):
            # With all efforts held there is no feedback equation to iterate.
            self._advance(schedule, state_in, control, state_in, dt, interval)
            receipt = _mechanics(solver, state_in, state_out, control, dt=dt, **options)
            return self._finish(
                receipt,
                interval,
                method="FixedPoint",
                iterations=0,
                residual=0.0,
                converged=True,
                substeps=tuple(s[2] for s in schedule),
            )
        prediction = self._predict(state_in, dt)
        guess = state_in.snapshot()
        guess.joint_q[:] = prediction.joint_q
        guess.joint_qd[:] = prediction.joint_qd
        previous, last_weight = None, 1.0
        for iteration in range(1, self.max_iterations + 1):
            # Every attempt starts from the accepted actuator memories and clocks.
            self._advance(schedule, state_in, control, guess, dt, interval)
            trial = solver.trial_step(state_in, state_out, control, dt=dt, **options)
            if isinstance(trial, StepReceipt):
                return self._finish(
                    trial, interval, method="FixedPoint", iterations=iteration, converged=False
                )
            pending = solver.capabilities.rollback
            try:
                dq = trial.joint_q - guess.joint_q
                dv = trial.joint_qd - guess.joint_qd
                residual = np.concatenate((dq / self.tolerance, dv / self.velocity_tolerance))
                error = finite_real(float(np.max(np.abs(residual))), "scaled residual")
                diagnostics = dict(
                    method="FixedPoint",
                    iterations=iteration,
                    residual=error,
                    converged=error <= 1,
                    substeps=tuple(s[2] for s in schedule),
                )
                if error <= 1:
                    if pending:
                        # Transfer ownership before commit. A failing commit may
                        # already have advanced the external engine.
                        pending = False
                        receipt = solver.commit()
                    else:
                        receipt = _mechanics(solver, state_in, state_out, control, dt=dt, **options)
                    return self._finish(receipt, interval, **diagnostics)
            finally:
                if pending:
                    solver.rollback()
            control.clear_actuation()
            if iteration < self.max_iterations:
                weight = self.relaxation
                if callable(weight):
                    weight = finite_real(
                        self.relaxation(previous, residual, last_weight), "relaxation"
                    )
                previous, last_weight = residual, weight
                guess.joint_q[:] += weight * dq
                guess.joint_qd[:] += weight * dv
        rows = tuple(WorldProgress(s, s.tick, 0, WorldStatus.REJECTED, 0.0) for s in trial.stamps)
        return self._finish(
            StepReceipt(rows, reason="FixedPoint did not converge"), interval, **diagnostics
        )
