"""Common scheduling, trajectory sampling and load exchange for drive algorithms."""

import math
from types import MappingProxyType

from ..effort import EffortTransfer, _EffortInterval
from ..interpolation import Linear as LinearInterpolation
from ..predictors import Constant
from .base import CouplingAlgorithm


def _schedule(actuators, state, dt):
    """Preflight every participant before advancing any of them."""
    return [item for drive, h in actuators.items() for item in drive._schedule(state, dt, h)]


def _serial_transfer(average_effort, legacy=None):
    if type(average_effort) is not bool:
        raise TypeError("average_effort must be boolean")
    if legacy is not None:
        if average_effort and EffortTransfer(legacy) is not EffortTransfer.MEAN:
            raise ValueError("average_effort conflicts with effort_transfer")
        return EffortTransfer(legacy)
    return EffortTransfer.MEAN if average_effort else EffortTransfer.END


def _report(receipt, **details):
    from ...sim._receipt import StepReceipt

    original = receipt.diagnostics
    data = dict(original) if isinstance(original, dict) else {}
    if original is not None and not isinstance(original, dict):
        data["mechanics"] = original
    data["coupling"] = details
    if all(receipt.accepted):
        details["mechanical_substeps"] = tuple(
            row.completed_substeps or 1 for row in receipt.progress
        )
    return StepReceipt(receipt.progress, receipt.reason, data)


def _mechanics(solver, state_in, state_out, control, *, dt, **options):
    from ...sim._interval import advance_interval

    return advance_interval(solver, state_in, state_out, control, dt=dt, **options)


class _DriveCoupling(CouplingAlgorithm):
    """Shared actuator operations, independent of iteration and publication policy."""

    def __init__(
        self,
        *,
        motion_predictor=None,
        effort_predictor=None,
        effort_transfer=EffortTransfer.END,
        interpolation=None,
        exchange=None,
        predictor=None,
    ):
        if predictor is not None and motion_predictor is not None:
            raise ValueError("use motion_predictor or its alias predictor, not both")
        self.motion_predictor = motion_predictor if predictor is None else predictor
        self.effort_transfer = EffortTransfer(effort_transfer)
        self.effort_predictor = effort_predictor
        self._pending_effort = None
        if self.effort_transfer is EffortTransfer.PREDICTED_MEAN:
            if effort_predictor is None:
                raise ValueError("PREDICTED_MEAN requires an effort_predictor")
            if effort_predictor is self.motion_predictor:
                raise ValueError("use separate motion_predictor and effort_predictor instances")
            if not callable(getattr(effort_predictor, "predict_effort", None)):
                raise TypeError("effort_predictor must implement predict_effort")
        elif effort_predictor is not None:
            raise ValueError("effort_predictor requires EffortTransfer.PREDICTED_MEAN")
        self._drive_options = (
            self.motion_predictor is not None
            or effort_predictor is not None
            or interpolation is not None
            or self.effort_transfer is not self._default_transfer
        )
        self.interpolation = LinearInterpolation() if interpolation is None else interpolation
        self.exchange = exchange
        if self.motion_predictor is not None and not callable(
            getattr(self.motion_predictor, "predict", None)
        ):
            raise TypeError("motion_predictor must implement predict(state, *, dt)")
        if not callable(self.interpolation) or (exchange is not None and not callable(exchange)):
            raise TypeError("interpolation and exchange must be callable")

    _default_transfer = EffortTransfer.END

    def _validate_exchange(self):
        if self._drive_options:
            raise ValueError("drive predictors, interpolation and effort transfer require actuators")
        if self.exchange is None:
            raise ValueError("provide exchange(name, states, control) for independent solvers")

    @property
    def predictor(self):
        """Compatibility spelling for the previous motion-only API."""
        return Constant() if self.motion_predictor is None else self.motion_predictor

    def reset(self):
        self._pending_effort = None
        for predictor in (self.motion_predictor, self.effort_predictor):
            if hasattr(predictor, "reset"):
                predictor.reset()

    def update(self, state_in, state_out, *, dt):
        pending, self._pending_effort = self._pending_effort, None
        if hasattr(self.motion_predictor, "update"):
            self.motion_predictor.update(state_in, state_out, dt=dt)
        if pending is not None and hasattr(self.effort_predictor, "update_effort"):
            self.effort_predictor.update_effort(
                state_in, state_out, tuple(pending.mean.tolist()), commands=pending.commands, dt=dt
            )

    def _interval(self, schedule, state, control, dt):
        if self.effort_transfer is EffortTransfer.END:
            return None
        return _EffortInterval(
            self.effort_transfer, self.effort_predictor, schedule, state, control, dt
        )

    def _finish(self, receipt, interval, **details):
        from ...sim._receipt import StepStatus

        details["effort_transfer"] = self.effort_transfer.value
        if interval is not None:
            details.update(interval.diagnostics())
            if self.effort_predictor is not None and receipt.status is StepStatus.ACCEPTED:
                self._pending_effort = interval
        return _report(receipt, **details)

    def _predict(self, state, dt):
        if self.motion_predictor is None:
            return state
        end = self.motion_predictor.predict(state, dt=dt)
        if end is state:
            return state
        if (
            getattr(end, "model_id", None) != state.model_id
            or end.world_keys != state.world_keys
            or end.stamps != state.stamps
            or end.time != state.time
            or getattr(end.joint_q, "shape", None) != state.joint_q.shape
            or getattr(end.joint_qd, "shape", None) != state.joint_qd.shape
        ):
            raise ValueError("predictor must return motion based on the current input frame")
        return end

    def _advance(self, schedule, state, control, end, dt, interval, *, frozen=False):
        samples = {}
        for drive, h, count, offset in schedule:
            if not count:
                continue
            current, output = drive.state(state), drive.state()
            elapsed = 0.0
            for k in range(1, count + 1):
                time = min(dt, max(0.0, offset + k * h))

                def motion_at(fraction, start=offset + (k - 1) * h, period=h):
                    if end is state:
                        return state
                    sample_time = start + fraction * period
                    if sample_time < -1e-10 * dt:
                        raise ValueError("motion sample precedes the available exchange interval")
                    if sample_time <= 0:
                        return state
                    if sample_time >= dt or math.isclose(sample_time, dt, rel_tol=1e-12):
                        return end
                    return self.interpolation(state, end, time=sample_time, dt=dt)

                if end is state:
                    drive.step(state, control, current, output, dt=h)
                else:
                    drive.step(motion_at(1.0), control, current, output, dt=h, motion_at=motion_at)
                current, output = output, current
                if interval is not None:
                    # Clip the first right-end sample to this interval and hold
                    # the last sample over any remaining fraction of a period.
                    weight = ((dt if k == count else time) - elapsed) / dt
                    elapsed = time
                    for member in drive.members:
                        interval.collect(
                            control._pending_actuation(),
                            member,
                            current.actuator(member),
                            weight=weight,
                            first=k == 1,
                            last=k == count,
                        )
            for member in drive.members:
                samples[member] = current.actuator(member)
        for drive, h, count, offset in schedule:
            if (
                offset + count * h < dt
                and not math.isclose(offset + count * h, dt)
                and any(getattr(m.controller, "timestep", None) for m in drive.members)
            ):
                trial = (
                    control._stage_held_actuation(state)
                    if control._prepared is None
                    else control._pending_actuation()
                )
                samples.update(trial.advance_controllers(drive.members, dt))
        if not frozen and self.exchange is not None and samples:
            self.exchange(MappingProxyType(samples), control)
