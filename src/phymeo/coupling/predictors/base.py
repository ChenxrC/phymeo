"""Mechanical motion forecasts and optional port effort forecasts."""

from abc import ABC, abstractmethod

from ...core.validation import finite_real


def _history_key(state, dt):
    return state.model_id, state.stamps, state.time, dt


class Predictor(ABC):
    """Forecast from a confirmed frame. Only update() may learn from a new frame."""

    @abstractmethod
    def predict(self, state, *, dt):
        """Return state for a hold, or edit and return a fresh state.snapshot()."""

    def update(self, state_in, state_out, *, dt):
        """Observe a fully accepted communication interval."""

    def reset(self):
        """Forget any learned trajectory."""


class Constant(Predictor):
    """Hold the initial pose and velocity, or the last observed port efforts."""

    def predict(self, state, *, dt):
        return state

    def predict_effort(self, state, effort, *, commands, dt):
        return effort


class Linear(Predictor):
    """Constant velocity for motion or extrapolation from two measured means."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._last = self._previous = self._mean = None

    def predict_effort(self, state, effort, *, commands, dt):
        if self._last != _history_key(state, dt) or self._previous is None:
            return effort
        return tuple(2 * y - x for x, y in zip(self._previous, self._mean, strict=True))

    def update_effort(self, state_in, state_out, mean, *, commands, dt):
        self._previous = self._mean if self._last == _history_key(state_in, dt) else None
        self._mean = mean
        self._last = _history_key(state_out, dt)

    def predict(self, state, *, dt):
        dt = finite_real(dt, "dt")
        if dt < 0 or state.joint_q.shape != state.joint_qd.shape:
            raise ValueError("Linear requires nonnegative dt and scalar joint coordinates")
        end = state.snapshot()
        end.joint_q[:] += dt * state.joint_qd
        return end
