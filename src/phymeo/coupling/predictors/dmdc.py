"""Windowed dynamic mode decomposition with control for one fixed-rate world."""

from collections import deque

import numpy as np

from .base import Linear, Predictor, _history_key


class DMDc(Predictor):
    """Fit [q, v] transitions with accepted joint drive effort as the input.

    Forecast under the last applied effort. Use constant velocity until enough
    contiguous samples exist, after a rate change, or without a drive readback.

    As an effort predictor, fit the next measured mean from the previous
    measured mean, current mechanical state and held actuator commands. Hold
    the accepted port values during warm-up. Use one instance per role.
    """

    def __init__(self, *, window=64, min_samples=4):
        if (
            type(window) is not int
            or type(min_samples) is not int
            or not 1 <= min_samples <= window
        ):
            raise ValueError("require integer 1 <= min_samples <= window")
        self.min_samples = min_samples
        self._rows = deque(maxlen=window)
        self.reset()

    @property
    def sample_count(self):
        return len(self._rows)

    def reset(self):
        self._rows.clear()
        self._last = None
        self._mean = None

    def _fit(self, row):
        inputs, targets = zip(*self._rows, strict=True)
        coefficients = np.linalg.lstsq(np.stack(inputs), np.stack(targets), rcond=None)[0]
        return row @ coefficients

    def predict(self, state, *, dt):
        if len(state.world_keys) != 1:
            raise ValueError("DMDc requires one world per predictor")
        end = Linear().predict(state, dt=dt)
        if self._last != _history_key(state, dt) or self.sample_count < self.min_samples:
            return end
        row = np.concatenate((state.joint_q, state.joint_qd, state.drive_effort))
        x = self._fit(row)
        end.joint_q[:], end.joint_qd[:] = np.split(x, 2)
        return end

    def update(self, state_in, state_out, *, dt):
        if self._last != _history_key(state_in, dt):
            self.reset()
        if state_out.drive_effort is None:
            self.reset()
            return
        x = np.concatenate((state_in.joint_q, state_in.joint_qd, state_out.drive_effort))
        y = np.concatenate((state_out.joint_q, state_out.joint_qd))
        self._rows.append((x, y))
        self._last = _history_key(state_out, dt)

    def predict_effort(self, state, effort, *, commands, dt):
        if len(state.world_keys) != 1:
            raise ValueError("DMDc requires one world per predictor")
        if self._last != _history_key(state, dt) or self.sample_count < self.min_samples:
            return effort
        return self._fit(np.concatenate((self._mean, state.joint_q, state.joint_qd, commands)))

    def update_effort(self, state_in, state_out, mean, *, commands, dt):
        if self._last != _history_key(state_in, dt):
            self.reset()
        if self._mean is not None:
            x = np.concatenate((self._mean, state_in.joint_q, state_in.joint_qd, commands))
            self._rows.append((x, np.asarray(mean)))
        self._mean = mean
        self._last = _history_key(state_out, dt)
