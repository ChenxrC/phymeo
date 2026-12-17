"""Per-axis increment DMDc in the actuator's physical coordinates."""

from collections import deque

import numpy as np


def ridge(features, targets, mu):
    """Solve a regularized least-squares problem separately for each axis."""
    x, y = np.asarray(features), np.asarray(targets)
    reg = np.sqrt(mu) * np.eye(x.shape[-1])
    zeros = np.zeros((len(reg), y.shape[-1]))
    return np.stack(
        [
            np.linalg.lstsq(np.vstack((a, reg)), np.vstack((b, zeros)), rcond=None)[0]
            for a, b in zip(x.transpose(1, 0, 2), y.transpose(1, 0, 2), strict=True)
        ]
    )


class AxisDMDc:
    """Predict position and speed increments from position, speed and effort.

    The callback returns a row per axis in the same order as indices.
    Train only when the coupled step has published a mechanical frame.
    """

    def __init__(self, observe, indices, *, scale=1.0, window=20, mu=0.001, initial=None):
        self.observe = observe
        self.indices = list(indices)
        self.scale = np.asarray(scale)
        self.mu = mu
        self.features = deque(maxlen=window)
        self.deltas = deque(maxlen=window)
        self.initial = initial
        self.reset()

    def reset(self):
        self.features.clear()
        self.deltas.clear()
        self.last = self.initial

    def predict(self, state, *, dt):
        if len(self.features) < 3:
            return state
        weights = ridge(self.features, self.deltas, self.mu)
        delta = np.einsum("ij,ijk->ik", self.last, weights)
        end = state.snapshot()
        end.joint_q[self.indices] += delta[:, 0] / self.scale
        end.joint_qd[self.indices] += delta[:, 1] / self.scale
        return end

    def update(self, state_in, state_out, *, dt):
        current = np.asarray(self.observe(state_out), dtype=float)
        if self.last is not None:
            self.features.append(self.last)
            self.deltas.append(current[:, :2] - self.last[:, :2])
        self.last = current
