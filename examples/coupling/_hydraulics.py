"""Bulldozer-specific valve features, coordinate convention and endpoint hold."""

from collections import deque

import numpy as np
from _prediction import ridge

from phymeo.actuation.transmissions import Transmission

CYLINDERS = ("pitch", "lift")


class CylinderStroke(Transmission):
    """Hydraulic compression increases as the mechanical slide retracts."""

    def position_jacobian(self, q):
        return 0.15 - q[0], (-1.0,)


def hold_endpoint(start, end, *, time, dt):
    """The original six-input interface holds one forecast over all eight substeps."""
    return end


class Closure4:
    """Estimate each cylinder's next mean force from stroke, speed, last mean and valve closure."""

    def __init__(self, drives, *, window=20, mu=0.001, valve_tau=0.01):
        self.drives = drives
        self.mu, self.valve_tau = mu, valve_tau
        self.features = deque(maxlen=window)
        self.targets = deque(maxlen=window)
        self.reset()

    def reset(self):
        self.features.clear()
        self.targets.clear()
        self.opening = np.zeros(len(self.drives) * 2)
        self.previous_mean = None
        self.set_command(0.0, 0.0)

    def set_command(self, pitch, lift):
        # The four worlds receive the same lever trace.
        self.levers = np.tile([pitch, lift], len(self.drives))

    def _interval(self, state, dt):
        # Mechanical coordinates are pitch then lift. Predictor outputs follow port order.
        order = [
            2 * w + CYLINDERS.index(name)
            for w, drive in enumerate(self.drives)
            for name in state.actuator(drive).ports
        ]
        command = self.levers[order]
        ratio = dt / self.valve_tau
        difference = self.opening - command
        closure = 1 - (command + difference * (-np.expm1(-ratio) / ratio))
        next_opening = command + difference * np.exp(-ratio)
        features = None
        if self.previous_mean is not None:
            features = np.column_stack(
                (state.joint_q[order], state.joint_qd[order], self.previous_mean, closure)
            )
        return features, next_opening

    def predict_effort(self, state, effort, *, commands, dt):
        if len(self.features) < self.features.maxlen:
            return effort
        features, _ = self._interval(state, dt)
        weights = ridge(self.features, self.targets, self.mu)
        # Train on mechanical forces. Return the opposite sign at the hydraulic ports.
        return -np.einsum("ij,ijk->ik", features, weights).ravel()

    def update_effort(self, state_in, state_out, mean, *, commands, dt):
        features, self.opening = self._interval(state_in, dt)
        self.previous_mean = -np.asarray(mean)
        if features is not None:
            self.features.append(features)
            self.targets.append(self.previous_mean[:, None])
