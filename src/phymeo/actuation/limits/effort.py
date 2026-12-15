"""Symmetric effort caps for both scalar actuators and joint batches."""

from dataclasses import dataclass

import numpy as np

from ...core.validation import finite_real
from .base import Limit


def limit_effort(effort, cap):
    return np.clip(effort, -cap, cap)


@dataclass(frozen=True, slots=True)
class EffortLimit(Limit):
    max_effort: float

    def __post_init__(self):
        cap = finite_real(self.max_effort, "actuator effort limit")
        if cap < 0:
            raise ValueError("actuator effort limit must be nonnegative")
        object.__setattr__(self, "max_effort", cap)

    def apply(self, effort, position, velocity):
        return min(self.max_effort, max(-self.max_effort, effort))
