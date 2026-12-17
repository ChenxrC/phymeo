"""Relaxation parameters. Iteration history belongs to one communication interval."""

from dataclasses import dataclass

import numpy as np

from ..core.validation import finite_real


@dataclass(frozen=True)
class Aitken:
    """Bounded vector Aitken relaxation on scaled interface residuals."""

    initial: float = 0.5
    minimum: float = 0.05
    maximum: float = 1.0

    def __post_init__(self):
        for value in (self.minimum, self.initial, self.maximum):
            finite_real(value, "relaxation")
        if not 0 < self.minimum <= self.initial <= self.maximum:
            raise ValueError("require 0 < minimum <= initial <= maximum")

    def __call__(self, previous, residual, weight):
        if previous is None:
            return self.initial
        change = residual - previous
        norm2 = change @ change
        if norm2 == 0:
            return weight
        return float(np.clip(-weight * (previous @ change) / norm2, self.minimum, self.maximum))
