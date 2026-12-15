from dataclasses import dataclass

from ...core.validation import finite_real
from .base import Transmission


@dataclass(frozen=True, slots=True)
class FixedTransmission(Transmission):
    """Signed ratios in actuator coordinates per joint coordinate."""

    ratios: tuple[float, ...]

    def __post_init__(self):
        Transmission.__post_init__(self)
        ratios = tuple(finite_real(r, "transmission ratio") for r in self.ratios)
        if (len(self.joints) or 1) != len(ratios) or not all(ratios):
            raise ValueError("provide one nonzero ratio per transmission joint")
        object.__setattr__(self, "ratios", ratios)

    def position_jacobian(self, q):
        return sum(r * x for r, x in zip(self.ratios, q, strict=True)), self.ratios


def FixedGear(joint=None, ratio: float = 1.0) -> FixedTransmission:
    """A signed ratio. Omit the joint to bind it later in ModelBuilder."""
    return FixedTransmission(() if joint is None else (joint,), (ratio,))
