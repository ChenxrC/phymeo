"""Ideal joint transmissions. Coordinates are always measured at the actuator."""

from dataclasses import dataclass
from math import cos, pi, sin, sqrt

from ...core.validation import finite_real
from ..models.descriptor import RotationalPort, TranslationalPort
from .base import Transmission
from .fixed_gear import FixedTransmission


@dataclass(frozen=True, slots=True)
class RotaryOnSlide(FixedTransmission):
    """Rotary shaft driving one linear joint, in radians per metre."""

    joint_kind = "prismatic"
    port_type = RotationalPort


def Screw(joint=None, *, lead: float) -> RotaryOnSlide:
    """Signed carriage travel in metres per shaft revolution."""
    lead = finite_real(lead, "screw lead")
    if not lead:
        raise ValueError("screw lead cannot be zero")
    return RotaryOnSlide(() if joint is None else (joint,), (2 * pi / lead,))


def RackPinion(joint=None, *, pitch_radius: float) -> RotaryOnSlide:
    """Positive pitch radius in metres. The rack moves along the joint axis."""
    radius = finite_real(pitch_radius, "pitch radius")
    if radius <= 0:
        raise ValueError("pitch radius must be positive")
    return RotaryOnSlide(() if joint is None else (joint,), (1 / radius,))


@dataclass(frozen=True, slots=True)
class _Differential(FixedTransmission):
    """Rotate one input at the scaled mean speed of two output shafts."""

    joint_kind = "revolute"
    port_type = RotationalPort


def Differential(left, right, *, ratio: float = 1.0) -> FixedTransmission:
    """Open differential with aligned wheel axes and signed final drive ratio."""
    half = finite_real(ratio, "differential ratio") / 2
    return _Differential((left, right), (half, half))


@dataclass(frozen=True, slots=True, kw_only=True)
class SliderCrank(Transmission):
    """Inline ram driving a revolute joint. At q + phase = 0 the ram is extended."""

    joint_kind = "revolute"
    port_type = TranslationalPort
    joints: tuple = ()
    crank: float
    rod: float
    phase: float = 0.0

    def __post_init__(self):
        Transmission.__post_init__(self)
        if len(self.joints) > 1:
            raise ValueError("slider crank needs one revolute joint")
        for attr in ("crank", "rod", "phase"):
            object.__setattr__(self, attr, finite_real(getattr(self, attr), attr))
        if not 0 < self.crank < self.rod:
            raise ValueError("slider crank requires 0 < crank < rod")

    def position_jacobian(self, q):
        angle = q[0] + self.phase
        a, b = self.crank * cos(angle), self.crank * sin(angle)
        reach = sqrt((self.rod - b) * (self.rod + b))
        # Rationalized offset avoids subtracting two nearly equal rod lengths.
        return self.crank + a - b * b / (reach + self.rod), (-b * (1 + a / reach),)
