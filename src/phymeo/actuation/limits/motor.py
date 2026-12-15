"""Parameter declarations for Newton effort-speed and current-duty clamps."""

from dataclasses import dataclass

from ...core.validation import finite_real
from .base import Limit


@dataclass(frozen=True, slots=True)
class EffortSpeedLimit(Limit):
    """Torque-speed envelope for an ideal effort drive, in actuator coordinates."""

    saturation_effort: float
    velocity_limit: float
    max_motor_effort: float
    requires_tyx = True

    def __post_init__(self):
        for name in ("saturation_effort", "velocity_limit", "max_motor_effort"):
            v = finite_real(getattr(self, name), name)
            if v < 0 or (name == "velocity_limit" and not v):
                raise ValueError(f"invalid {name}")
            object.__setattr__(self, name, v)

    def apply(self, effort, position, velocity):
        raise TypeError("EffortSpeedLimit is evaluated in the NativeTYX batch")


@dataclass(frozen=True, slots=True)
class CurrentDutyLimit(Limit):
    """Limit duty before the motor. A zero max_current disables the current window."""

    max_current: float = 0.0
    max_duty: float = 1.0
    min_voltage_estimate: float = 1e-6
    requires_tyx = True

    def __post_init__(self):
        for name in ("max_current", "max_duty", "min_voltage_estimate"):
            v = finite_real(getattr(self, name), name)
            if (
                v < 0
                or (name == "max_duty" and v > 1)
                or (name == "min_voltage_estimate" and not v)
            ):
                raise ValueError(f"invalid {name}")
            object.__setattr__(self, name, v)

    def apply(self, effort, position, velocity):
        raise TypeError("CurrentDutyLimit is evaluated in the NativeTYX batch")
