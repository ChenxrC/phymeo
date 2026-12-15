"""Immutable step samples. Component configuration never owns evolving state."""

from dataclasses import dataclass, fields
from types import MappingProxyType

from ..core.validation import finite_real


def checked_memory(values):
    return tuple(finite_real(x, "component memory") for x in values)


@dataclass(frozen=True, slots=True)
class ActuatorOutput:
    """One requested actuator effort and the candidate memory for the next step."""

    effort: float
    memory: tuple[float, ...] = ()
    telemetry: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "effort", finite_real(self.effort, "actuator effort"))
        memory = checked_memory(self.memory)
        object.__setattr__(self, "memory", memory)
        items = tuple((name, finite_real(value, name)) for name, value in self.telemetry)
        if len(dict(items)) != len(items) or "effort" in dict(items):
            raise ValueError("duplicate telemetry or reserved effort field")
        object.__setattr__(self, "telemetry", items)


@dataclass(frozen=True, slots=True)
class ElectricalState:
    """DC telemetry for the accepted step, in SI units. Positive current draws power."""

    requested_duty: float
    supply_voltage: float
    terminal_voltage: float
    motor_current: float
    supply_current: float
    supply_conductance: float


@dataclass(frozen=True, slots=True)
class ActuatorState:
    """Entry motion, requested and limited actuator effort, and end-of-step memory."""

    name: str
    world: int
    position: float
    velocity: float
    requested_effort: float = 0.0
    effort: float = 0.0
    memory: tuple[float, ...] = ()
    sensor_memory: tuple[float, ...] = ()
    controller_memory: tuple[float, ...] = ()
    power_memory: tuple[float, ...] = ()
    measured_position: float = 0.0
    measured_velocity: float = 0.0
    electrical: ElectricalState | None = None
    telemetry: tuple[tuple[str, float], ...] = ()
    command_memory: tuple = ()

    @property
    def outputs(self):
        """Read-only SI measurements and the final mechanical effort of this step."""
        result = dict(self.telemetry)
        if self.electrical is not None:
            result.update(
                (f.name, getattr(self.electrical, f.name)) for f in fields(self.electrical)
            )
        result["effort"] = self.effort
        return MappingProxyType(result)
