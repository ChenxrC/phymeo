"""Immutable step samples. Component configuration never owns evolving state."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..backends.external._memory import Memory
from ..backends.external._memory import ReplayMemory as ReplayMemory
from ..backends.external._memory import checked_memory as checked_memory
from ..backends.external._memory import same_memory_layout as same_memory_layout
from ..core.validation import finite_real


def signal_value(value, name):
    """Copy scalar or vector signals before caching them in a command or a frame."""
    if isinstance(value, (tuple, list)):
        return tuple(finite_real(x, name) for x in value)
    return finite_real(value, name)


@dataclass(frozen=True, slots=True)
class ActuatorOutput:
    """Scalar or port-indexed requested efforts and the candidate memory for the next step."""

    effort: float | Mapping[str, float]
    memory: Memory = ()
    telemetry: tuple[tuple[str, float | tuple[float, ...]], ...] = ()

    def __post_init__(self):
        if isinstance(self.effort, Mapping):
            efforts = {k: finite_real(v, f"{k} effort") for k, v in self.effort.items()}
            object.__setattr__(self, "effort", MappingProxyType(efforts))
        else:
            object.__setattr__(self, "effort", finite_real(self.effort, "actuator effort"))
        memory = checked_memory(self.memory)
        object.__setattr__(self, "memory", memory)
        items = tuple((name, signal_value(value, name)) for name, value in self.telemetry)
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
class LineSample:
    """World points, unit directions per segment and net force per point at step entry."""

    length: float
    points: tuple[tuple[float, ...], ...]
    directions: tuple[tuple[float, ...], ...]
    forces: tuple[tuple[float, ...], ...]

    @property
    def direction(self):
        if len(self.directions) != 1:
            raise ValueError("a routed tendon has several directions; use directions")
        return self.directions[0]

    @property
    def force_start(self):
        return self.forces[0]

    @property
    def force_end(self):
        return self.forces[-1]


@dataclass(frozen=True, slots=True)
class PortState:
    """One mechanical port at step entry with its requested and transmitted loads."""

    position: float
    velocity: float
    requested_effort: float = 0.0
    effort: float = 0.0
    line: LineSample | None = None
