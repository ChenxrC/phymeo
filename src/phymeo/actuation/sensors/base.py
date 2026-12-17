"""Actuator-local feedback. Physical motion is always kept separately."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ...core.validation import finite_real
from ..state import checked_memory


@dataclass(frozen=True, slots=True)
class Measurement:
    position: float
    velocity: float
    memory: tuple[float, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "position", finite_real(self.position, "measured position"))
        object.__setattr__(self, "velocity", finite_real(self.velocity, "measured velocity"))
        object.__setattr__(self, "memory", checked_memory(self.memory))


@dataclass(frozen=True, slots=True)
class Sensor(ABC):
    def signals(self, state):
        """Named SI observations on the accepted mechanical frame, independent of predictions."""
        return {}

    def initial_memory(self) -> tuple[float, ...]:
        return ()

    @abstractmethod
    def sample(self, position, velocity, memory, dt) -> Measurement:
        """Sample at step entry. A zero dt initializes feedback without advancing time."""
