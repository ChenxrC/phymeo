"""Per-actuator supply conditioning before physical model evaluation."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..command import CommandOutput


@dataclass(frozen=True, slots=True)
class PowerSupply(ABC):
    def initial_memory(self) -> tuple[float, ...]:
        return ()

    @abstractmethod
    def apply(self, command, position, velocity, memory, dt) -> CommandOutput:
        """Return a conditioned model input of the same type and candidate supply state."""
