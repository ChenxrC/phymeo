"""Local control laws operating on measured actuator feedback."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from ..command import ActuatorCommand, CommandOutput, EffortCommand


@dataclass(frozen=True, slots=True)
class Controller(ABC):
    """Declare the signal consumed by the actuator model via output_type."""

    output_type: ClassVar[type[ActuatorCommand]] = EffortCommand

    @abstractmethod
    def initial_command(self, position: float, velocity: float) -> ActuatorCommand:
        """Return held user setpoints at the initial measurement."""

    def initial_memory(self) -> tuple[float, ...]:
        return ()

    @abstractmethod
    def compute(self, command, position, velocity, memory, dt) -> CommandOutput:
        """Return the next model input and candidate controller memory."""
