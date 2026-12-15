"""Physical actuator interface at a single mechanical port."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..command import ActuatorCommand
from ..state import ActuatorOutput


@dataclass(frozen=True, slots=True)
class ActuatorModel(ABC):
    """Immutable law. Subclasses must keep all evolving state in the memory tuple."""

    descriptor = None

    def validate(self):
        """Validate resources without opening a stateful session."""

    def controller_command_type(self, initial):
        """Command class expected from the upstream controller."""
        return type(initial)

    def controller_command(self, command):
        return command

    @abstractmethod
    def initial_command(self, position: float, velocity: float) -> ActuatorCommand:
        """Declare input fields and their reset defaults in actuator space."""

    def initial_memory(self) -> tuple[float, ...]:
        return ()

    @abstractmethod
    def compute(self, command, position, velocity, memory, dt) -> ActuatorOutput:
        """Evaluate one candidate without mutating model, commands or external state."""
