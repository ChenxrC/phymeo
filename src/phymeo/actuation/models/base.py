"""Physical actuator interface for scalar or named mechanical ports."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

from ..command import ActuatorCommand
from ..state import ActuatorOutput

Motion = float | Mapping[str, float]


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
    def initial_command(self, position: Motion, velocity: Motion) -> ActuatorCommand:
        """Declare input fields and their reset defaults in actuator space."""

    def initial_memory(self) -> tuple[float, ...]:
        return ()

    @abstractmethod
    def compute(self, command, position: Motion, velocity: Motion, memory, dt) -> ActuatorOutput:
        """Evaluate once from accepted memory. Named ports receive read-only motion
        mappings and return one effort mapping keyed by the same names.
        """
