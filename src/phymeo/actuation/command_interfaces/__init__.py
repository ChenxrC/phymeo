"""Pure, per-frame command processing before feedback control."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..command import ActuatorCommand


@dataclass(frozen=True, slots=True)
class CommandInterface(ABC):
    def initial_memory(self, default: ActuatorCommand) -> tuple[ActuatorCommand, ...]:
        return ()

    @abstractmethod
    def apply(self, command, memory, dt):
        """Return a command and the next immutable history of accepted inputs."""


@dataclass(frozen=True, slots=True)
class Delay(CommandInterface):
    """Delay commands by accepted steps, filling startup history with reset defaults."""

    steps: int

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 0:
            raise ValueError("delay steps must be a nonnegative integer")

    def initial_memory(self, default):
        return (default,) * self.steps

    def apply(self, command, memory, dt):
        if not self.steps:
            return command, ()
        return memory[0], (*memory[1:], command)


__all__ = ["CommandInterface", "Delay"]
