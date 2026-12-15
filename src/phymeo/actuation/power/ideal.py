from dataclasses import dataclass

from ..command import CommandOutput
from .base import PowerSupply


@dataclass(frozen=True, slots=True)
class IdealPowerSupply(PowerSupply):
    """Unrestricted supply for models without energy storage or source constraints."""

    def apply(self, command, position, velocity, memory, dt):
        return CommandOutput(command)
