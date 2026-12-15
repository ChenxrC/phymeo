from dataclasses import dataclass

from .base import Backend


@dataclass(frozen=True, slots=True)
class Host(Backend):
    """Synchronous evaluation of a Python actuator model."""

    def evaluate(self, model, command, position, velocity, memory, dt):
        return model.compute(command, position, velocity, memory, dt)
