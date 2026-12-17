from dataclasses import dataclass

from ...core.capabilities import Capabilities
from .base import Backend


@dataclass(frozen=True, slots=True)
class Host(Backend):
    """Synchronous evaluation of a Python actuator model."""

    capabilities = Capabilities(
        variable_dt=True, substepping=True, trial_step=True, rollback=True, reset=True
    )

    def evaluate(self, model, command, position, velocity, memory, dt):
        return model.compute(command, position, velocity, memory, dt)
