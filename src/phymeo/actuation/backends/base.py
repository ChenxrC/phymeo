"""Execution boundary for a physical actuator model."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ...core.capabilities import Capabilities
from ..models import ActuatorModel
from ..state import ActuatorOutput


@dataclass(frozen=True, slots=True)
class Backend(ABC):
    capabilities = Capabilities()

    def validate(self, model: ActuatorModel) -> None:
        """Reject unsupported physical models during scene compilation."""

    def batch_key(self, spec):
        """Return a hashable execution signature, or None for scalar host evaluation."""
        for stage in (spec.controller, spec.model, *spec.limits):
            if getattr(stage, "requires_tyx", False):
                raise ValueError(f"{type(stage).__name__} requires NativeTYX")
        return None

    def compile_batch(self):
        """Return a batch evaluator whose scratch storage never owns accepted state."""
        raise NotImplementedError("this backend does not batch actuators")

    @abstractmethod
    def evaluate(self, model, command, position, velocity, memory, dt) -> ActuatorOutput:
        """Compute a candidate from accepted memory, without committing runtime state."""
