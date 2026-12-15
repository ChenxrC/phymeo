"""Ideal conversion of an effort command into a force or torque."""

from dataclasses import dataclass

from ..command import EffortCommand
from ..signals import Signal
from ..state import ActuatorOutput
from .base import ActuatorModel
from .descriptor import ModelDescriptor, RotationalPort


@dataclass(frozen=True, slots=True)
class IdealMotor(ActuatorModel):
    """Pass through an actuator-space force or torque."""

    descriptor = ModelDescriptor(
        type_id="ideal.effort",
        mechanical_port=RotationalPort(),
        inputs={"effort": Signal.EFFORT},
        outputs={"effort": Signal.EFFORT},
    )

    def initial_command(self, position, velocity):
        return EffortCommand()

    def compute(self, command, position, velocity, memory, dt):
        return ActuatorOutput(command.effort)
