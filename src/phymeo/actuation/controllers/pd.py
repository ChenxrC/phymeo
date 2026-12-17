"""Explicit PD on measured position and velocity with optional feedforward."""

from dataclasses import dataclass

from ...core.validation import finite_real
from ..command import CommandOutput, PDCommand, scalar_command
from ..signals import Signal, controller_output
from .base import Controller, controller_period


def pd_effort(q, qd, target, rate, kp, kd, feedforward):
    """Unbounded explicit effort. Also accepts drive-order batches."""
    return feedforward + kp * (target - q) + kd * (rate - qd)


@dataclass(frozen=True, slots=True)
class PD(Controller):
    """Adapter for the explicit position and velocity law used by joint drives."""

    kp: float
    kd: float = 0.0
    bias: float = 0.0
    output_space: str | None = None
    output: Signal | None = None
    timestep: float | None = None

    @property
    def output_type(self):
        return type(scalar_command(self.output, 0.0))

    def __post_init__(self):
        object.__setattr__(self, "timestep", controller_period(self.timestep))
        output = controller_output(self.output, self.output_space)
        object.__setattr__(self, "output", output)
        if output in (Signal.EFFORT, Signal.DUTY):
            object.__setattr__(self, "output_space", output.value)
        object.__setattr__(self, "bias", finite_real(self.bias, "bias"))
        for key in ("kp", "kd"):
            value = finite_real(getattr(self, key), key)
            if value < 0:
                raise ValueError("PD gains must be nonnegative")
            object.__setattr__(self, key, value)

    def initial_command(self, position, velocity):
        return PDCommand(q=position)

    def compute(self, command, position, velocity, memory, dt):
        effort = pd_effort(
            position,
            velocity,
            command.q,
            command.qd,
            self.kp,
            self.kd,
            self.bias + command.feedforward,
        )
        return CommandOutput(scalar_command(self.output, effort))
