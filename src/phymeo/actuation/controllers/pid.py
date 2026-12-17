"""Configuration for the explicit Newton PID controller."""

from dataclasses import dataclass

from ...core.validation import finite_real
from ..command import CommandOutput, PDCommand, scalar_command
from ..signals import Signal, controller_output
from .base import Controller, controller_period


@dataclass(frozen=True, slots=True)
class PID(Controller):
    """Integral memory is committed by PhyMeo only with the accepted mechanical frame."""

    kp: float
    ki: float
    kd: float = 0.0
    integral_max: float | None = None
    bias: float = 0.0
    output_space: str | None = None
    output: Signal | None = None
    timestep: float | None = None
    prefers_tyx = True

    def __post_init__(self):
        object.__setattr__(self, "timestep", controller_period(self.timestep))
        for key in ("kp", "ki", "kd", "integral_max", "bias"):
            if key == "integral_max" and self.integral_max is None:
                continue
            value = finite_real(getattr(self, key), key)
            if key != "bias" and value < 0:
                raise ValueError(f"{key} must be nonnegative")
            object.__setattr__(self, key, value)
        output = controller_output(self.output, self.output_space)
        object.__setattr__(self, "output", output)
        if output in (Signal.EFFORT, Signal.DUTY):
            object.__setattr__(self, "output_space", output.value)

    @property
    def output_type(self):
        return type(scalar_command(self.output, 0.0))

    def initial_command(self, position, velocity):
        return PDCommand(q=position)

    def initial_memory(self):
        return (0.0,)

    def compute(self, command, position, velocity, memory, dt):
        # Host path for user-defined models. Native motors still use Newton's TYX batch.
        error = command.q - position
        integral = memory[0] + error * dt
        if self.integral_max is not None:
            integral = max(-self.integral_max, min(self.integral_max, integral))
        value = (
            self.bias
            + command.feedforward
            + self.kp * error
            + self.ki * integral
            + self.kd * (command.qd - velocity)
        )
        return CommandOutput(scalar_command(self.output, value), (integral,))
