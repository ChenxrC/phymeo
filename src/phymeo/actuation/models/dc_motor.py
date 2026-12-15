"""Newton average-voltage DC motor declaration. The kernel is in the TYX backend."""

from dataclasses import dataclass

from ...core.validation import finite_real
from ..command import DutyCommand
from ..signals import Signal
from .base import ActuatorModel
from .descriptor import ModelDescriptor, OutputPort, RotationalPort


@dataclass(frozen=True, slots=True)
class DCMotor(ActuatorModel):
    """Signed duty input, back EMF and algebraic winding current. SI units."""

    kt: float
    resistance: float
    supply_voltage: float
    requires_tyx = True
    descriptor = ModelDescriptor(
        type_id="electrical.dc_motor",
        mechanical_port=RotationalPort(),
        inputs={"duty": Signal.DUTY, "velocity": Signal.VELOCITY},
        outputs={
            "effort": Signal.EFFORT,
            "requested_duty": Signal.DUTY,
            "supply_voltage": Signal.VOLTAGE,
            "terminal_voltage": Signal.VOLTAGE,
            "motor_current": Signal.CURRENT,
            "supply_current": Signal.CURRENT,
            "supply_conductance": OutputPort("supply_conductance", unit="S"),
        },
    )

    def __post_init__(self):
        for name in ("kt", "resistance", "supply_voltage"):
            value = finite_real(getattr(self, name), name)
            if value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)

    def initial_command(self, position, velocity):
        return DutyCommand()

    def compute(self, command, position, velocity, memory, dt):
        raise TypeError("DCMotor is evaluated in the NativeTYX batch")
