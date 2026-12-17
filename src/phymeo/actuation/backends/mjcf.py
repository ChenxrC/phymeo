"""Native MJCF actuator and transmission descriptors shared by compilers and backends."""

from dataclasses import dataclass

JOINT_TRANSMISSIONS = frozenset(("joint", "jointinparent"))


@dataclass(frozen=True)
class NativeGeneralActuation:
    dynamics: str
    gain_type: str
    bias_type: str
    dynamics_parameters: tuple
    gain_parameters: tuple
    bias_parameters: tuple
    activation_range: tuple | None
    activation_early: bool
    length_range: tuple | None = None
    activation_fields: tuple | None = None

    @property
    def activation_count(self):
        if self.activation_fields is not None:
            return len(self.activation_fields)
        return int(self.dynamics != "none")


@dataclass(frozen=True)
class NativeTendonActuator:
    name: str
    tendon: str
    gear: float
    control_range: tuple | None
    force_range: tuple | None
    gain: float
    position_feedback: float
    velocity_feedback: float
    general: NativeGeneralActuation | None = None


@dataclass(frozen=True)
class NativeTargetActuator:
    name: str
    transmission: str
    target: str
    reference_site: str | None
    gear: tuple
    control_range: tuple | None
    force_range: tuple | None
    gain: float
    position_feedback: float
    velocity_feedback: float
    general: NativeGeneralActuation | None = None
    authored_motor: bool = False
