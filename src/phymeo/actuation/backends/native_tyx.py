"""Optional TYX execution of Newton explicit actuator groups, with no Warp runtime."""

from dataclasses import dataclass

from ...core.capabilities import Capabilities
from ..controllers import PD, PID, ExternalController
from ..limits import CurrentDutyLimit, EffortLimit, EffortSpeedLimit
from ..models import DCMotor, IdealMotor
from ..power import IdealPowerSupply
from .base import Backend


@dataclass(frozen=True, slots=True)
class NativeTYX(Backend):
    """Run the Newton controller, clamp and motor kernels in FP32 on CUDA or CPU C++."""

    device: str = "cpu"
    capabilities = Capabilities(
        variable_dt=True, substepping=True, trial_step=True, rollback=True, reset=True
    )

    def __post_init__(self):
        if self.device not in ("cpu", "cuda:0"):
            raise ValueError("NativeTYX requires cpu or cuda:0")

    def batch_key(self, spec):
        if type(spec.model) not in (DCMotor, IdealMotor):
            raise ValueError("NativeTYX supports DCMotor and IdealMotor")
        if spec.controller is not None and type(spec.controller) not in (
            PD,
            PID,
            ExternalController,
        ):
            raise ValueError(
                "NativeTYX supports PD, PID, ExternalController and open-loop commands"
            )
        if type(spec.power_supply) is not IdealPowerSupply:
            raise ValueError("NativeTYX currently requires a fixed ideal supply")
        limit_types = tuple(type(item) for item in spec.limits)
        if type(spec.model) is DCMotor:
            if any(t is not CurrentDutyLimit for t in limit_types):
                raise ValueError("DCMotor accepts only duty limits, use a separate joint cap")
        elif any(t not in (EffortLimit, EffortSpeedLimit) for t in limit_types):
            raise ValueError("an ideal effort drive requires effort limits")
        return (
            type(spec.model),
            type(spec.controller),
            getattr(spec.controller, "timestep", None),
            limit_types,
        )

    def compile_batch(self):
        from ._tyx_batch import NewtonBatch

        return NewtonBatch(self.device)

    def evaluate(self, model, command, position, velocity, memory, dt):
        raise TypeError("NativeTYX evaluates complete control chains through Actuator.step()")
