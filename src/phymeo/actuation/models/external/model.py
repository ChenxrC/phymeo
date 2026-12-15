"""Backend-neutral black box with one effort port and explicit, replayable memory."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ....core.validation import finite_real
from ...backends.external import ExternalBackend, ExternalResult
from ...command import DutyCommand, EffortCommand, PortCommand, scalar_command
from ...signals import Signal
from ...state import ActuatorOutput
from ..base import ActuatorModel
from ..descriptor import ModelDescriptor, identifier


@dataclass(frozen=True, slots=True, init=False)
class ExternalModel(ActuatorModel):
    """Bind a port contract to an immutable external implementation."""

    descriptor: ModelDescriptor
    backend: ExternalBackend
    name: str | None
    fixed_dt: float | None

    def __init__(
        self,
        *,
        backend,
        name=None,
        descriptor=None,
        type_id=None,
        version=None,
        mechanical_port=None,
        inputs=None,
        outputs=None,
        fixed_dt=None,
    ):
        if descriptor is None:
            descriptor = ModelDescriptor(
                type_id=type_id,
                version="1" if version is None else version,
                mechanical_port=mechanical_port,
                inputs=inputs,
                outputs=outputs,
            )
        elif any(v is not None for v in (type_id, version, mechanical_port, inputs, outputs)):
            raise ValueError("supply a descriptor or inline port declarations")
        if not isinstance(descriptor, ModelDescriptor):
            raise TypeError("expected ModelDescriptor")
        if not isinstance(backend, ExternalBackend):
            raise TypeError("expected an ExternalBackend with explicit numerical state")
        if name is not None:
            identifier(name, "model name")
        if fixed_dt is not None:
            fixed_dt = finite_real(fixed_dt, "fixed_dt")
            if fixed_dt <= 0:
                raise ValueError("fixed_dt must be positive")
        object.__setattr__(self, "descriptor", descriptor)
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "fixed_dt", fixed_dt)

    def validate(self):
        self.backend.validate(self.descriptor)

    def initial_memory(self):
        return self.backend.initial_memory()

    def initial_command(self, position, velocity):
        return PortCommand(tuple((k, p.default) for k, p in self.descriptor.commands))

    def controller_command_type(self, initial):
        return type(scalar_command(self.descriptor.input_signal, 0.0))

    def controller_command(self, command):
        """A scalar controller can drive exactly one matching command port."""
        if isinstance(command, DutyCommand):
            value = command.duty
        elif isinstance(command, EffortCommand):
            value = command.effort
        elif isinstance(command, PortCommand) and len(command.entries) == 1:
            key, value = command.entries[0]
            if key != self.descriptor.input_signal.value:
                raise TypeError(f"unexpected controller signal {key}")
        else:
            raise TypeError("expected a scalar controller command")
        ((name, _),) = self.descriptor.commands
        return PortCommand(((name, value),))

    def compute(self, command, position, velocity, memory, dt):
        if self.fixed_dt is not None and dt != self.fixed_dt:
            raise ValueError(f"{self.descriptor.type_id} requires dt={self.fixed_dt}")
        values = dict(command.entries)
        descriptor = self.descriptor
        inputs = {}
        for name, port in descriptor.inputs.items():
            if port.source == "motion":
                value = position if port.signal is Signal.POSITION else velocity
            else:
                value = values[name]
            inputs[port.variable] = finite_real(value / descriptor.factor(port), name)
        result = self.backend.evaluate(MappingProxyType(inputs), memory, dt)
        if not isinstance(result, ExternalResult) or not isinstance(result.outputs, Mapping):
            raise TypeError("external adapter must return ExternalResult with named outputs")
        effort = None
        telemetry = []
        for name, port in descriptor.outputs.items():
            if port.variable not in result.outputs:
                raise ValueError(f"{descriptor.type_id} missing output {port.variable!r}")
            value = finite_real(result.outputs[port.variable], name) * descriptor.factor(port)
            if port.signal is Signal.EFFORT:
                effort = value
            if name != "effort":
                telemetry.append((name, value))
        return ActuatorOutput(effort, result.memory, tuple(telemetry))
