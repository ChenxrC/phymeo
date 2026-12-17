"""Backend-neutral black box with one or more effort ports and explicit, replayable memory."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from ....core.capabilities import Capabilities
from ....core.validation import finite_real
from ...backends.external import ExternalBackend, ExternalResult
from ...command import DutyCommand, EffortCommand, PortCommand, scalar_command
from ...signals import Signal
from ...state import ActuatorOutput
from ..base import ActuatorModel
from ..descriptor import (
    InputPort,
    ModelDescriptor,
    OutputPort,
    bind_metadata,
    identifier,
    pack_input,
    read_output,
)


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
        mechanical_ports=None,
        inputs=None,
        outputs=None,
        fixed_dt=None,
    ):
        if not isinstance(backend, ExternalBackend):
            raise TypeError("expected an ExternalBackend with explicit numerical state")
        metadata = backend.port_metadata()
        if descriptor is None:
            descriptor = ModelDescriptor(
                type_id=type_id,
                version="1" if version is None else version,
                mechanical_port=mechanical_port,
                mechanical_ports=mechanical_ports,
                inputs=bind_metadata(metadata, "inputs", inputs, InputPort),
                outputs=bind_metadata(metadata, "outputs", outputs, OutputPort),
            )
        elif any(
            v is not None
            for v in (type_id, version, mechanical_port, mechanical_ports, inputs, outputs)
        ):
            raise ValueError("supply a descriptor or inline port declarations")
        elif not isinstance(descriptor, ModelDescriptor):
            raise TypeError("expected ModelDescriptor")
        elif metadata:
            descriptor = replace(
                descriptor,
                inputs=bind_metadata(metadata, "inputs", descriptor.inputs, InputPort),
                outputs=bind_metadata(metadata, "outputs", descriptor.outputs, OutputPort),
            )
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

    @property
    def capabilities(self) -> Capabilities:
        """Apply the model's timestep restriction without changing a shared backend."""
        declared = self.backend.capabilities
        if not isinstance(declared, Capabilities):
            raise TypeError("ExternalBackend.capabilities must be a Capabilities instance")
        if self.fixed_dt is not None and declared.variable_dt:
            return replace(declared, variable_dt=False)
        return declared

    def validate(self):
        for ports in (self.descriptor.inputs, self.descriptor.outputs):
            for key, port in ports.items():
                if port.unit is None:
                    raise ValueError(
                        f"{self.descriptor.type_id}.{key}: cannot infer unit for {port.variable!r}. "
                        "Specify unit explicitly, e.g. unit='1' for a dimensionless signal"
                    )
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
            if port.source == "motion" and port.at in (None, 1.0):
                motion = position if port.signal is Signal.POSITION else velocity
                axis = descriptor.axis(name)
                value = motion if axis is None else motion[axis]
            else:
                if name not in values:
                    raise ValueError(f"{descriptor.type_id}: missing {port.source} input {name}")
                value = values[name]
            pack_input(inputs, port, value, descriptor.factor(port, name))
        result = self.backend.evaluate(MappingProxyType(inputs), memory, dt)
        if not isinstance(result, ExternalResult) or not isinstance(result.outputs, Mapping):
            raise TypeError("external adapter must return ExternalResult with named outputs")
        efforts = {}
        telemetry = []
        for name, port in descriptor.outputs.items():
            value = read_output(
                result.outputs, port, descriptor.factor(port, name), descriptor.type_id
            )
            if port.signal is Signal.EFFORT:
                efforts[descriptor.axis(name)] = value
                if descriptor.mechanical_ports is not None:
                    continue
            if name != "effort":
                telemetry.append((name, value))
        effort = efforts[None] if descriptor.mechanical_ports is None else efforts
        return ActuatorOutput(effort, result.memory, tuple(telemetry))
