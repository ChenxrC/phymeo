"""Named control laws implemented by a replayable external backend."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ...core.capabilities import Capabilities
from ..backends.external import ExternalBackend, ExternalResult
from ..command import CommandOutput, PortCommand
from ..models.descriptor import (
    InputPort,
    OutputPort,
    PortMapping,
    RotationalPort,
    TranslationalPort,
    _normalize,
    bind_metadata,
    check_variables,
    identifier,
    pack_input,
    port_units,
    read_output,
)
from .base import Controller, controller_period


def _coordinate(port, key=None):
    unit = getattr(port, "unit", None)
    return (
        TranslationalPort()
        if unit in ("m", "mm", "m/s", "mm/s", "N") or (unit is None and key == "force")
        else RotationalPort()
    )


def _factor(port):
    units = port_units(port, _coordinate(port))
    return port.sign * (units[port.unit] if units else 1.0)


@dataclass(frozen=True, slots=True, kw_only=True)
class ExternalController(Controller):
    """A sampled controller. The backend sees scalar file variables in file units.

    The returned outputs are effective at the sampling instant. The next state
    is kept by the actuator, never in this reusable configuration.
    """

    backend: ExternalBackend
    inputs: Mapping[str, InputPort]
    outputs: Mapping[str, OutputPort]
    timestep: float | None = None
    output_type = PortCommand

    def __post_init__(self):
        if not isinstance(self.backend, ExternalBackend):
            raise TypeError("controller backend requires an ExternalBackend")
        object.__setattr__(self, "timestep", controller_period(self.timestep))
        metadata = self.backend.port_metadata()
        for attr, cls in (("inputs", InputPort), ("outputs", OutputPort)):
            ports = bind_metadata(metadata, attr, getattr(self, attr), cls)
            if not isinstance(ports, Mapping) or (not ports and attr == "outputs"):
                raise ValueError(f"invalid controller {attr}")
            entries = []
            for name, port in ports.items():
                identifier(name, "controller port name")
                key = name.rsplit(".", 1)[-1]
                normalized = _normalize(
                    name, port, cls, _coordinate(port, key), key=key, controller=True
                )
                entries.append((name, normalized))
            frozen = PortMapping(tuple(sorted(entries)))
            check_variables(frozen, attr)
            object.__setattr__(self, attr, frozen)

    @property
    def capabilities(self) -> Capabilities:
        return self.backend.capabilities

    def initial_memory(self):
        return self.backend.initial_memory()

    def initial_command(self, position, velocity):
        return PortCommand(
            tuple(
                (name, port.default)
                for name, port in self.inputs.items()
                if port.source in (None, "command")
            )
        )

    def compute(self, command, position, velocity, memory, dt):
        """Evaluate one sample with already resolved inputs in SI."""
        inputs = {}
        for name, value in command.entries:
            port = self.inputs[name]
            pack_input(inputs, port, value, _factor(port))
        result = self.backend.evaluate(MappingProxyType(inputs), memory, dt)
        if not isinstance(result, ExternalResult) or not isinstance(result.outputs, Mapping):
            raise TypeError("controller backend must return ExternalResult with named outputs")
        outputs = PortCommand(
            tuple(
                (name, read_output(result.outputs, port, _factor(port), "controller"))
                for name, port in self.outputs.items()
            )
        )
        return CommandOutput(outputs, result.memory)
