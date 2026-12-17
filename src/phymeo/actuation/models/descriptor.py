"""Immutable contracts for scalar and named mechanical ports. Values inside PhyMeo use SI units."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import pi

from ...backends.external._metadata import VariableTable, canonical_unit, variables
from ...core.validation import finite_real
from ..signals import Signal


def identifier(value, label):
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ValueError(f"{label} requires a nonempty, unpadded name")
    return value


@dataclass(frozen=True, slots=True)
class MechanicalPort:
    boundary: str = "shaft"

    def __post_init__(self):
        identifier(self.boundary, "mechanical boundary")


@dataclass(frozen=True, slots=True)
class RotationalPort(MechanicalPort):
    """Input angle and angular rate, output torque about the positive axis."""


@dataclass(frozen=True, slots=True)
class TranslationalPort(MechanicalPort):
    """Input displacement and speed, output force along the positive axis."""

    boundary: str = "rod"


@dataclass(frozen=True, slots=True)
class _Port:
    variable: str
    unit: str | None = None
    # Keep defaults distinguishable from user declarations when binding a reusable descriptor.
    _implicit: tuple[str, ...] = field(init=False, default=(), repr=False, compare=False)
    _names: tuple[str, ...] = field(init=False, default=(), repr=False)

    @property
    def variable_names(self):
        """Exact file names, defaulting to one-based Modelica subscripts for vectors."""
        if self._names:
            return self._names
        if not self.shape:
            return (self.variable,)
        return tuple(f"{self.variable}[{i}]" for i in range(1, self.shape[0] + 1))


@dataclass(frozen=True, slots=True)
class InputPort(_Port):
    """File unit and shape are optional. Defaults are SI. Motion at= is a step fraction."""

    source: str | None = None
    signal: Signal | None = None
    default: float | tuple[float, ...] = 0.0
    sign: int = 1
    shape: tuple[int, ...] | None = None
    at: float | None = None


@dataclass(frozen=True, slots=True)
class OutputPort(_Port):
    """Bind an external output. Omit shape for inference or use () to require a scalar."""

    signal: Signal | None = None
    sign: int = 1
    shape: tuple[int, ...] | None = None


def pack_input(inputs, port, value, factor):
    if port.shape:
        if (
            isinstance(value, (str, bytes))
            or not hasattr(value, "__len__")
            or len(value) != port.shape[0]
        ):
            raise ValueError(f"{port.variable} requires {port.shape[0]} values")
        values = value
    else:
        values = (value,)
    for variable, x in zip(variables(port), values, strict=True):
        inputs[variable] = finite_real(finite_real(x, variable) / factor, variable)


def read_output(outputs, port, factor, label):
    values = []
    for variable in variables(port):
        if variable not in outputs:
            raise ValueError(f"{label} missing output {variable!r}")
        values.append(finite_real(finite_real(outputs[variable], variable) * factor, variable))
    return tuple(values) if port.shape else values[0]


def check_variables(ports, direction):
    names = [variable for port in ports.values() for variable in variables(port)]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate external variable in {direction}")


def _validate_declaration(name, port):
    identifier(port.variable, f"{name} variable")
    if port.unit is not None:
        identifier(port.unit, f"{name} unit")
    shape = port.shape
    if shape is not None and (
        not isinstance(shape, tuple)
        or (shape and (len(shape) != 1 or type(shape[0]) is not int or shape[0] < 1))
    ):
        raise ValueError(f"{name} shape must be () or (positive_integer,)")


def bind_metadata(metadata, attr, ports, cls):
    """Resolve file names before physical validation. Keep the public signal keys unchanged."""
    if metadata is None:
        return ports
    if not isinstance(metadata, Mapping):
        raise TypeError("port_metadata must return an inputs/outputs mapping or None")
    if attr not in metadata or not isinstance(ports, Mapping):
        return ports
    table = VariableTable(metadata[attr], attr)
    resolved = {}
    for key, port in ports.items():
        if isinstance(port, Signal):
            port = cls(key, signal=port)
        if not isinstance(port, cls):
            raise TypeError(f"{key} requires {cls.__name__} or Signal")
        _validate_declaration(key, port)
        unit = None if "unit" in port._implicit else port.unit
        shape = None if "shape" in port._implicit else port.shape
        unit, shape, names = table.resolve(port.variable, unit, shape)
        bound = replace(port, unit=unit, shape=shape)
        if variables(bound) != names:
            object.__setattr__(bound, "_names", names)
        resolved[key] = bound
    return resolved


# Factor from the declared unit to the canonical SI quantity.
_UNITS = {
    Signal.DUTY: {"1": 1.0},
    Signal.VOLTAGE: {"V": 1.0, "mV": 0.001},
    Signal.CURRENT: {"A": 1.0, "mA": 0.001},
    Signal.PRESSURE: {"Pa": 1.0, "bar": 1e5, "MPa": 1e6},
    Signal.FLOW_RATE: {"m^3/s": 1.0, "L/min": 1.0 / 60000},
    Signal.VALVE_OPENING: {"1": 1.0},
    Signal.TEMPERATURE: {"K": 1.0},
}
_ROTATION = {
    Signal.POSITION: {"rad": 1.0, "deg": pi / 180},
    Signal.VELOCITY: {"rad/s": 1.0, "rpm": pi / 30, "deg/s": pi / 180},
    Signal.EFFORT: {"N*m": 1.0, "N·m": 1.0},
}
_TRANSLATION = {
    Signal.POSITION: {"m": 1.0, "mm": 0.001},
    Signal.VELOCITY: {"m/s": 1.0, "mm/s": 0.001},
    Signal.EFFORT: {"N": 1.0},
}
_SIGNALS = {
    **{s.value: s for s in Signal},
    "torque": Signal.EFFORT,
    "force": Signal.EFFORT,
    "target_position": Signal.POSITION,
    "target_velocity": Signal.VELOCITY,
    "motor_current": Signal.CURRENT,
    "supply_current": Signal.CURRENT,
    "supply_voltage": Signal.VOLTAGE,
    "bus_voltage": Signal.VOLTAGE,
    "terminal_voltage": Signal.VOLTAGE,
    "requested_duty": Signal.DUTY,
}


def _units(signal, mechanical):
    axes = _ROTATION if isinstance(mechanical, RotationalPort) else _TRANSLATION
    return axes.get(signal, _UNITS.get(signal))


def port_units(port, mechanical):
    """Use known conversions for measured quantities even with a custom public name."""
    if port.signal is Signal.CUSTOM:
        return _CUSTOM_UNITS.get(port.unit)
    return _units(port.signal, mechanical)


_CUSTOM_UNITS = {
    name: group
    for group in (*_ROTATION.values(), *_TRANSLATION.values(), *_UNITS.values())
    for name in group
}


def _default_custom_unit(name, port, mechanical):
    source = getattr(port, "source", None)
    if source == "time":
        return "s"
    key = source.rsplit(".", 1)[-1] if source and source.startswith("sensor.") else name
    if key == "angle" or key.endswith("_angle"):
        return "rad"
    if key in ("angular_speed", "angular_velocity"):
        return "rad/s"
    if key == "angular_acceleration":
        return "rad/s^2"
    if mechanical is not None and source and source.startswith("sensor."):
        if key == "speed" or key.endswith("_speed"):
            return "rad/s" if isinstance(mechanical, RotationalPort) else "m/s"
        if key == "acceleration" or key.endswith("_acceleration"):
            return "rad/s^2" if isinstance(mechanical, RotationalPort) else "m/s^2"
    return None


def _normalize(name, port, cls, mechanical, *, key=None, controller=False):
    key = name if key is None else key
    identifier(name, "port name")
    if isinstance(port, Signal):
        port = cls(name, signal=port)
    if not isinstance(port, cls):
        raise TypeError(f"{name} requires {cls.__name__} or Signal")
    _validate_declaration(name, port)
    names = port._names
    implicit = set(port._implicit)
    if port.unit is None:
        implicit.add("unit")
    if port.shape is None:
        default = getattr(port, "default", None)
        if isinstance(default, (list, tuple)):
            if not default:
                raise ValueError(f"{name} cannot infer shape from an empty default")
            port = replace(port, shape=(len(default),))
        else:
            implicit.add("shape")
            port = replace(port, shape=())
    inferred = _SIGNALS.get(key)
    if inferred is None and cls is InputPort and isinstance(port.source, str):
        if port.source.startswith("motion.") or (
            port.signal is None and port.source.startswith(("controller.", "model."))
        ):
            inferred = _SIGNALS.get(port.source.rsplit(".", 1)[-1])
    signal = Signal(port.signal) if port.signal is not None else inferred or Signal.CUSTOM
    if inferred and signal != inferred:
        raise ValueError(f"{name} expects {inferred.value}, received {signal.value}")
    if mechanical is None and signal in _ROTATION:
        raise ValueError(f"{name} requires a named mechanical port, e.g. shaft.{key}")
    if key == "torque" and isinstance(mechanical, TranslationalPort):
        raise ValueError("torque requires a rotational port")
    if key == "force" and isinstance(mechanical, RotationalPort):
        raise ValueError("force requires a translational port")
    if type(port.sign) is not int or port.sign not in (-1, 1):
        raise ValueError(f"{name} sign must be +1 or -1")
    if cls is InputPort:
        source = port.source
        if source is None and key in ("position", "velocity"):
            source = "motion"
        if source is not None:
            identifier(source, f"{name} source")
            role, _, field = source.partition(".")
            if role == "motion":
                if signal not in (Signal.POSITION, Signal.VELOCITY) or port.shape:
                    raise ValueError(f"{name} is not a mechanical motion signal")
                if field and field.rsplit(".", 1)[-1] != signal.value:
                    raise ValueError(f"{name} does not match {source}")
                if not controller and field:
                    if field not in (signal.value, name):
                        raise ValueError(f"{name} does not match {source}")
                    source = "motion"
            elif source == "time":
                if port.shape or port.unit not in (None, "s") or signal is not Signal.CUSTOM:
                    raise ValueError(f"{name} requires a scalar clock in seconds")
            elif source != "command" and not (
                field and role in (("model", "sensor") if controller else ("controller", "sensor"))
            ):
                raise ValueError(f"invalid source for {name}: {source}")
        if port.at is not None:
            at = finite_real(port.at, f"{name} at")
            if controller or source != "motion" or not 0 <= at <= 1:
                raise ValueError(f"{name}: at requires model motion and a fraction in [0, 1]")
            port = replace(port, at=at)
        default = port.default
        if port.shape:
            if not isinstance(default, (tuple, list)):
                default = (default,) * port.shape[0]
            if len(default) != port.shape[0]:
                raise ValueError(f"{name} default has the wrong shape")
            default = tuple(finite_real(x, name) for x in default)
        else:
            default = finite_real(default, name)
        port = replace(port, source=source, default=default)
    elif not controller and signal is Signal.EFFORT and port.shape:
        raise ValueError(f"{name} requires one scalar effort per mechanical port")
    units = _units(signal, mechanical)
    if units is None:
        unit = port.unit if port.unit is not None else _default_custom_unit(key, port, mechanical)
        if unit is None and controller:
            unit = "1"
        if unit is not None:
            identifier(unit, f"{name} custom unit")
    else:
        unit = next(iter(units)) if port.unit is None else port.unit
        if unit not in units:
            unit = canonical_unit(unit)
        if unit not in units:
            raise ValueError(
                f"{name} expects {tuple(units)}, received {unit!r}. Check unit= for {port.variable}"
            )
    normalized = replace(port, unit=unit, signal=signal)
    object.__setattr__(normalized, "_names", names)
    object.__setattr__(normalized, "_implicit", tuple(sorted(implicit)))
    return normalized


@dataclass(frozen=True, slots=True)
class PortMapping(Mapping):
    """Stable, immutable mapping for port definitions, bindings or state samples."""

    bindings: tuple

    def __getitem__(self, key):
        for name, port in self.bindings:
            if name == key:
                return port
        raise KeyError(key)

    def __iter__(self):
        return (name for name, _ in self.bindings)

    def __len__(self):
        return len(self.bindings)


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelDescriptor:
    """Declare one scalar port or named axes with keys such as rod.position and rod.force."""

    type_id: str
    mechanical_port: MechanicalPort | None = None
    mechanical_ports: Mapping[str, MechanicalPort] | None = None
    inputs: Mapping
    outputs: Mapping
    version: str = "1"

    def __post_init__(self):
        identifier(self.type_id, "type_id")
        identifier(self.version, "version")
        if self.mechanical_ports is None:
            if not isinstance(self.mechanical_port, (RotationalPort, TranslationalPort)):
                raise TypeError("expected RotationalPort or TranslationalPort")
        else:
            if self.mechanical_port is not None:
                raise ValueError("use mechanical_port or mechanical_ports, not both")
            if not isinstance(self.mechanical_ports, Mapping) or not self.mechanical_ports:
                raise ValueError("mechanical_ports requires a nonempty mapping")
            for name, port in self.mechanical_ports.items():
                if "." in identifier(name, "mechanical port"):
                    raise ValueError("mechanical port names cannot contain dots")
                if not isinstance(port, (RotationalPort, TranslationalPort)):
                    raise TypeError(f"{name} requires RotationalPort or TranslationalPort")
            ports = PortMapping(tuple(sorted(self.mechanical_ports.items())))
            object.__setattr__(self, "mechanical_ports", ports)
        for attr, cls in (("inputs", InputPort), ("outputs", OutputPort)):
            spec = getattr(self, attr)
            if not isinstance(spec, Mapping):
                raise TypeError(f"{attr} must be a mapping")
            if attr == "outputs" and any(str(k).startswith("controller.") for k in spec):
                raise ValueError("controller. is reserved for controller outputs")
            pairs = tuple(sorted((name, self._binding(name, p, cls)) for name, p in spec.items()))
            mapping = PortMapping(pairs)
            check_variables(mapping, attr)
            object.__setattr__(self, attr, mapping)
        axes = (None,) if self.mechanical_ports is None else self.mechanical_ports
        efforts = [self.axis(name) for name, p in self.outputs.items() if p.signal is Signal.EFFORT]
        for axis in axes:
            if efforts.count(axis) != 1:
                label = "" if axis is None else f"{axis}: "
                raise ValueError(f"{label}exactly one mechanical effort output is required")

    def axis(self, name):
        """Only the public key is structured. External variable names are opaque."""
        if self.mechanical_ports is None or "." not in name:
            return None
        return name.split(".", 1)[0]

    def _binding(self, name, port, cls):
        identifier(name, "port name")
        axis = self.axis(name)
        if axis is None:
            mechanical = self.mechanical_port
            if (
                self.mechanical_ports
                and isinstance(port, InputPort)
                and isinstance(port.source, str)
                and port.source.startswith("sensor.")
                and name not in _SIGNALS
                and port.signal is None
            ):
                kinds = {type(p) for p in self.mechanical_ports.values()}
                if len(kinds) == 1:
                    mechanical = next(iter(self.mechanical_ports.values()))
            return _normalize(name, port, cls, mechanical)
        if axis not in self.mechanical_ports:
            raise ValueError(f"{name}: unknown mechanical port {axis!r}")
        key = identifier(name.split(".", 1)[1], "port signal")
        return _normalize(name, port, cls, self.mechanical_ports[axis], key=key)

    @property
    def commands(self):
        return tuple((k, v) for k, v in self.inputs.items() if v.source in (None, "command"))

    @property
    def sensor_inputs(self):
        return tuple(
            (name, p.source.removeprefix("sensor."), p)
            for name, p in self.inputs.items()
            if p.source and p.source.startswith("sensor.")
        )

    @property
    def input_signal(self):
        ports = [
            (k, p)
            for k, p in self.inputs.items()
            if p.source and p.source.startswith("controller.")
        ]
        if not ports:
            ports = [(k, p) for k, p in self.inputs.items() if p.source is None]
        if not ports:
            ports = self.commands
        return ports[0][1].signal if len(ports) == 1 else None

    def factor(self, port, name=None):
        axis = self.axis(name) if name is not None else None
        mechanical = self.mechanical_port if axis is None else self.mechanical_ports[axis]
        if mechanical is None and port.signal in _ROTATION:
            raise ValueError("a named mechanical binding requires its public key")
        units = port_units(port, mechanical)
        return port.sign * (units[port.unit] if units else 1.0)
