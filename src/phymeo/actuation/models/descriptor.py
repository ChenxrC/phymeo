"""Immutable single-axis contracts. Values inside PhyMeo use SI units."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import pi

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
class InputPort:
    """Bind a semantic input to an external variable. Defaults are in SI."""

    variable: str
    unit: str | None = None
    source: str | None = None
    signal: Signal | None = None
    default: float = 0.0
    sign: int = 1


@dataclass(frozen=True, slots=True)
class OutputPort:
    """Bind model effort or a measured scalar to an external variable."""

    variable: str
    unit: str | None = None
    signal: Signal | None = None
    sign: int = 1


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
    "terminal_voltage": Signal.VOLTAGE,
    "requested_duty": Signal.DUTY,
}


def _units(signal, mechanical):
    axes = _ROTATION if isinstance(mechanical, RotationalPort) else _TRANSLATION
    return axes.get(signal, _UNITS.get(signal))


def _normalize(name, port, cls, mechanical):
    identifier(name, "port name")
    if isinstance(port, Signal):
        port = cls(name, signal=port)
    if not isinstance(port, cls):
        raise TypeError(f"{name} requires {cls.__name__} or Signal")
    identifier(port.variable, f"{name} variable")
    inferred = _SIGNALS.get(name)
    signal = Signal(port.signal) if port.signal is not None else inferred or Signal.CUSTOM
    if inferred and signal != inferred:
        raise ValueError(f"{name} expects {inferred.value}, received {signal.value}")
    if name == "torque" and isinstance(mechanical, TranslationalPort):
        raise ValueError("torque requires a rotational port")
    if name == "force" and isinstance(mechanical, RotationalPort):
        raise ValueError("force requires a translational port")
    if type(port.sign) is not int or port.sign not in (-1, 1):
        raise ValueError(f"{name} sign must be +1 or -1")
    if cls is InputPort:
        if port.source is None:
            source = "motion" if name in ("position", "velocity") else "command"
            port = replace(port, source=source)
        if port.source not in ("command", "motion"):
            raise ValueError(f"{name} source must be command or motion")
        if port.source == "motion" and signal not in (Signal.POSITION, Signal.VELOCITY):
            raise ValueError(f"{name} is not a mechanical motion signal")
        port = replace(port, default=finite_real(port.default, name))
    units = _units(signal, mechanical)
    if units is None:
        identifier(port.unit, f"{name} custom unit")
        unit = port.unit
    else:
        unit = next(iter(units)) if port.unit is None else port.unit
        if unit not in units:
            raise ValueError(f"{name} expects {tuple(units)}, received {unit!r}")
    return replace(port, unit=unit, signal=signal)


@dataclass(frozen=True, slots=True)
class PortMapping(Mapping):
    """Stable, immutable mapping of public names to scalar bindings."""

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
    type_id: str
    mechanical_port: MechanicalPort
    inputs: Mapping
    outputs: Mapping
    version: str = "1"

    def __post_init__(self):
        identifier(self.type_id, "type_id")
        identifier(self.version, "version")
        if not isinstance(self.mechanical_port, (RotationalPort, TranslationalPort)):
            raise TypeError("expected RotationalPort or TranslationalPort")
        for attr, cls in (("inputs", InputPort), ("outputs", OutputPort)):
            spec = getattr(self, attr)
            if not isinstance(spec, Mapping):
                raise TypeError(f"{attr} must be a mapping")
            pairs = tuple(
                sorted(
                    (name, _normalize(name, port, cls, self.mechanical_port))
                    for name, port in spec.items()
                )
            )
            if len({p.variable for _, p in pairs}) != len(pairs):
                raise ValueError(f"duplicate external variable in {attr}")
            object.__setattr__(self, attr, PortMapping(pairs))
        if sum(p.signal is Signal.EFFORT for p in self.outputs.values()) != 1:
            raise ValueError("exactly one mechanical effort output is required")

    @property
    def commands(self):
        return tuple((k, v) for k, v in self.inputs.items() if v.source == "command")

    @property
    def input_signal(self):
        ports = self.commands
        return ports[0][1].signal if len(ports) == 1 else None

    def factor(self, port):
        units = _units(port.signal, self.mechanical_port)
        return port.sign * (units[port.unit] if units else 1.0)
