"""Held external inputs and typed signals exchanged inside an actuator."""

from dataclasses import dataclass, fields, replace

from ..core.validation import finite_real
from .signals import Signal
from .state import Memory, checked_memory, signal_value


@dataclass(frozen=True, slots=True)
class ActuatorCommand:
    """Subclass with named scalar signals. Commands are held between updates."""

    def __post_init__(self):
        for field in fields(self):
            value = finite_real(getattr(self, field.name), field.name)
            object.__setattr__(self, field.name, value)

    def updated(self, **inputs):
        unknown = inputs.keys() - {f.name for f in fields(self)}
        if unknown:
            raise ValueError(f"unsupported actuator inputs {sorted(unknown)}")
        return replace(self, **inputs)


@dataclass(frozen=True, slots=True)
class DutyCommand(ActuatorCommand):
    """Signed PWM duty. The motor stage bounds the input to [-1, 1]."""

    duty: float = 0.0


@dataclass(frozen=True, slots=True)
class EffortCommand(ActuatorCommand):
    effort: float = 0.0


@dataclass(frozen=True, slots=True)
class PDCommand(ActuatorCommand):
    q: float
    qd: float = 0.0
    feedforward: float = 0.0


@dataclass(frozen=True, slots=True)
class CommandOutput:
    """Candidate signal and private memory from a controller or supply."""

    command: ActuatorCommand
    memory: Memory = ()

    def __post_init__(self):
        if not isinstance(self.command, ActuatorCommand):
            raise TypeError("expected an ActuatorCommand signal")
        object.__setattr__(self, "memory", checked_memory(self.memory))


@dataclass(frozen=True, slots=True)
class PortCommand(ActuatorCommand):
    """Named scalar and fixed-width commands for user-declared input ports."""

    entries: tuple[tuple[str, float | tuple[float, ...]], ...]

    def __post_init__(self):
        entries = tuple((name, signal_value(value, name)) for name, value in self.entries)
        if len(dict(entries)) != len(entries):
            raise ValueError("duplicate command ports")
        object.__setattr__(self, "entries", entries)

    def updated(self, **inputs):
        unknown = inputs.keys() - dict(self.entries).keys()
        if unknown:
            raise ValueError(f"unsupported actuator inputs {sorted(unknown)}")
        entries = []
        for name, default in self.entries:
            value = inputs.get(name, default)
            if isinstance(default, tuple):
                if (
                    isinstance(value, (str, bytes, dict))
                    or not hasattr(value, "__len__")
                    or len(value) != len(default)
                ):
                    raise ValueError(f"{name} requires {len(default)} values")
                value = tuple(value)
            else:
                value = finite_real(value, name)
            entries.append((name, value))
        return PortCommand(tuple(entries))


def scalar_command(signal, value):
    if signal is Signal.DUTY:
        return DutyCommand(value)
    if signal is None or signal is Signal.EFFORT:
        return EffortCommand(value)
    return PortCommand(((signal.value, value),))
