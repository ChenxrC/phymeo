"""Portable numerical memory for replayable external engines."""

from dataclasses import dataclass, field

from ...core.validation import finite_real


@dataclass(frozen=True, slots=True)
class ReplayMemory:
    """Persistent input history for deterministic engines without native checkpoints.

    The fingerprint covers the model, the previous prefix, this input and its output.
    Predecessors are shared by copied frames. No native handle belongs to the frame.
    """

    fingerprint: bytes
    dt: float = 0.0
    inputs: tuple[float, ...] = field(default=(), repr=False, compare=False)
    previous: "ReplayMemory | None" = field(default=None, repr=False, compare=False)
    # Cache affinity only. Never store an engine, lock or device buffer in a frame.
    _trajectory: object | None = field(default=None, repr=False, compare=False)


Memory = tuple[float, ...] | ReplayMemory


def same_memory_layout(a, b):
    if isinstance(a, ReplayMemory) or isinstance(b, ReplayMemory):
        return isinstance(a, ReplayMemory) and isinstance(b, ReplayMemory)
    return len(a) == len(b)


def checked_memory(values):
    if isinstance(values, ReplayMemory):
        return values
    return tuple(finite_real(x, "component memory") for x in values)
