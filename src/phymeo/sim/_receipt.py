"""Owned evidence of a step; stamps describe provenance, not permission to advance."""

from copy import deepcopy
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from numbers import Integral, Real

__all__ = ["CommitStamp", "StepReceipt", "StepStatus", "WorldProgress", "WorldStatus"]


def _nonnegative_integer(value, name):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, not bool")
    return int(value)


class WorldStatus(StrEnum):
    FULL_FRAME = "FULL_FRAME"
    REJECTED = "REJECTED"
    NOT_ATTEMPTED = "NOT_ATTEMPTED"
    PARTIAL_SUBSTEP = "PARTIAL_SUBSTEP"
    UNKNOWN = "UNKNOWN"


class StepStatus(StrEnum):
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    PARTIAL = "PARTIAL"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class CommitStamp:
    runtime_id: str
    world_key: int
    generation: int
    epoch: int
    tick: int

    def __post_init__(self):
        if (
            not isinstance(self.runtime_id, str)
            or not self.runtime_id
            or self.runtime_id != self.runtime_id.strip()
        ):
            raise ValueError("runtime_id must be a nonempty unpadded string")
        if (type(self.world_key) is int and type(self.generation) is int
                and type(self.epoch) is int and type(self.tick) is int
                and min(self.world_key, self.generation, self.epoch, self.tick) >= 0):
            return
        for name in ("world_key", "generation", "epoch", "tick"):
            object.__setattr__(self, name, _nonnegative_integer(getattr(self, name), name))


@dataclass(frozen=True, slots=True)
class WorldProgress:
    """Progress within one attempted frame, retaining its last confirmed whole frame.

    ``completed_substeps`` can retain a known prefix after UNKNOWN, but that prefix
    does not establish the total advancement. An unavailable count stays None.
    ``reset_required`` records the adapter's recovery requirement; UNKNOWN always
    prohibits another step even if a different recovery mechanism is available.
    """

    stamp: CommitStamp
    start_tick: int
    completed_substeps: int | None
    status: WorldStatus
    advanced_dt: float | None
    reset_required: bool = False

    def __post_init__(self):
        if not isinstance(self.stamp, CommitStamp):
            raise TypeError("stamp must be a CommitStamp")
        if not isinstance(self.status, WorldStatus):
            raise TypeError("status must be a WorldStatus")
        if not isinstance(self.reset_required, bool):
            raise TypeError("reset_required must be bool")
        object.__setattr__(self, "start_tick", _nonnegative_integer(self.start_tick, "start_tick"))
        if self.completed_substeps is not None:
            object.__setattr__(
                self,
                "completed_substeps",
                _nonnegative_integer(self.completed_substeps, "completed_substeps"),
            )
        if self.advanced_dt is not None:
            if isinstance(self.advanced_dt, bool) or not isinstance(self.advanced_dt, Real):
                raise ValueError("advanced_dt must be finite nonnegative seconds or None")
            dt = float(self.advanced_dt)
            if not isfinite(dt) or dt < 0:
                raise ValueError("advanced_dt must be finite nonnegative seconds or None")
            object.__setattr__(self, "advanced_dt", dt)

        expected_tick = self.start_tick + (self.status is WorldStatus.FULL_FRAME)
        if self.end_tick != expected_tick:
            raise ValueError("only FULL_FRAME advances the last committed tick, by exactly one")
        if self.status is WorldStatus.UNKNOWN:
            if self.advanced_dt is not None:
                raise ValueError("UNKNOWN advancement must be None, never an assumed duration")
        elif self.status in (WorldStatus.REJECTED, WorldStatus.NOT_ATTEMPTED):
            if self.advanced_dt != 0 or self.completed_substeps != 0:
                raise ValueError("REJECTED and NOT_ATTEMPTED require zero advancement and substeps")
        else:
            if self.advanced_dt is None or self.advanced_dt <= 0:
                raise ValueError("FULL_FRAME and PARTIAL_SUBSTEP require positive advancement")
            if self.completed_substeps == 0 or (
                self.status is WorldStatus.PARTIAL_SUBSTEP and self.completed_substeps is None
            ):
                raise ValueError("completed substeps must be positive when progress is reported")

    @property
    def last_committed_stamp(self) -> CommitStamp:
        return self.stamp

    @property
    def end_tick(self) -> int:
        return self.stamp.tick

    @property
    def world_key(self) -> int:
        return self.stamp.world_key


@dataclass(frozen=True, slots=True)
class _MeshEvidence:
    details: dict
    contacts: tuple


class _ReceiptStorage:
    # Keep the public dataclass fields and serialization format unchanged.
    __slots__ = ("_full_frame",)


@dataclass(frozen=True, slots=True, init=False)
class StepReceipt(_ReceiptStorage):
    """A fixed selection of worlds with independently owned diagnostic evidence."""

    progress: tuple[WorldProgress, ...]
    reason: str | None
    _diagnostics: object = field(repr=False, compare=False)

    @classmethod
    def _from_published_frame(cls, stamps, dt):
        """A verified complete frame already owns its ordered, unique world stamps."""
        receipt = object.__new__(cls)
        object.__setattr__(receipt, "_full_frame", (stamps, dt))
        object.__setattr__(receipt, "reason", None)
        object.__setattr__(receipt, "_diagnostics", None)
        return receipt

    def __getattr__(self, name):
        if name != "progress":
            raise AttributeError(name)
        stamps, dt = self._full_frame
        rows = tuple(WorldProgress(s, s.tick - 1, None, WorldStatus.FULL_FRAME, dt)
                     for s in stamps)
        object.__setattr__(self, "progress", rows)
        return rows

    def __init__(
        self,
        progress: tuple[WorldProgress, ...],
        reason: str | None = None,
        diagnostics: object = None,
    ):
        owned_progress = tuple(progress)
        if not owned_progress:
            raise ValueError("a receipt requires at least one selected world")
        if any(not isinstance(item, WorldProgress) for item in owned_progress):
            raise TypeError("progress entries must be WorldProgress")
        worlds = tuple(item.world_key for item in owned_progress)
        if len(set(worlds)) != len(worlds):
            raise ValueError("a receipt cannot contain a world more than once")
        if len({item.stamp.runtime_id for item in owned_progress}) != 1:
            raise ValueError("a receipt cannot mix Solver runtime identities")
        if reason is not None and not isinstance(reason, str):
            raise TypeError("reason must be a string or None")
        object.__setattr__(self, "progress", owned_progress)
        object.__setattr__(self, "reason", reason)
        object.__setattr__(self, "_diagnostics", deepcopy(diagnostics))

    @classmethod
    def _from_mesh_step(cls, progress, reason, details, contacts):
        # Only the solver produces these frozen MeshContact values with
        # scalar and tuple fields. Arbitrary public diagnostics still copy.
        receipt = cls(progress, reason, details)
        object.__setattr__(receipt, "_diagnostics", _MeshEvidence(receipt._diagnostics, contacts))
        return receipt

    @property
    def diagnostics(self) -> object:
        """Return a caller-owned copy, including raw failure and contact evidence."""
        evidence = self._diagnostics
        if isinstance(evidence, _MeshEvidence):
            return {**deepcopy(evidence.details), "mesh_contacts": evidence.contacts}
        return deepcopy(evidence)

    @property
    def worlds(self) -> tuple[int, ...]:
        return tuple(item.world_key for item in self.progress)

    @property
    def status(self) -> StepStatus:
        if getattr(self, "_full_frame", None) is not None:
            return StepStatus.ACCEPTED
        if not self.acceptance_known:
            return StepStatus.UNKNOWN
        if all(self.accepted):
            return StepStatus.ACCEPTED
        if any(
            item.status in (WorldStatus.FULL_FRAME, WorldStatus.PARTIAL_SUBSTEP)
            for item in self.progress
        ):
            return StepStatus.PARTIAL
        return StepStatus.REJECTED

    @property
    def acceptance_known(self) -> bool:
        if getattr(self, "_full_frame", None) is not None:
            return True
        return all(item.status is not WorldStatus.UNKNOWN for item in self.progress)

    @property
    def accepted(self) -> tuple[bool, ...]:
        full = getattr(self, "_full_frame", None)
        if full is not None:
            return (True,) * len(full[0])
        return tuple(item.status is WorldStatus.FULL_FRAME for item in self.progress)

    @property
    def epoch(self) -> tuple[int, ...]:
        return tuple(item.stamp.epoch for item in self.progress)

    @property
    def advanced_dt(self) -> tuple[float | None, ...]:
        return tuple(item.advanced_dt for item in self.progress)

    @property
    def reset_required(self) -> tuple[bool, ...]:
        return tuple(item.reset_required for item in self.progress)
