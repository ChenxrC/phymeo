"""Lossless scalar transmissions. One row maps joint motion and its transpose maps effort."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...sim._model import SourceHandle


@dataclass(frozen=True, slots=True)
class Transmission(ABC):
    """One mechanical port using scalar joint coordinates in declaration order."""

    joints: tuple["SourceHandle", ...]
    # Mechanisms with a change of physical domain declare both sides.
    joint_kind = None
    port_type = None

    def __post_init__(self):
        from ...sim._model import SourceHandle

        joints = tuple(self.joints)
        if any(type(j) is not SourceHandle or j.kind != "joint" for j in joints):
            raise TypeError("transmission requires joint source handles")
        if len(set(joints)) != len(joints):
            raise ValueError("duplicate transmission joint")
        if len({j.world_key for j in joints}) > 1:
            raise ValueError("a transmission cannot cross worlds")
        object.__setattr__(self, "joints", joints)

    def bind(self, joint=None):
        """Resolve a reusable single-joint declaration or retain a pre-bound transmission."""
        if joint is None:
            if not self.joints:
                raise ValueError("unbound transmission requires a joint")
            return self
        if self.joints:
            raise ValueError("transmission already specifies its joints")
        return replace(self, joints=(joint,))

    @abstractmethod
    def position_jacobian(self, q: tuple[float, ...]) -> tuple[float, tuple[float, ...]]:
        """Return x(q) and dx/dq. The system uses the same row for speed and effort."""
