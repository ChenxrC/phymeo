"""Explicit body-pair laws for the existing common HOST robot/rigid transaction."""

from dataclasses import dataclass, field

from ..builders._robot_asset import RobotAsset
from ..builders._urdf_frames import FoldedURDFAsset
from ..constraints.robot_contact import RobotContactMaterial
from ._model import AssetHandle
from ._rigid import RigidBody


@dataclass(frozen=True, slots=True)
class CoupledPair:
    first: AssetHandle
    second: AssetHandle
    material: RobotContactMaterial | None = field(default=None, kw_only=True)
    excluded: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if any(type(v) is not AssetHandle for v in (self.first, self.second)):
            raise TypeError("coupled pair endpoints require AssetHandle")
        if type(self.excluded) is not bool:
            raise TypeError("excluded requires bool")
        if self.excluded:
            if self.material is not None:
                raise ValueError("an excluded coupled pair must have material=None")
        elif type(self.material) is not RobotContactMaterial:
            raise TypeError("active coupled pairs require explicit RobotContactMaterial")


def validate_coupled_pairs(instances, pairs):
    rows = {row.handle: row for row in instances}
    result, seen = [], set()
    for pair in tuple(pairs):
        if type(pair) is not CoupledPair:
            raise TypeError("coupled_pairs requires CoupledPair")
        if pair.first not in rows or pair.second not in rows:
            raise ValueError("coupled pair requires registered handles in this model")
        if pair.first is pair.second or pair.first.world != pair.second.world:
            raise ValueError("coupled pair requires distinct instances of one world")
        if any(type(rows[h].record.asset) not in (RobotAsset, FoldedURDFAsset, RigidBody)
               for h in (pair.first, pair.second)):
            raise ValueError("coupled RR pair does not support this source/domain family")
        key = frozenset((pair.first, pair.second))
        if key in seen:
            raise ValueError("duplicate coupled pair, including reversed order")
        seen.add(key)
        result.append(pair)
    return tuple(result)


def coupled_pair_identity(pairs):
    return tuple(((p.first.world, p.first.index), (p.second.world, p.second.index),
                  p.excluded, p.material) for p in pairs)
