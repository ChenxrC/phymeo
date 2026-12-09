"""Instance-qualified rigid pair declarations and immutable external-query packets."""

from dataclasses import dataclass, field, replace

from ._model import SourceHandle
from ._rigid import ContactMaterial, RigidBody


class ContactCapacityError(ValueError):
    def __init__(self, required):
        super().__init__(f"contact capacity exceeded: {required} required")
        self.required = required


@dataclass(frozen=True, slots=True)
class RigidPair:
    first: SourceHandle
    second: SourceHandle
    mode: str = field(default="internal", kw_only=True)
    excluded: bool = field(default=False, kw_only=True)
    material: ContactMaterial | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if any(type(s) is not SourceHandle for s in (self.first, self.second)):
            raise TypeError("pair endpoints require SourceHandle")
        if self.mode not in ("none", "internal", "external"):
            raise ValueError("pair mode must be none, internal or external")
        if type(self.excluded) is not bool:
            raise TypeError("excluded requires bool")
        if self.material is not None and type(self.material) is not ContactMaterial:
            raise TypeError("pair material requires ContactMaterial")


def resolve_rigid_source(instances, source):
    rows = {r.handle: r for r in instances}
    if source.asset not in rows or source.kind != "collider":
        raise ValueError("pair requires a registered collider source in this model")
    row = rows[source.asset]
    if type(row.record.asset) is not RigidBody:
        raise ValueError("E_RIGID_PAIR: articulated/rigid mixed response is not supported")
    shapes = tuple(s for s in row.record.asset.shapes if s.collision)
    if not 0 <= source.local_index < len(shapes) or shapes[source.local_index].name != source.source_name:
        raise ValueError("pair source name/index does not match the registered collider")
    return row, shapes[source.local_index]


def validate_rigid_pairs(instances, pairs):
    """Return a frozen pair list; no unregistered handle, implicit mixing or duplicate pair."""
    instances, pairs = tuple(instances), tuple(pairs)
    seen, result = set(), []
    for pair in pairs:
        if type(pair) is not RigidPair:
            raise TypeError("rigid_pairs requires RigidPair values")
        a, sa = resolve_rigid_source(instances, pair.first)
        b, sb = resolve_rigid_source(instances, pair.second)
        if a.handle.world != b.handle.world or a.handle is b.handle:
            raise ValueError("rigid pair requires two distinct instances in the same world")
        key = frozenset((pair.first, pair.second))
        if key in seen:
            raise ValueError("duplicate rigid pair, including reversed order")
        seen.add(key)
        material = pair.material
        if material is None:
            if sa.material != sb.material:
                raise ValueError("different shape materials require an explicit pair material")
            material = sa.material
        result.append(replace(pair, material=material))
    return tuple(result)


def rigid_solver_pairs(model):
    """Bind automatically supplied floor contacts for the rigid solver's supported domain."""
    pairs = list(model.rigid_pairs)
    registered = {frozenset((p.first, p.second)) for p in pairs}
    for ground in model.terrain_colliders:
        options = model.instance(ground.asset).record.options
        inherit_material = options.get("default_ground") and options.get("profile_material")
        for row in model.instances:
            body = row.record.asset
            if row.handle.world != ground.asset.world or body.fixed:
                continue
            for shape in body.shapes:
                if not shape.collision:
                    continue
                moving = model.lookup(row.handle, "collider", shape.name)
                if frozenset((moving, ground)) not in registered:
                    material = shape.material if inherit_material else None
                    pairs.append(RigidPair(moving, ground, material=material))
    return validate_rigid_pairs(model.instances, pairs)


def rigid_pair_identity(pairs):
    """Plain content for Model fingerprints; builder authority is validated separately."""
    def endpoint(source):
        return source.asset.world, source.asset.index, source.kind, source.source_name, source.local_index
    return tuple((endpoint(p.first), endpoint(p.second), p.mode, p.excluded, p.material) for p in pairs)


@dataclass(frozen=True, slots=True)
class RigidContact:
    pair_index: int
    gap_m: float
    normal: tuple
    point_world: tuple
    stabilized_com: tuple


@dataclass(frozen=True, slots=True)
class RigidContactPacket:
    """One complete external prediction query, issued by a particular live rigid owner.

    Not an arbitrary third-party contact format. Merely reconstructing its values
    does not acquire the issuer's authority to submit it, just as copying a State
    does not acquire advancement authority.
    """

    model_id: str
    runtime_id: str
    world_key: int
    generation: int
    epoch: int
    tick: int
    time_s: float
    dt: float
    input_sha256: str
    capacity: int
    contacts: tuple[RigidContact, ...]
