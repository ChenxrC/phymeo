"""SI rigid declarations; tensors are about COM in the authored body frame.

ShapeMass sums the explicitly selected solid components. It is additive, not a
Boolean union: overlapping mass solids count twice. Display copies must declare
mass=False; neither display nor collision registration creates another mass.
"""

from dataclasses import dataclass, field
from numbers import Real

import numpy as np

from ..core.scene import fingerprint
from ..dynamics.rotation import quaternion_matrix
from ._model import AssetRecord, _name, _orientation, _vector


def _scalar(value, name, *, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} requires a finite real scalar")
    result = float(value)
    if not np.isfinite(result) or (result <= 0 if positive else result < 0):
        raise ValueError(f"{name} requires a finite {'positive' if positive else 'nonnegative'} value")
    return result


def _tuple(value, size, label):
    return tuple(float(x) for x in _vector(value, size, label))


def _tensor(value):
    raw = np.asarray(value)
    if raw.shape != (3, 3) or raw.dtype.kind not in "iuf":
        raise ValueError("inertia_com requires a finite symmetric 3x3 tensor")
    tensor = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(tensor).all() or not np.array_equal(tensor, tensor.T):
        raise ValueError("inertia_com requires a finite symmetric 3x3 tensor")
    scale = np.max(np.abs(tensor))
    if scale == 0:
        raise ValueError("dynamic COM inertia must be positive definite")
    moments = np.linalg.eigvalsh(tensor / scale)
    if moments[0] <= 0 or 2 * moments[-1] > np.sum(moments) + 8 * np.finfo(float).eps:
        raise ValueError("COM inertia must be positive definite and satisfy triangle inequalities")
    return tuple(tuple(float(x) for x in row) for row in tensor)


@dataclass(frozen=True, slots=True)
class Box:
    """Complete edge lengths in metres (not half extents)."""

    size: tuple[float, float, float]

    def __post_init__(self):
        size = _tuple(self.size, 3, "box size")
        if min(size) <= 0:
            raise ValueError("box size must be positive")
        object.__setattr__(self, "size", size)


@dataclass(frozen=True, slots=True)
class Sphere:
    radius: float

    def __post_init__(self):
        object.__setattr__(self, "radius", _scalar(self.radius, "radius", positive=True))


@dataclass(frozen=True, slots=True)
class Plane:
    """Infinite half-space through the shape origin; normal points into free space."""

    normal: tuple[float, float, float] = (0., 0., 1.)

    def __post_init__(self):
        normal = np.asarray(_tuple(self.normal, 3, "plane normal"))
        scale = np.max(np.abs(normal))
        if scale == 0:
            raise ValueError("plane normal must be nonzero")
        normal = normal / scale
        normal /= np.linalg.norm(normal)
        object.__setattr__(self, "normal", tuple(float(x) for x in normal))


@dataclass(frozen=True, slots=True)
class ContactMaterial:
    friction: float = 0.
    restitution: float = 0.

    def __post_init__(self):
        object.__setattr__(self, "friction", _scalar(self.friction, "friction"))
        restitution = _scalar(self.restitution, "restitution")
        if restitution > 1:
            raise ValueError("restitution must be in [0, 1]")
        object.__setattr__(self, "restitution", restitution)


@dataclass(frozen=True, slots=True)
class Shape:
    name: str
    geometry: Box | Sphere | Plane
    position: tuple = field(default=(0., 0., 0.), kw_only=True)
    orientation: tuple = field(default=(0., 0., 0., 1.), kw_only=True)
    visual: bool = field(default=False, kw_only=True)
    collision: bool = field(default=True, kw_only=True)
    mass: bool = field(default=True, kw_only=True)
    material: ContactMaterial = field(default_factory=ContactMaterial, kw_only=True)

    def __post_init__(self):
        _name(self.name, "shape name")
        if type(self.geometry) not in (Box, Sphere, Plane):
            raise TypeError("geometry must be Box, Sphere or Plane")
        for name in ("visual", "collision", "mass"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"shape {name} requires bool")
        if not any((self.visual, self.collision, self.mass)):
            raise ValueError("a shape requires at least one explicit role")
        if type(self.material) is not ContactMaterial:
            raise TypeError("shape material requires ContactMaterial")
        object.__setattr__(self, "position", _tuple(self.position, 3, "shape position"))
        object.__setattr__(self, "orientation", tuple(_orientation(self.orientation, "shape orientation")))


@dataclass(frozen=True, slots=True)
class ExplicitMass:
    mass: float
    com: tuple = (0., 0., 0.)
    inertia_com: object = None

    def __post_init__(self):
        object.__setattr__(self, "mass", _scalar(self.mass, "mass", positive=True))
        object.__setattr__(self, "com", _tuple(self.com, 3, "COM"))
        object.__setattr__(self, "inertia_com", _tensor(self.inertia_com))


@dataclass(frozen=True, slots=True)
class ShapeMass:
    density: float

    def __post_init__(self):
        object.__setattr__(self, "density", _scalar(self.density, "density", positive=True))


@dataclass(frozen=True, slots=True)
class MassProperties:
    mass: float
    com: tuple
    inertia_com: tuple

    def inertia_about(self, point=(0., 0., 0.)):
        """Return a new tensor about a body-frame point using the parallel-axis theorem."""
        d = np.asarray(self.com) - _vector(point, 3, "inertia reference point")
        result = np.asarray(self.inertia_com) + self.mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        if not np.isfinite(result).all():
            raise ValueError("inertia about requested point is not representable")
        return result


@dataclass(frozen=True, slots=True)
class RigidBody:
    shapes: tuple[Shape, ...]
    mass: ExplicitMass | ShapeMass | None = None
    fixed: bool = False

    def __post_init__(self):
        if type(self.fixed) is not bool:
            raise TypeError("fixed requires bool")
        shapes = tuple(self.shapes)
        if not 1 <= len(shapes) <= 256 or any(type(s) is not Shape for s in shapes):
            raise ValueError("a body requires 1..256 Shape declarations")
        if len({s.name for s in shapes}) != len(shapes):
            raise ValueError("shape names must be unique within a body")
        if not self.fixed and any(type(s.geometry) is Plane for s in shapes):
            raise ValueError("an infinite plane requires a fixed body")
        if self.mass is None and not self.fixed:
            raise ValueError("a dynamic body requires ExplicitMass or ShapeMass")
        if self.mass is not None and type(self.mass) not in (ExplicitMass, ShapeMass):
            raise TypeError("mass requires ExplicitMass or ShapeMass")
        object.__setattr__(self, "shapes", shapes)
        mass_properties(self)


def mass_properties(body):
    """Freeze positive solid components exactly once, then shift each tensor to COM."""
    if type(body) is not RigidBody:
        raise TypeError("mass_properties requires RigidBody")
    if body.mass is None:
        return MassProperties(0., (0., 0., 0.), ((0., 0., 0.),) * 3)
    if type(body.mass) is ExplicitMass:
        return MassProperties(body.mass.mass, body.mass.com, body.mass.inertia_com)
    parts = []
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for shape in body.shapes:
            if not shape.mass:
                continue
            geometry = shape.geometry
            if type(geometry) is Box:
                size = np.asarray(geometry.size)
                mass = body.mass.density * np.prod(size)
                x, y, z = size
                tensor = np.diag([y*y + z*z, x*x + z*z, x*x + y*y]) * (mass / 12)
            elif type(geometry) is Sphere:
                radius = np.float64(geometry.radius)
                mass = body.mass.density * (4 * np.pi / 3) * radius**3
                tensor = np.eye(3) * (.4 * mass * radius**2)
            else:
                raise ValueError("an infinite plane cannot contribute finite shape mass")
            if not np.isfinite(mass) or mass <= 0 or not np.isfinite(tensor).all():
                raise ValueError("shape mass/inertia is outside finite positive FP64 range")
            rotation = quaternion_matrix(np.array([shape.orientation]))[0]
            parts.append((float(mass), np.asarray(shape.position), rotation @ tensor @ rotation.T))
        if not parts:
            raise ValueError("ShapeMass requires a shape with mass=True")
        total = sum(p[0] for p in parts)
        com = sum((mass / total) * center for mass, center, _ in parts)
        tensor = np.zeros((3, 3))
        for mass, center, local in parts:
            d = center - com
            tensor += local + mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        # Symmetric by construction; remove only arithmetic transpose asymmetry.
        tensor = .5 * tensor + .5 * tensor.T
    checked = ExplicitMass(total, com, tensor)
    return MassProperties(checked.mass, checked.com, checked.inertia_com)


def rigid_asset_record(body, *, gravity=(0., 0., -9.81)):
    """No file I/O. Dynamic Q is world body-origin xyz/xyzw; V is world COM v/omega."""
    if type(body) is not RigidBody:
        raise TypeError("rigid_asset_record requires RigidBody")
    mass_properties(body)
    return AssetRecord(
        body, "programmatic/rigid", fingerprint(body),
        0 if body.fixed else 7, 0 if body.fixed else 6,
        gravity=gravity,
        options={"rigid_coordinates": "world-body-origin-xyzw/world-com-v-omega-v1"},
        names={"link": ("body",), "joint": (),
               "collider": tuple(s.name for s in body.shapes if s.collision),
               "visual": tuple(s.name for s in body.shapes if s.visual)},
    )
