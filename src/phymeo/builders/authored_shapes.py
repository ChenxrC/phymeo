"""Cold lowering of authored compound bodies and convex collision assets."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from ..dynamics.rotation import matrix_quaternion, quaternion_matrix
from ..geometry.visual import VisualInstance, VisualMesh
from ._phycore_stl import compile_convex_mesh
from .native_assembly import NativeRigidShape, NativeStaticShape, _vector


@dataclass(frozen=True)
class NativeCompoundBody:
    name: str
    position: tuple
    orientation_xyzw: tuple
    shapes: tuple
    mass: float
    inertia: tuple
    com: tuple
    inertia_rotation_xyzw: tuple


def convex_geometry(name, vertices, triangles, scale, position, orientation_xyzw, **material):
    scale = np.asarray(_vector(scale, 3, "mesh scale"))
    if not np.all(scale != 0):
        raise ValueError(f"{name}: mesh scale must be nonzero")
    triangles = np.asarray(triangles)
    if np.count_nonzero(scale < 0) % 2:
        triangles = triangles[:, (0, 2, 1)]
    visual = VisualMesh(name, np.asarray(vertices) * scale, triangles)
    mesh = compile_convex_mesh(visual, allow_planar=True)
    return NativeStaticShape(name, "mesh", tuple(np.ptp(visual.vertices, axis=0) / 2),
                             position, orientation_xyzw, mesh=mesh, **material)


def triangle_geometry(name, vertices, triangles, scale, position, orientation_xyzw, **material):
    """Retain exact indexed faces, including open surfaces and planar meshes."""
    scale = np.asarray(_vector(scale, 3, "mesh scale"))
    if not np.all(scale != 0):
        raise ValueError(f"{name}: mesh scale must be nonzero")
    mesh = VisualMesh(name, np.asarray(vertices) * scale, triangles)
    return NativeStaticShape(name, "triangle_mesh", tuple(np.ptp(mesh.vertices, axis=0) / 2),
                             position, orientation_xyzw, mesh=mesh, **material)


def _part_mass_properties(shape):
    if shape.mesh is None:
        from .primitive_phycore import _mass_and_inertia

        mass, inertia = _mass_and_inertia(NativeRigidShape(
            "part", shape.kind, shape.size, density=1.,
        ))
        return mass, np.zeros(3), np.diag(inertia)

    from trimesh import Trimesh

    faces = [(polygon[0], polygon[i], polygon[i + 1])
             for polygon in shape.mesh.polygons for i in range(1, len(polygon) - 1)]
    solid = Trimesh(vertices=shape.mesh.visual.vertices, faces=faces, process=False)
    props = solid.mass_properties
    return float(props.mass), props.center_mass, props.inertia


def compile_compound_body(name, position, orientation_xyzw, parts, *, mass=None,
                          diag_inertia=None):
    """Combine geometry-local mass properties into the authored body frame."""
    if not name:
        raise ValueError("compound body requires a name")
    position = _vector(position, 3, "body position")
    orientation_xyzw = _vector(orientation_xyzw, 4, "body orientation")
    if not np.isclose(np.linalg.norm(orientation_xyzw), 1., rtol=0, atol=1e-10):
        raise ValueError("compound body requires a unit XYZW orientation")
    parts = tuple(parts)
    if not parts or len({shape.name for shape, _ in parts}) != len(parts):
        raise ValueError("compound body requires unique collision shapes")
    rows = []
    for shape, density in parts:
        if not np.isfinite(density) or density < 0:
            raise ValueError(f"{shape.name}: invalid density")
        if density == 0 or getattr(shape.mesh, "planar", False):
            # An open shell has no volumetric inertia. Other shapes still
            # have to provide positive mass and principal inertia for the body.
            continue
        volume, center, inertia = _part_mass_properties(shape)
        if not np.isfinite(volume) or volume <= 0:
            raise ValueError(f"{shape.name}: convex volume must be positive")
        rotation = quaternion_matrix(np.asarray([shape.orientation_xyzw]))[0]
        rows.append((volume * density, np.asarray(shape.position) + rotation @ center,
                     density * (rotation @ inertia @ rotation.T)))
    total = sum(row[0] for row in rows)
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"{name}: compound body requires positive shape mass")
    com = sum(weight * center for weight, center, _ in rows) / total
    inertia = np.zeros((3, 3))
    for weight, center, part_inertia in rows:
        delta = center - com
        inertia += part_inertia + weight * ((delta @ delta) * np.eye(3) - np.outer(delta, delta))
    if mass is not None:
        inertia *= mass / total
        total = mass
    if diag_inertia is None:
        principal, axes = np.linalg.eigh(inertia)
        if np.linalg.det(axes) < 0:
            axes[:, 2] *= -1
        rotation = matrix_quaternion(axes)
    else:
        principal = np.asarray(diag_inertia)
        rotation = (0., 0., 0., 1.)
    with np.errstate(divide="ignore", over="ignore", under="ignore"):
        values = np.asarray((total, *principal, 1 / total, *(1 / principal)), np.float32)
    if not np.isfinite(values).all() or not (values > 0).all():
        raise ValueError(f"{name}: mass and principal inertia must be positive finite FP32")
    return NativeCompoundBody(name, position, orientation_xyzw, tuple(shape for shape, _ in parts),
                              float(total), tuple(principal), tuple(com), tuple(rotation))


def local_shapes(body):
    if isinstance(body, NativeCompoundBody):
        return body.shapes
    return (NativeStaticShape(body.name, body.kind, body.size, (0., 0., 0.),
                              body.geom_orientation_xyzw, body.friction, body.contact_dim),)


def shape_identity(shape):
    if shape.kind == "heightfield":
        return (repr(shape), shape.heightfield_base, shape.heightfield.shape,
                sha256(shape.heightfield.tobytes()).hexdigest())
    mesh = visual_mesh(shape)
    if mesh is None:
        return repr(shape)
    return repr(shape), sha256(mesh.vertices.tobytes() + mesh.triangles.tobytes()).hexdigest()


def visual_mesh(shape):
    if shape.kind in {"triangle_mesh", "heightfield"}:
        return shape.mesh
    return shape.mesh.visual if shape.mesh is not None else None


def visual_instance(shape, body):
    mesh = visual_mesh(shape)
    return VisualInstance(shape.name, body, "mesh" if mesh is not None else shape.kind,
                          () if mesh is not None else shape.size,
                          shape.position, shape.orientation_xyzw, (.5, .5, .5, 1.),
                          mesh=mesh.name if mesh is not None else None)
