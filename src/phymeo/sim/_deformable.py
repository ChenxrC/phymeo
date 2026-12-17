"""Rest topology and material declarations shared by particle solvers."""

from dataclasses import dataclass, replace

import numpy as np

from ..core.validation import finite_real


@dataclass(frozen=True)
class DeformableMesh:
    """All topology indexes address the public particle state, including pinned nodes."""

    world: int
    start: int
    rest: np.ndarray
    elements: np.ndarray
    surface: np.ndarray
    measure: np.ndarray
    gradients: np.ndarray
    density: float
    young_modulus: float
    poisson_ratio: float
    thickness: float
    bending_stiffness: float
    hinges: tuple
    self_contact_distance: float = 0.
    contact_distance: float = 0.
    friction: float = 0.

    def shifted(self, world, offset):
        return replace(self, world=world, start=self.start + offset,
                       elements=self.elements + offset, surface=self.surface + offset,
                       hinges=tuple((nodes + offset, grad, k) for nodes, grad, k in self.hinges))


def _surface(cells):
    if cells.shape[1] == 3:
        return cells
    # Positive tet orientation, outward wound boundary, internal faces cancel.
    faces = {}
    for cell in cells:
        for face in cell[[[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]]:
            key = tuple(sorted(face))
            if key not in faces:
                faces[key] = face
            else:
                prior = faces[key]
                if prior is None or np.any(np.all(prior == face[[[0, 1, 2], [1, 2, 0], [2, 0, 1]]], axis=1)):
                    raise ValueError("overlapping or non-manifold tetrahedral face")
                faces[key] = None
    return np.asarray([face for face in faces.values() if face is not None], dtype=np.int64).reshape(-1, 3)


def _hinges(x, ids, stiffness):
    # A flat hinge measures the sum of the two edge-normalized altitude vectors.
    # The norm is zero at rest and invariant under rigid rotations.
    boundaries = {}
    for face in ids:
        for i, opposite in enumerate(face):
            edge = tuple(sorted((face[i-1], face[i-2])))
            neighbors = boundaries.setdefault(edge, [])
            neighbors.append(opposite)
            if len(neighbors) > 2:
                raise ValueError("non-manifold membrane edge")
    for (a, b), neighbors in boundaries.items():
        if len(neighbors) != 2 or not stiffness:
            continue
        edge = x[b] - x[a]
        length = np.linalg.norm(edge)
        offsets = x[neighbors] - x[a]
        along = offsets @ edge / (length * length)
        normal = offsets - along[:, None] * edge
        height = np.linalg.norm(normal, axis=1)
        gradient = np.r_[-np.sum(along / height), 1 / height]
        if np.linalg.norm((normal / height[:, None]).sum(axis=0)) > 1.e-5:
            raise ValueError("bending stiffness requires a flat rest hinge")
        yield np.array([a, b, *neighbors]), gradient, 2 * stiffness * length / height.sum()


def contact_parameter(value, name):
    value = finite_real(value, name)
    with np.errstate(over="ignore", under="ignore"):
        packed = np.float32(value)
    if value < 0 or not np.isfinite(packed) or (value and not packed):
        raise ValueError(f"{name} requires a nonnegative value representable in FP32")
    return value


def prepare_mesh(vertices, elements, dimension, density, young_modulus, poisson_ratio, thickness, pinned, bending):
    rho = finite_real(density, "density")
    young = finite_real(young_modulus, "young_modulus")
    nu = finite_real(poisson_ratio, "poisson_ratio")
    t = finite_real(thickness, "thickness")
    bending = finite_real(bending, "bending_stiffness")
    if bending < 0:
        raise ValueError("bending_stiffness must be nonnegative")
    if rho <= 0 or young <= 0 or not 0 <= nu < .5 or t <= 0:
        raise ValueError("require positive density, Young modulus and thickness, and 0 <= Poisson ratio < 0.5")
    raw = np.asarray(vertices)
    ids = np.asarray(elements)
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.dtype.kind not in "fiu" or not len(raw):
        raise ValueError("vertices must have shape (N, 3)")
    if (ids.ndim != 2 or ids.shape[1] != dimension + 1 or ids.dtype.kind not in "iu" or not len(ids)
            or ids.min() < 0 or ids.max() >= len(raw)):
        raise ValueError("invalid simplex indices or element arity")
    ids = ids.astype(np.int64)
    if len(np.unique(np.sort(ids, axis=1), axis=0)) != len(ids):
        raise ValueError("duplicate element")
    pins = np.asarray(pinned)
    if pins.ndim != 1 or (pins.size and (pins.dtype.kind not in "iu" or pins.min() < 0 or pins.max() >= len(raw))):
        raise ValueError("pinned must contain local vertex indices")
    # Derive rest data from the actual FP32 coordinates used at step zero.
    with np.errstate(over="ignore"):
        x = raw.astype(np.float32).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("vertices must be finite in FP32")
    basis = (x[ids[:, 1:]] - x[ids[:, :1]]).transpose(0, 2, 1)
    if dimension == 3:
        flip = np.linalg.det(basis) < 0
        ids[flip, 1:3] = ids[flip, 2:0:-1].copy()
        basis = (x[ids[:, 1:]] - x[ids[:, :1]]).transpose(0, 2, 1)
    else:
        # Orthonormal local chart for a membrane embedded in 3D.
        basis = np.linalg.qr(basis, mode="reduced")[1]
    scale = np.linalg.norm(basis, axis=1).max(axis=1)
    det = np.abs(np.linalg.det(basis))
    if np.any(det <= 1.e-7 * scale ** dimension):
        raise ValueError("degenerate rest element")
    measure = det / (6 if dimension == 3 else 2)
    mass = np.bincount(ids.ravel(), np.repeat(measure * rho * t / (dimension + 1), dimension + 1),
                       minlength=len(x))
    if np.any(mass <= 0) or not np.isfinite(mass).all():
        raise ValueError("unreferenced vertex or invalid lumped mass")
    inv = 1. / mass
    inv[pins.astype(np.int64)] = 0.
    hinges = tuple(_hinges(x, ids, bending)) if dimension == 2 else ()
    return DeformableMesh(0, 0, x, ids, _surface(ids), measure, np.linalg.inv(basis),
                          rho, young, nu, t, bending, hinges), inv


@dataclass(frozen=True)
class RigidSphere:
    world: int
    index: int
    name: str
    radius: float


def bind_spheres(particles, meshes, bodies):
    """A centered frictionless sphere has only translational contact response.

    Every normal force passes through its COM. Reject spin and offset geometry.
    Append sphere centers after all authored particles, keeping mesh indices stable.
    """
    from ._particles import ParticleHandle
    from ._rigid import ContactMaterial, RigidBody, Sphere

    states = dict(particles)
    available = {mesh.world for mesh in meshes}
    spheres = []
    for row in bodies:
        body = row.record.asset
        world = row.handle.world
        if type(body) is not RigidBody or len(body.shapes) != 1 or world not in available:
            raise ValueError("E_SCENE: mesh coupling requires one rigid sphere per participating world")
        shape = body.shapes[0]
        if (type(shape.geometry) is not Sphere or not shape.collision or any(shape.position)
                or shape.material != ContactMaterial() or (not body.fixed and any(body.properties.com))):
            raise ValueError("mesh coupling requires a centered frictionless sphere with zero restitution")
        if not np.isfinite(np.float32(shape.geometry.radius)) or np.float32(shape.geometry.radius) <= 0:
            raise ValueError("sphere radius is outside FP32 range")
        if body.fixed:
            pos, vel, weight = row.base_position, (0., 0., 0.), 0.
        else:
            if any(row.qd[3:]) or any(row.base_position) or tuple(row.base_orientation) != (0., 0., 0., 1.):
                raise ValueError("mesh sphere requires zero spin and a world-space COM state")
            pos, vel, weight = row.q[:3], row.qd[:3], 1. / body.properties.mass
        available.remove(world)
        handle = ParticleHandle(len(states), world)
        # Radius goes to the triangle contact owner, never the particle hash grid.
        states[handle] = (tuple(pos), tuple(vel), weight, 0.)
        spheres.append(RigidSphere(world, handle.index, row.handle.name, shape.geometry.radius))
    return states, tuple(spheres)
