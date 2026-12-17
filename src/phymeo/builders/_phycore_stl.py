"""Owned STL triangles and convex collision data in the authored geometry frame."""

import struct
from dataclasses import dataclass

import numpy as np

from ..geometry.visual import VisualMesh
from ._native_stl import binary_stl


@dataclass(frozen=True)
class ConvexSTL:
    visual: VisualMesh
    polygons: tuple
    normals: tuple
    planar: bool = False


def stl_visual(name, content, scale):
    """Decode owned display triangles while preserving scale and winding."""
    data = binary_stl(content)
    if len(data) < 84:
        raise ValueError(f"{name}: truncated STL")
    count = struct.unpack_from("<I", data, 80)[0]
    if not 0 < count <= np.iinfo(np.int32).max // 3 or len(data) != 84 + 50 * count:
        raise ValueError(f"{name}: invalid STL triangle count")
    record = np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("attribute", "<u2")])
    points = np.frombuffer(data, dtype=record, offset=84)["points"].reshape(-1, 3)
    scale = np.asarray(scale, dtype=np.float64)
    if scale.shape != (3,) or not np.isfinite(scale).all() or not np.all(scale != 0):
        raise ValueError(f"{name}: STL scale must contain three nonzero finite values")
    vertices, inverse = np.unique((points * scale).astype(np.float32), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    if np.count_nonzero(scale < 0) % 2:
        faces = faces[:, (0, 2, 1)]
    return VisualMesh(name, vertices, faces)


def _tetra_volumes(triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    return np.einsum("ij,ij->i", a, np.cross(b, c)) / 6


def solid_mass_properties(mesh, density, *, legacy=False):
    """Integrate authored triangles; MuJoCo legacy meshes use unsigned pyramids."""
    vertices = mesh.vertices.astype(np.float64)
    anchor = vertices.mean(axis=0)
    triangles = (vertices - anchor)[mesh.triangles]
    if legacy:
        # First find the area-weighted face centroid, then the volume-weighted
        # COM. MuJoCo measures the final unsigned pyramids about this new COM.
        a, b, c = triangles.transpose(1, 0, 2)
        areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        if not areas.sum():
            raise ValueError(f"{mesh.name}: mesh has no surface area")
        face_center = np.average(triangles.mean(axis=1), axis=0, weights=areas)
        pyramids = triangles - face_center
        weights = np.abs(_tetra_volumes(pyramids))
        if not weights.sum():
            raise ValueError(f"{mesh.name}: mesh has no usable volume")
        center = face_center + np.average(pyramids.sum(axis=1), axis=0, weights=weights) / 4
        anchor += center
        triangles -= center
    volumes = _tetra_volumes(triangles)
    if legacy:
        volumes = np.abs(volumes)
    volume = volumes.sum()
    if not np.isfinite(volume) or abs(volume) <= np.finfo(float).eps * np.abs(volumes).sum():
        raise ValueError(f"{mesh.name}: collision mesh has no usable signed volume")
    weights = volumes * np.sign(volume) * density
    mass = weights.sum()
    sums = triangles.sum(axis=1)
    center = np.zeros(3) if legacy else weights @ sums / (4 * mass)
    second = (sums.T @ (weights[:, None] * sums)
              + np.einsum("t,tvi,tvj->ij", weights, triangles, triangles)) / 20
    second -= mass * np.outer(center, center)
    return mass, anchor + center, np.eye(3) * np.trace(second) - second


def compile_stl(name, content, scale):
    """Keep the original triangles and compile the support surface for PhyCore."""
    return compile_convex_mesh(stl_visual(name, content, scale))


def compile_convex_mesh(visual, *, allow_planar=False):
    """Compile convex support using the vertices of an owned display mesh."""
    from scipy.spatial import ConvexHull, QhullError

    try:
        hull = ConvexHull(visual.vertices)
    except QhullError as exc:
        if allow_planar and len(visual.vertices) >= 3:
            points = visual.vertices.astype(np.float64)
            points -= points.mean(axis=0)
            _, singular, axes = np.linalg.svd(points, full_matrices=False)
            tolerance = singular[0] * np.finfo(np.float32).eps
            if singular[1] > tolerance and singular[2] <= tolerance:
                boundary = ConvexHull(points @ axes[:2].T).vertices
                face = tuple(map(int, boundary))
                normal = np.cross(axes[0], axes[1])
                return ConvexSTL(visual, (face, face[::-1]), (tuple(normal), tuple(-normal)), planar=True)
        raise ValueError(f"{visual.name}: collision mesh needs a three-dimensional convex hull") from exc

    # Qhull triangulates its boundary. Reassemble coplanar source facets to
    # avoid introducing artificial contact edges inside flat faces.
    groups = {}
    for triangle, plane in zip(hull.simplices, hull.equations, strict=True):
        key = tuple(np.round(plane, 12))
        if key not in groups:
            groups[key] = (plane[:3], set())
        groups[key][1].update(map(int, triangle))
    polygons, normals = [], []
    for normal, indices in groups.values():
        ids = np.asarray(sorted(indices))
        points = visual.vertices[ids]
        relative = points - points.mean(axis=0)
        direction = relative[0] / np.linalg.norm(relative[0])
        tangent = np.cross(normal, direction)
        angles = np.arctan2(relative @ tangent, relative @ direction)
        polygons.append(tuple(map(int, ids[np.argsort(angles)])))
        normals.append(tuple(normal))
    return ConvexSTL(visual, tuple(polygons), tuple(normals))
