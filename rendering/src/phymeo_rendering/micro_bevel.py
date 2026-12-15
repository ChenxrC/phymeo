"""Offline hard-edge shading for static triangle assets, in local metres."""

from collections import defaultdict
from dataclasses import dataclass
from math import cos, isfinite, radians
from numbers import Real

import numpy as np

from .mesh_data import TriangleMesh, _MAX_TRIANGLES, _MAX_VERTICES


@dataclass(frozen=True, slots=True)
class BevelGeometry:
    """Geometry for a mesh writer. A derived file must receive its own digest."""

    positions: tuple[tuple[float, float, float], ...]
    normals: tuple[tuple[float, float, float], ...]
    triangles: tuple[tuple[int, int, int], ...]
    texcoords: tuple[tuple[float, float], ...] | None
    edge_count: int


def _creases(mesh, points, faces, flat, limit):
    # Match *positions*, not UV or normal indices. A true shading seam
    # generally contains two vertices even when the geometry is watertight.
    edges = defaultdict(list)
    for face, tri in enumerate(mesh.triangles):
        for i, j in zip(tri, (tri[1], tri[2], tri[0])):
            a, b = mesh.positions[i], mesh.positions[j]
            edges[min(a, b), max(a, b)].append((face, a < b))

    bisectors = {}
    locked = set()
    links = defaultdict(list)
    for edge, uses in edges.items():
        if len(uses) == 1:
            continue
        if len(uses) != 2 or uses[0][1] == uses[1][1]:
            locked.update(edge)
            continue
        left, right = uses[0][0], uses[1][0]
        dot = faces[left] @ faces[right]
        if not (flat[left] and flat[right]) or dot <= -1 + 1e-7:
            locked.update(edge)
            continue
        if dot <= limit and dot < 1 - 1e-7:
            normal = faces[left] + faces[right]
            bisectors[edge] = normal / np.linalg.norm(normal)
        elif dot < 1 - 1e-7:
            locked.update(edge)
            continue
        for point in edge:
            links[point].append((left, right))

    # Use angle weighting so triangulating one side of a corner more finely
    # cannot pull the shared normal toward it. A disconnected fan at a single
    # point may join independent solids, so keep such endpoints unchanged.
    active = {p for e in bisectors for p in e} - locked
    incident = defaultdict(dict)
    if active:
        for face, tri in enumerate(mesh.triangles):
            for j, idx in enumerate(tri):
                point = mesh.positions[idx]
                if point in active:
                    a, b = points[tri[j-1]] - point, points[tri[(j+1) % 3]] - point
                    incident[point][face] = np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)
    corners = {}
    for point, weights in incident.items():
        graph = defaultdict(list)
        for left, right in links[point]:
            graph[left].append(right)
            graph[right].append(left)
        pending = [next(iter(weights))]
        seen = set()
        while pending:
            current = pending.pop()
            if current not in seen:
                seen.add(current)
                pending.extend(graph[current])
        if len(seen) != len(weights):
            continue
        normal = sum(faces[f] * w for f, w in weights.items())
        if all(normal @ faces[f] > 1e-7 for f in weights):
            corners[point] = normal / np.linalg.norm(normal)
    return bisectors, corners


def micro_bevel(mesh: TriangleMesh, *, width_m: float, angle_deg: float = 35.) -> BevelGeometry:
    """Subdivide flat hard edges and bend normals in a narrow surface band.

    Pass the decoded result of load_mesh. Export the returned arrays to a new
    asset and bind it as usual. The source positions, original face planes,
    winding, and per-face UV interpolation are preserved. This affects shading,
    not silhouette, collision geometry or the physical radius of the object.

    Width is measured on the surface, capped at half the triangle inradius
    for insets and one third of the side length for corner transitions.
    Only oppositely wound pairs of exactly coincident hard edges on flat
    shaded faces are eligible. Smooth bevels, open or nonmanifold edges, and
    nearly opposite faces do not generate bevels. Apply once at import.
    A zero width returns the original geometry unchanged.
    """
    if not isinstance(mesh, TriangleMesh):
        raise TypeError('mesh must be a TriangleMesh')
    for label, value in (('width_m', width_m), ('angle_deg', angle_deg)):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f'{label} must be real')
        if not isfinite(value) or value < 0:
            raise ValueError(f'{label} must be nonnegative and finite')
    if not 0 < angle_deg < 180:
        raise ValueError('angle_deg must be in (0, 180)')
    original = BevelGeometry(mesh.positions, mesh.normals, mesh.triangles, mesh.texcoords, 0)
    if width_m == 0:
        return original

    points = np.asarray(mesh.positions, dtype=np.float64)
    normals = np.asarray(mesh.normals, dtype=np.float64)
    uv = None if mesh.texcoords is None else np.asarray(mesh.texcoords, dtype=np.float64)
    triangles = np.asarray(mesh.triangles)
    p = points[triangles]
    area = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    twice_area = np.linalg.norm(area, axis=1)
    if not np.isfinite(twice_area).all() or (twice_area <= 0).any():
        raise ValueError('triangle area must be representable')
    faces = area / twice_area[:, None]
    flat = (np.linalg.norm(normals[triangles] - faces[:, None, :], axis=2) <= 1e-4).all(axis=1)
    folds, corners = _creases(mesh, points, faces, flat, cos(radians(angle_deg)))
    if not folds:
        return original

    new_p = list(mesh.positions)
    new_n = [tuple(corners.get(p, n)) for p, n in zip(mesh.positions, mesh.normals)]
    new_uv = None if uv is None else list(mesh.texcoords)
    result = []
    source = []

    def vertex(indices, weights, normal):
        if len(new_p) >= _MAX_VERTICES:
            raise ValueError('micro bevel exceeds the renderer vertex budget')
        new_p.append(tuple(weights @ points[indices]))
        new_n.append(tuple(normal))
        if uv is not None:
            new_uv.append(tuple(weights @ uv[indices]))
        return len(new_p) - 1

    # Interpolate a given endpoint pair in the same order on both faces.
    # Reuse the index as well when there is no UV or normal seam.
    cuts = {}

    def cut(a, b, t, normal):
        if (a, b) not in cuts:
            cuts[a, b] = vertex([a, b], np.array([1 - t, t]), normal)
        return cuts[a, b]

    unit = np.eye(3)
    for f, tri in enumerate(triangles):
        start = len(result)
        positions = [mesh.positions[i] for i in tri]
        keys = [tuple(sorted((positions[i], positions[(i+1) % 3]))) for i in range(3)]
        if not any(pt in corners for pt in positions) and not any(e in folds for e in keys):
            result.append(mesh.triangles[f])
        else:
            lengths = np.linalg.norm(p[f, [1, 2, 0]] - p[f, [2, 0, 1]], axis=1)
            center = lengths / lengths.sum()
            radius = twice_area[f] / lengths.sum()
            inset = min(width_m / radius, .5)
            interior = [vertex(tri, (1 - inset) * q + inset * center, faces[f]) for q in unit]
            result.append(tuple(interior))

            for i, key in enumerate(keys):
                j = (i + 1) % 3
                a, b = int(tri[i]), int(tri[j])
                u, v = interior[i], interior[j]
                t = min(width_m / lengths[(i+2) % 3], 1/3)
                # Only change endpoint normals at connected, unambiguous
                # corners. Keep the sides of a UV seam separate.
                if key in folds or positions[i] in corners:
                    mid = cut(a, b, t, folds.get(key, faces[f]))
                    result.append((a, mid, u))
                    a = mid
                if key in folds or positions[j] in corners:
                    mid = cut(b, int(tri[i]), t, folds.get(key, faces[f]))
                    result.append((mid, b, v))
                    b = mid
                result.extend(((a, b, v), (a, v, u)))
        if len(result) > _MAX_TRIANGLES:
            raise ValueError('micro bevel exceeds the renderer triangle budget')
        source.extend([f] * (len(result) - start))

    # The asset loader uses FLOAT POSITION. Reject strips which collapse
    # after serialization rather than returning invalid or flipped geometry.
    xyz = np.asarray(new_p, '<f4').astype(np.float64)[result]
    winding = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    if not np.isfinite(winding).all() or np.any((winding * faces[source]).sum(axis=1) <= 0):
        raise ValueError('width_m or mesh coordinates cannot preserve winding in FLOAT')
    return BevelGeometry(tuple(new_p), tuple(new_n), tuple(result),
                         tuple(new_uv) if uv is not None else None, len(folds))
