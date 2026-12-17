"""Closed triangle surfaces in the owning body frame for MPM colliders."""

import numpy as np


def _round_mesh(kind, size, segments=32):
    radius = size[0]
    if kind == "cylinder":
        rings = [(radius, -size[1]), (radius, size[1])]
        half_height = size[1]
    else:
        angles = np.linspace(-np.pi / 2, np.pi / 2, segments // 2 + 1)[1:-1]
        rings = [(radius * np.cos(a), radius * np.sin(a)) for a in angles]
        half_height = radius
    circle = np.arange(segments) * (2 * np.pi / segments)
    vertices = [(r * np.cos(a), r * np.sin(a), z) for r, z in rings for a in circle]
    bottom, top = len(vertices), len(vertices) + 1
    vertices.extend([(0, 0, -half_height), (0, 0, half_height)])
    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        faces.append((bottom, j, i))
        last = segments * (len(rings) - 1)
        faces.append((top, last + i, last + j))
        for offset in range(0, last, segments):
            a, b = offset + i, offset + j
            faces.extend([(a, b, b + segments), (a, b + segments, a + segments)])
    return vertices, faces


def collider_triangles(surface):
    if surface.kind == "mesh":
        vertices, triangles = surface.vertices, surface.triangles
    elif surface.kind == "box":
        from ..backends.prepared_rays import _box_mesh

        vertices, triangles = _box_mesh(surface.size)
    elif surface.kind in ("cylinder", "sphere"):
        vertices, triangles = _round_mesh(surface.kind, surface.size)
    else:
        raise ValueError(f"unsupported moving MPM collider {surface.name}: {surface.kind}")
    p = np.asarray(vertices)
    q = np.asarray(surface.rotation_xyzw)
    t = 2 * np.cross(q[:3], p)
    return np.asarray(p + q[3] * t + np.cross(q[:3], t) + surface.position, np.float32), np.asarray(
        triangles, np.int32
    )
