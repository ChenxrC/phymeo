"""Decode native robot meshes in their authored local frame at compile time."""

import struct

import numpy as np

from ..geometry.visual import VisualMesh
from ._phycore_stl import stl_visual
from ._robot_mesh import _read_obj


def mesh_from_arrays(name, vertices, faces=None, scale=(1., 1., 1.), *, uvs=None):
    """Build owned triangles; a source containing just vertices describes a convex hull."""
    points = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    scale = np.asarray(scale, dtype=np.float64)
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale == 0):
        raise ValueError(f"{name}: mesh scale requires three finite nonzero components")
    with np.errstate(over="ignore", invalid="ignore"):
        points = (points * scale).astype(np.float32)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError(f"{name}: mesh vertices must be finite in FP32")

    if faces is None or np.size(faces) == 0:
        from scipy.spatial import ConvexHull, QhullError

        try:
            hull = ConvexHull(points)
        except QhullError as exc:
            raise ValueError(f"{name}: vertex-only mesh requires a three-dimensional hull") from exc
        # Qhull simplices need explicit outward winding for signed mass integration.
        faces = hull.simplices.copy()
        a, b, c = points[faces].astype(np.float64).transpose(1, 0, 2)
        flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
        faces[flip] = faces[flip][:, (0, 2, 1)]
    else:
        faces = np.asarray(faces).reshape(-1, 3)
        if faces.dtype.kind not in "iu" or np.any(faces < 0) or np.any(faces >= len(points)):
            raise ValueError(f"{name}: invalid mesh vertex index")
        if np.count_nonzero(scale < 0) % 2:
            faces = faces[:, (0, 2, 1)]
    return VisualMesh(name, points, faces, uvs)


def _msh(name, content, scale):
    if len(content) < 16:
        raise ValueError(f"{name}: truncated MuJoCo MSH header")
    nv, nn, nt, nf = struct.unpack_from("<4i", content)
    if nv < 4 or nf < 0 or nn not in (0, nv) or nt not in (0, nv):
        raise ValueError(f"{name}: invalid MuJoCo MSH element counts")
    if len(content) != 16 + 12 * (nv + nn + nf) + 8 * nt:
        raise ValueError(f"{name}: MuJoCo MSH length disagrees with element counts")
    vertices = np.frombuffer(content, "<f4", 3 * nv, 16)
    uv_offset = 16 + 12 * (nv + nn)
    uvs = np.frombuffer(content, "<f4", 2 * nt, uv_offset) if nt else None
    faces = np.frombuffer(content, "<i4", 3 * nf, uv_offset + 8 * nt)
    return mesh_from_arrays(name, vertices, faces, scale, uvs=uvs)


def read_mesh(name, path, scale=(1., 1., 1.), *, content_type=None, content=None):
    """Decode the binary MSH, OBJ or STL identified by the asset declaration."""
    formats = {"model/obj": ".obj", "model/stl": ".stl", "model/vnd.mujoco.msh": ".msh"}
    kind = formats.get(content_type) if content_type else path.suffix.lower()
    if kind == ".stl":
        return stl_visual(name, path.read_bytes() if content is None else content, scale)
    if kind == ".obj":
        vertices, faces = _read_obj(path, name, content, bounded=False)
        return mesh_from_arrays(name, vertices, faces, scale)
    if kind == ".msh":
        return _msh(name, path.read_bytes() if content is None else content, scale)
    raise NotImplementedError(f"{name}: unsupported mesh format {content_type or path.suffix!r} ({path.name})")
