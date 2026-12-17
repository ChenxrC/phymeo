"""Read an MJCF terrain asset into a normalized grid increasing along local Y."""

import struct
from io import BytesIO
from pathlib import Path

import numpy as np

from ._robot_xml import _attributes, _children, _numbers


def terrain_surface(name, size, grid):
    from ..geometry.visual import VisualMesh
    rows, cols = grid.shape
    x, y = np.meshgrid(np.linspace(-size[0], size[0], cols), np.linspace(-size[1], size[1], rows))
    vertices = np.column_stack((x.ravel(), y.ravel(), grid.ravel() * size[2]))
    corners = np.arange(grid.size, dtype=np.int32).reshape(grid.shape)[:-1, :-1].ravel()
    triangles = np.concatenate((np.column_stack((corners, corners + 1, corners + cols + 1)),
                                np.column_stack((corners, corners + cols + 1, corners + cols))))
    return VisualMesh(name, vertices, triangles)


def read_heightfield(node, directory, strip, asset):
    _attributes(node, {"name", "file", "size", "nrow", "ncol", "elevation", "content_type"}, "MJCF hfield")
    _children(node, set(), "MJCF hfield")
    filename = node.get("file")
    name = node.get("name") or (Path(filename).stem if filename else "")
    if not name:
        raise ValueError("MJCF hfield requires an asset name")
    size = tuple(_numbers(node, "size", 4, name))
    if min(size) <= 0:
        raise ValueError(f"{name}: heightfield dimensions must be positive")
    if filename:
        rel = Path(filename.replace("\\", "/"))
        path = directory / (rel.name if strip == "true" else rel)
        data = asset.mesh_bytes(path)
        if data is None:
            data = path.read_bytes()
        mime = node.get("content_type")
        if mime == "image/png" or (mime is None and path.suffix.lower() == ".png"):
            try:
                from PIL import Image
            except ImportError as exc:
                raise ImportError("MJCF PNG heightfields require Pillow (phymeo[png])") from exc
            with Image.open(BytesIO(data), formats=["PNG"]) as image:
                # MuJoCo decodes PNG as 8-bit grayscale using the red channel.
                if image.mode.startswith("I;16") or image.mode == "I":
                    grid = np.asarray(image, dtype=np.uint16) >> 8
                else:
                    grid = np.asarray(image.convert("RGB").getchannel("R"))
                grid = grid[::-1]
        elif mime in (None, "application/octet-stream"):
            if len(data) < 8:
                raise ValueError(f"{name}: truncated heightfield header")
            rows, cols = struct.unpack_from("<ii", data)
            if min(rows, cols) < 2 or len(data) != 8 + 4 * rows * cols:
                raise ValueError(f"{name}: invalid heightfield binary dimensions or length")
            grid = np.frombuffer(data, dtype="<f4", offset=8).reshape(rows, cols)
        else:
            raise ValueError(f"{name}: unsupported heightfield content_type {mime!r}")
    else:
        rows, cols = (int(node.get(k, "0")) for k in ("nrow", "ncol"))
        if min(rows, cols) < 2:
            raise ValueError(f"{name}: heightfield requires at least two rows and columns")
        if "elevation" in node.attrib:
            grid = _numbers(node, "elevation", rows * cols, name).astype(np.float32).reshape(rows, cols)[::-1]
        else:
            grid = np.zeros((rows, cols), dtype=np.float32)
    if min(grid.shape) < 2 or not np.isfinite(grid).all():
        raise ValueError(f"{name}: invalid heightfield samples")
    grid = grid.astype(np.float64) - float(grid.min())
    peak = grid.max()
    if peak:
        grid /= peak
    return name, (size, grid.astype(np.float32))
