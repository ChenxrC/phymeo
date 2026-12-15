"""Object-space BOX mapping for asset conversion and texture baking.

All UVs use glTF's top-left origin. Projection coordinates and shading normals
must be in the same object frame. Apply texture scale and offset to positions
before projection. Chart coordinates are unwrapped so interpolation may cross
a tile boundary without a discontinuity.
"""
from math import isfinite
from numbers import Real

import numpy as np


def _weights(normal, blend):
    """Split absolute normals into single-face, edge and corner regions."""
    magnitude = np.abs(normal)
    largest = magnitude.max(axis=-1, keepdims=True)
    if (largest == 0).any():
        raise ValueError("box projection requires nonzero normals")
    if blend == 0:
        return np.eye(3)[magnitude.argmax(axis=-1)]
    if blend < np.finfo(np.float64).eps:
        # The transition band is narrower than the representable separation
        # at a tie. Equal maxima share the limiting contribution.
        ties = magnitude == largest
        return ties / ties.sum(axis=-1, keepdims=True)

    # L1 normalization after scaling avoids overflow even for non-unit input.
    unit = magnitude / largest
    unit /= unit.sum(axis=-1, keepdims=True)
    cut = (1.0 - blend) / 2.0
    # At a corner all three projections meet. At an edge, discard the
    # smallest component and redistribute its weight over the other two.
    corner = (1.0 + cut) * unit - cut
    omit = unit.argmin(axis=-1)
    pair = unit.copy()
    np.put_along_axis(pair, omit[..., None], 0.0, axis=-1)
    pair /= pair.sum(axis=-1, keepdims=True)
    terms = np.where(corner.min(axis=-1, keepdims=True) >= 0, corner, pair - cut)
    weights = np.maximum(terms, 0.0)
    return weights / weights.sum(axis=-1, keepdims=True)


def box_projection(positions, normals, *, blend=0.0):
    """Return three signed UV charts and weights for each sample.

    Inputs broadcast over their leading dimensions and end in XYZ. For
    example, pass triangle corners (N, 3, 3) and face normals (N, 1, 3).
    Results have shapes (..., 3, 2) and (..., 3), in X/Y/Z order. For a
    single-chart mesh use blend=0 and sum(uv * weights[..., None], axis=-2)
    per corner, duplicating vertices at chart seams. With a nonzero blend,
    sample each chart first and mix *values* with sample_box().
    """
    if isinstance(blend, bool) or not isinstance(blend, Real) or not isfinite(blend) or not 0 <= blend <= 1:
        raise ValueError("blend must be in [0, 1]")
    points = np.asarray(positions, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    for array in (points, normals):
        if array.shape[-1:] != (3,) or not np.isfinite(array).all():
            raise ValueError("positions and normals must be finite XYZ vectors")
    points, normals = np.broadcast_arrays(points, normals)
    x, y, z = np.moveaxis(points, -1, 0)
    nx, ny, nz = np.moveaxis(normals, -1, 0)
    u = np.stack((np.where(nx < 0, -y, y), np.where(ny < 0, x, -x),
                  np.where(nz < 0, y, -y)), axis=-1)
    v = 1.0 - np.stack((z, z, x), axis=-1)
    return np.stack((u, v), axis=-1), _weights(normals, float(blend))


def sample_box(linear_image, positions, normals, *, blend=0.0):
    """Bake repeating H×W×C linear fields onto arbitrary surface samples.

    The final axis can pack multiple fields such as linear RGB, roughness
    and raw normal-map channels. Decode sRGB before sampling and re-encode
    only color channels on output. For a tangent normal map, decode and
    normalize the resulting direction in the target tangent frame after
    sampling. Supply sample positions at destination texel centers.
    """
    image = np.asarray(linear_image)
    if (image.ndim != 3 or not all(image.shape) or
            not np.issubdtype(image.dtype, np.floating) or not np.isfinite(image).all()):
        raise ValueError("expected a nonempty, finite H x W x C linear floating-point image")
    uv, weights = box_projection(positions, normals, blend=blend)
    height, width, channels = image.shape
    result = np.zeros((weights.size // 3, channels), dtype=np.float64)
    for chart in range(3):
        amount = weights[..., chart].reshape(-1)
        active = amount > 0
        if not active.any():
            continue
        xy = uv[..., chart, :].reshape(-1, 2)[active] % 1.0
        xy = xy * (width, height) - 0.5
        lo = np.floor(xy).astype(np.intp)
        fx, fy = (xy - lo).T[..., None]
        x, y = lo.T
        next_x, next_y = (x + 1) % width, (y + 1) % height
        # The only negative index is -1, which wraps to the last texel.
        upper = image[y, x] * (1 - fx) + image[y, next_x] * fx
        lower = image[next_y, x] * (1 - fx) + image[next_y, next_x] * fx
        result[active] += (upper * (1 - fy) + lower * fy) * amount[active, None]
    return result.reshape((*weights.shape[:-1], channels))
