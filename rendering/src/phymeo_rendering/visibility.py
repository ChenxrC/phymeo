"""Conservative frustum culling for world-space axis-aligned bounds."""

import numpy as np


def _real_array(values, name):
    values = np.asarray(values)
    if values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    values = values.astype(np.float64, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain finite numbers")
    return values


def _unit(vector, name):
    scale = np.max(np.abs(vector))
    if scale == 0:
        raise ValueError(f"{name} must have a nonzero direction")
    scaled = vector / scale
    return scaled / np.linalg.norm(scaled)


def frustum_planes(*, eye, forward, up, left, right, bottom, top, near, far,
                   orthographic=False):
    """Return six inward world planes in left/right/bottom/top/near/far order.

    Side extents are distances on the near plane in camera right/up coordinates.
    Depth increases along forward. A point is inside when n·point + d >= 0 for
    every returned row (nx, ny, nz, d).
    """
    eye = _real_array(eye, "eye")
    forward = _real_array(forward, "forward")
    up = _real_array(up, "up")
    if any(vector.shape != (3,) for vector in (eye, forward, up)):
        raise ValueError("eye, forward and up must each have shape (3,)")
    extents = _real_array((left, right, bottom, top, near, far), "frustum extents")
    if extents.shape != (6,):
        raise ValueError("frustum extents must be scalars")
    left, right, bottom, top, near, far = extents
    if not (left < right and bottom < top and 0 < near < far):
        raise ValueError("expected left < right, bottom < top and 0 < near < far")
    if not isinstance(orthographic, (bool, np.bool_)):
        raise ValueError("orthographic must be a boolean")

    forward = _unit(forward, "forward")
    horizontal = np.cross(forward, _unit(up, "up"))
    if np.linalg.norm(horizontal) <= 32 * np.finfo(np.float64).eps:
        raise ValueError("forward and up must define independent directions")
    horizontal = _unit(horizontal, "camera right")
    vertical = np.cross(horizontal, forward)
    normals = np.array((horizontal, -horizontal, vertical, -vertical, forward, -forward))
    offsets = np.array((-left, right, -bottom, top, -near, far))
    if not orthographic:
        # At depth z the side extents scale by z / near. Each sloping plane
        # contains the eye. Scale first to support narrow and wide frusta.
        side_extents = offsets[:4].copy()
        scale = np.maximum(near, np.abs(side_extents))
        normals[:4] = (near / scale)[:, None] * normals[:4]
        normals[:4] += (side_extents / scale)[:, None] * forward
        normals[:4] /= np.linalg.norm(normals[:4], axis=1)[:, None]
        offsets[:4] = 0.0
    offsets -= normals @ eye
    if not np.isfinite(offsets).all():
        raise ValueError("world-space frustum planes exceed the representable range")
    return np.column_stack((normals, offsets))


def frustum_aabb_mask(centers, half_extents, planes):
    """Keep boxes intersecting all six inward half-spaces, including tangency.

    Centers and nonnegative half-extents end in xyz and may have broadcastable
    batch dimensions. A retained box can still miss a corner of the frustum.
    """
    centers = _real_array(centers, "centers")
    half_extents = _real_array(half_extents, "half_extents")
    planes = _real_array(planes, "planes")
    if centers.shape[-1:] != (3,) or half_extents.shape[-1:] != (3,):
        raise ValueError("centers and half_extents must end in three world coordinates")
    if np.any(half_extents < 0):
        raise ValueError("half_extents must be nonnegative")
    if planes.shape != (6, 4) or np.any(np.all(planes[:, :3] == 0, axis=1)):
        raise ValueError("expected six plane rows with nonzero normals")
    normals = planes[:, :3].T
    offsets = planes[:, 3]
    with np.errstate(over="ignore", invalid="ignore"):
        radius = half_extents @ np.abs(normals)
        upper = centers @ normals + offsets + radius
        # Match the precision of submitted float32 transforms. Magnitudes of
        # individual terms preserve the allowance under large-origin cancellation.
        magnitude = np.abs(centers) @ np.abs(normals) + np.abs(offsets) + radius
        allowance = 8 * np.finfo(np.float32).eps * magnitude
        outside = (upper < -allowance) & np.isfinite(upper) & np.isfinite(allowance)
    return ~np.any(outside, axis=-1)
