"""First-order ray differentials for explicitly filtered camera paths.

All vectors are world-space. Derivative dimensions describe ONE camera stratum
(1/sqrt(camera_samples) pixel); independent accumulation batches do not shrink
it. Geometry intersections and transport weights still use the central ray.
This local linear model does not integrate visibility/topology discontinuities.

Reference: PBRT 4e Texture Sampling and Antialiasing, specular differentials.
https://www.pbr-book.org/4ed/Textures_and_Materials/Texture_Sampling_and_Antialiasing
"""
from dataclasses import dataclass
import math


def _v(v):
    v = tuple(float(x) for x in v)
    if len(v) != 3 or not all(math.isfinite(x) for x in v):
        raise ValueError('differential vectors must contain three finite values')
    return v


def _add(a, b): return tuple(x + y for x, y in zip(a, b, strict=True))
def _sub(a, b): return tuple(x - y for x, y in zip(a, b, strict=True))
def _mul(a, b): return tuple(x * b for x in a)
def _dot(a, b): return math.fsum(x * y for x, y in zip(a, b, strict=True))


def _normalized_derivative(v, dv):
    length = math.hypot(*v)
    if not math.isfinite(length) or length == 0:
        raise ValueError('cannot normalize degenerate differential direction')
    n = _mul(v, 1 / length)
    return n, _mul(_sub(dv, _mul(n, _dot(n, dv))), 1 / length)


@dataclass(frozen=True, slots=True)
class RayDifferential:
    origin: tuple
    direction: tuple
    origin_dx: tuple
    origin_dy: tuple
    direction_dx: tuple
    direction_dy: tuple

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            object.__setattr__(self, name, _v(getattr(self, name)))
        if abs(math.hypot(*self.direction) - 1) > 1e-8:
            raise ValueError('differential central direction must be unit length')


def camera_differential(origin, sensor_x, sensor_y, fx, fy, *, camera_samples=1, rotation=None):
    if camera_samples not in (1, 4, 16, 64) or type(camera_samples) is not int:
        raise ValueError('camera samples must be 1, 4, 16 or 64')
    if not all(math.isfinite(v) for v in (sensor_x, sensor_y, fx, fy)) or fx <= 0 or fy <= 0:
        raise ValueError('finite positive camera focal lengths required')
    cell = 1 / math.sqrt(camera_samples)
    direction, dx = _normalized_derivative((sensor_x, -sensor_y, -1), (cell / fx, 0, 0))
    _, dy = _normalized_derivative((sensor_x, -sensor_y, -1), (0, -cell / fy, 0))
    if rotation is not None:
        rows = tuple(_v(row) for row in rotation)
        if len(rows) != 3:
            raise ValueError('camera rotation requires 3 rows')
        direction, dx, dy = (tuple(_dot(row, v) for row in rows) for v in (direction, dx, dy))
    return RayDifferential(_v(origin), direction, (0, 0, 0), (0, 0, 0), dx, dy)


def intersect_plane(ray, point, normal):
    """Central t and world-position derivatives at that SAME tangent plane."""
    point, normal = _v(point), _v(normal)
    denominator = _dot(ray.direction, normal)
    if denominator == 0:
        raise ValueError('grazing differential plane intersection is undefined')
    t = _dot(_sub(point, ray.origin), normal) / denominator
    p = _add(ray.origin, _mul(ray.direction, t))
    results = []
    for od, dd in ((ray.origin_dx, ray.direction_dx), (ray.origin_dy, ray.direction_dy)):
        propagated = _add(od, _mul(dd, t))
        dt = -_dot(propagated, normal) / denominator
        results.append(_add(propagated, _mul(ray.direction, dt)))
    if not all(math.isfinite(x) for v in (p, *results) for x in v):
        raise ValueError('nonfinite differential plane projection')
    return t, p, results[0], results[1]


def project_uv(dpdx, dpdy, edge1, edge2, uv1, uv2):
    """Project position derivatives through the hit triangle's world/UV map."""
    a, b = _v(edge1), _v(edge2)
    aa, ab, bb = _dot(a, a), _dot(a, b), _dot(b, b)
    det = aa * bb - ab * ab
    if det <= 0 or not math.isfinite(det):
        raise ValueError('degenerate differential triangle')
    result = []
    for dp in (_v(dpdx), _v(dpdy)):
        ap, bp = _dot(a, dp), _dot(b, dp)
        u, v = (bb * ap - ab * bp) / det, (aa * bp - ab * ap) / det
        result.append(tuple(u * uv1[c] + v * uv2[c] for c in range(2)))
    if not all(math.isfinite(x) for pair in result for x in pair):
        raise ValueError('nonfinite UV footprint')
    return tuple(result)


def specular_differential(ray, point, normal, dpdx, dpdy, *, normal_dx=(0, 0, 0), normal_dy=(0, 0, 0), eta_i=1, eta_t=1, reflection=False):
    """Fixed-branch R/T derivatives; no roughness-dependent lobe broadening.

    N faces the incident medium, dot(D,N)<0. At TIR/critical refraction there
    is no finite transmitted differential: the caller must handle that branch.
    """
    normal, point = _v(normal), _v(point)
    if abs(math.hypot(*normal) - 1) > 1e-8 or _dot(ray.direction, normal) > 0:
        raise ValueError('unit optical normal must face incoming ray')
    if not all(math.isfinite(x) and x > 0 for x in (eta_i, eta_t)):
        raise ValueError('positive finite IOR required')
    eta = eta_i / eta_t
    ci = -_dot(ray.direction, normal)
    if reflection:
        central = _add(ray.direction, _mul(normal, 2 * ci))
    else:
        ct2 = 1 - eta * eta * max(0, 1 - ci * ci)
        if ct2 <= 0:
            raise ValueError('critical/TIR transmission has no finite differential')
        ct = math.sqrt(ct2)
        central = _add(_mul(ray.direction, eta), _mul(normal, eta * ci - ct))
    derivatives = []
    for dd, dn in ((ray.direction_dx, _v(normal_dx)), (ray.direction_dy, _v(normal_dy))):
        dci = -_dot(dd, normal) - _dot(ray.direction, dn)
        if reflection:
            dv = _add(dd, _add(_mul(normal, 2 * dci), _mul(dn, 2 * ci)))
        else:
            coefficient = eta * dci - eta * eta * ci * dci / ct
            dv = _add(_mul(dd, eta), _add(_mul(normal, coefficient), _mul(dn, eta * ci - ct)))
        n, derivative = _normalized_derivative(central, dv)
        derivatives.append(derivative)
    return RayDifferential(point, n, _v(dpdx), _v(dpdy), derivatives[0], derivatives[1])


def footprint_axes(duvdx, duvdy, width, height, *, max_anisotropy=8):
    """Singular axes in texels; bounded taps preserve major-axis coverage.

    The minor axis is enlarged only when the requested anisotropy exceeds the
    explicit tap budget. LOD is in logical mip levels, not atlas image levels.
    """
    if type(max_anisotropy) is not int or max_anisotropy not in (1, 2, 4, 8, 16):
        raise ValueError('max anisotropy must be 1, 2, 4, 8 or 16')
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError('positive integer texture dimensions required')
    x, y = (duvdx[0] * width, duvdx[1] * height), (duvdy[0] * width, duvdy[1] * height)
    if not all(math.isfinite(v) for pair in (x, y) for v in pair):
        raise ValueError('nonfinite texture differential')
    scale = max(abs(v) for pair in (x, y) for v in pair)
    if scale == 0:
        return dict(major=0., minor=0., filtered_minor=1., lod=0., taps=1, axis_uv=(0., 0.))
    x, y = tuple(v / scale for v in x), tuple(v / scale for v in y)
    a, b, c = x[0] ** 2 + y[0] ** 2, x[0] * x[1] + y[0] * y[1], x[1] ** 2 + y[1] ** 2
    trace, gap = a + c, math.hypot(a - c, 2 * b)
    major = math.sqrt(max(0., (trace + gap) / 2)) * scale
    # det(J)^2 / lambda_max avoids cancellation in (trace-gap).
    minor = abs(x[0] * y[1] - x[1] * y[0]) * scale * scale / major
    filtered_minor = max(1., minor, major / max_anisotropy)
    taps = max(1, min(max_anisotropy, math.ceil(major / filtered_minor)))
    if b == 0:
        axis = (1., 0.) if a >= c else (0., 1.)
    else:
        eigen = ((trace + gap) / 2 - c, b)
        length = math.hypot(*eigen)
        axis = tuple(v / length for v in eigen)
    return dict(major=major, minor=minor, filtered_minor=filtered_minor,
                lod=max(0., math.log2(filtered_minor)), taps=taps,
                axis_uv=(axis[0] * major / width, axis[1] * major / height))
