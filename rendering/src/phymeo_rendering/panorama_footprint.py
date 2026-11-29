"""Source-preserving ordinary equirectangular footprint resources.

Mip zero is the decoded, strength-applied FP32 source, with no cube conversion
or yaw resampling. Each coarser texel averages the ORIGINAL continuous bilinear
field over its complete UV box, periodic in U and clamped in V. In particular,
NPOT levels cover the whole original domain; they are not repeated 2x2 means.

These are radiance/UV averages, not solid-angle or exact camera-pixel integrals.
At a longitude/pole chart singularity a consumer can use the 1x1 UV average as a
declared conservative filtering policy; it must not call that a sphere average.
This CPU provider neither decides LOD nor changes ray/visibility budgets.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from numbers import Real

from .environment import RadianceEnvironment, load_environment

_MAX_BYTES = 128 * 1024 * 1024


def _level_sizes(width, height):
    if (type(width) is not int or type(height) is not int or
            not 2 <= height <= 1024 or width != 2 * height):
        raise ValueError('panorama dimensions must be 2:1, from 4x2 to 2048x1024')
    return tuple((max(1, width >> level), max(1, height >> level))
                 for level in range(width.bit_length()))


@dataclass(frozen=True, slots=True)
class PanoramaEnvironmentData:
    width: int
    height: int
    mip_levels: int
    rgba_f32le: bytes
    yaw_degrees: float
    provenance: str | dict

    def __post_init__(self):
        import numpy as np

        sizes = _level_sizes(self.width, self.height)
        expected = sum(w * h * 16 for w, h in sizes)
        if type(self.mip_levels) is not int or self.mip_levels != len(sizes):
            raise ValueError('panorama requires the complete floor-div2 mip chain')
        if (not isinstance(self.rgba_f32le, bytes) or len(self.rgba_f32le) != expected
                or expected > _MAX_BYTES):
            raise ValueError('panorama RGBA32F byte length/capacity mismatch')
        if (isinstance(self.yaw_degrees, bool) or not isinstance(self.yaw_degrees, Real)
                or not math.isfinite(self.yaw_degrees)):
            raise ValueError('panorama yaw must be finite degrees')
        values = np.frombuffer(self.rgba_f32le, dtype='<f4').reshape(-1, 4)
        if (not np.isfinite(values).all() or not np.all(values[:, 3] == 1.)
                or np.any(values[:, :3] < 0.) or np.any(values[:, :3] > 100.)):
            raise ValueError('panorama needs finite RGB [0,100] and alpha 1')
        if isinstance(self.provenance, dict):
            object.__setattr__(self, 'provenance', json.dumps(self.provenance, allow_nan=False))
        try:
            provenance = json.loads(self.provenance)
        except (TypeError, ValueError) as error:
            raise ValueError('panorama provenance must be a JSON object') from error
        if not isinstance(provenance, dict):
            raise ValueError('panorama provenance must be a JSON object')

    @property
    def diagnostics(self):
        return json.loads(self.provenance)


def _tent_primitive(x):
    if x <= -1.:
        return 0.
    if x <= 0.:
        return .5 * (x + 1.) ** 2
    if x < 1.:
        return 1. - .5 * (1. - x) ** 2
    return 1.


def _box_weights(source_size, destination_size, *, periodic):
    """Sparse integrals of source-center tents, in original texel coordinates.

    There are O(source_size + destination_size) nonzeros. Boundary repeats are
    folded to their original texel, preserving clamped or periodic extensions.
    Local sums avoid subtracting large cumulative integrals of HDR values.
    """
    import numpy as np

    result = []
    for destination in range(destination_size):
        lo = destination * source_size / destination_size - .5
        hi = (destination + 1) * source_size / destination_size - .5
        groups = {}
        for source in range(math.floor(lo), math.ceil(hi) + 1):
            weight = (_tent_primitive(hi - source) - _tent_primitive(lo - source)) / (hi - lo)
            if not math.isfinite(weight) or weight < 0.:
                raise ArithmeticError('nonfinite or negative panorama integration weight')
            if weight == 0.:
                continue
            index = source % source_size if periodic else min(max(source, 0), source_size - 1)
            groups.setdefault(index, []).append(weight)
        indices = np.fromiter(groups, dtype=np.int64)
        weights = np.array([math.fsum(parts) for parts in groups.values()], dtype=np.float64)
        if abs(math.fsum(weights) - 1.) > 1e-12:
            raise ArithmeticError('panorama UV integration does not cover the full texel box')
        result.append((indices, weights))
    return result


def _box_axis(values, destination_size, *, axis, periodic):
    import numpy as np

    original = np.moveaxis(values, axis, 0)
    result = np.empty((destination_size,) + original.shape[1:], dtype=np.float64)
    for destination, (indices, weights) in enumerate(
            _box_weights(original.shape[0], destination_size, periodic=periodic)):
        result[destination] = np.einsum('i,i...->...', weights, original[indices], optimize=False)
    return np.moveaxis(result, 0, axis)


def panorama_environment_mips(environment: RadianceEnvironment) -> PanoramaEnvironmentData:
    """Prepare source-preserving 2D RGBA32F mips for ordinary ray footprints.

    Strength is already applied exactly once by ``load_environment``. Yaw is
    metadata only: consumers subtract it during longitude mapping exactly once.
    Every coarse level integrates mip0 directly with FP64 arithmetic and rounds
    once to FP32. Alpha is one at every texel. No angular cosine weighting is
    applied to a radiance lookup, and no native/GGX cube is consulted.
    """
    import numpy as np

    if not isinstance(environment, RadianceEnvironment):
        raise TypeError('panorama mips require RadianceEnvironment')
    pixels = load_environment(environment)
    if (not isinstance(pixels, np.ndarray) or pixels.ndim != 3 or pixels.shape[2] != 3
            or pixels.dtype.kind != 'f' or pixels.dtype.itemsize != 4):
        raise ValueError('decoded panorama must contain FP32 RGB texels')
    height, width = pixels.shape[:2]
    sizes = _level_sizes(width, height)
    expected = sum(w * h * 16 for w, h in sizes)
    if expected > _MAX_BYTES:
        raise ValueError('panorama exceeds 128 MiB RGBA mip capacity')
    if not np.isfinite(pixels).all() or np.any(pixels < 0.) or np.any(pixels > 100.):
        raise ValueError('decoded panorama needs finite RGB [0,100]')
    rgba = np.ones((height, width, 4), dtype='<f4')
    rgba[..., :3] = pixels
    base_bytes = rgba.tobytes()
    output = bytearray(base_bytes)
    original = pixels.astype(np.float64)
    for w, h in sizes[1:]:
        horizontal = _box_axis(original, w, axis=1, periodic=True)
        coarse = _box_axis(horizontal, h, axis=0, periodic=False)
        rgba = np.ones((h, w, 4), dtype='<f4')
        rgba[..., :3] = coarse
        output.extend(rgba.tobytes())
    if len(output) != expected:
        raise AssertionError('panorama mip byte layout mismatch')
    source_bytes = pixels.astype('<f4', copy=False).tobytes()
    provenance = dict(
        source_sha256=environment.sha256,
        source_rgb_sha256=sha256(source_bytes).hexdigest(),
        source_rgb_bytes=len(source_bytes),
        input_size=[width, height],
        level_sizes=[list(size) for size in sizes],
        mip0_sha256=sha256(base_bytes).hexdigest(),
        rgba_sha256=sha256(output).hexdigest(),
        rgba_bytes=len(output),
        strength=float(environment.strength),
        strength_applied_once=True,
        yaw_degrees=float(environment.yaw_degrees),
        yaw_baked=False,
        layout='level-major 2D top-row-first RGBA32F LE; complete floor-div2 chain',
        axes='u=atan2(world.y,world.x)/(2*pi)+0.5-yaw/360; v=acos(world.z/length(world))/(pi)',
        source_field='original decoded FP32 RGB centers; bilinear with periodic U and clamp V',
        mip0='bitwise-preserved decoded strength-applied FP32 RGB with alpha 1',
        filtering='each coarse texel is the original continuous bilinear field UV-box average; sparse separable analytic tent integration, FP64 arithmetic, one FP32 rounding',
        npot='each floor-div2 level covers the complete original normalized UV domain',
        distinction='ordinary radiance/UV filtering, not solid-angle projection or material GGX convolution',
        limitations='coarse texture bilinear/trilinear reconstruction is a filtering approximation, not exact camera-pixel integration; 1x1 UV-average fallback at a pole is not a spherical average')
    return PanoramaEnvironmentData(width, height, len(sizes), bytes(output),
                                   float(environment.yaw_degrees), provenance)
