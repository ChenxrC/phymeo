"""Linear, semantic mip pyramids for the explicit native footprint path.

Independent of image decoding and renderer state. NPOT levels integrate equal
UV-area boxes of the ORIGINAL texels; no power-of-two resizing or sRGB averaging.
A mip atlas gives every level its own periodic guards (including 1xN / NPOT),
so bilinear taps cannot leak into a neighbour level or another texture layer.
"""
from array import array
from dataclasses import dataclass
import math
from numbers import Real
import sys

from .texture_data import TextureData

_SRGB = tuple((i / 255 / 12.92 if i / 255 <= .04045 else ((i / 255 + .055) / 1.055) ** 2.4) for i in range(256))
_MAX_PIXELS = 2048 * 2048
_MAX_ATLAS_BYTES = 128 * 1024 * 1024
_MAX_RASTER_ATLAS_BYTES = 256 * 1024 * 1024


def _numpy():
    """Keep the scalar implementation available on minimal installations."""
    try:
        import numpy
    except ImportError:
        return None
    return numpy


@dataclass(frozen=True, slots=True)
class MipLevel:
    width: int
    height: int
    rgba32f: bytes

    def __post_init__(self):
        if (type(self.width) is not int or type(self.height) is not int
                or self.width < 1 or self.height < 1 or self.width * self.height > _MAX_PIXELS):
            raise ValueError('mip dimensions must be positive bounded integers')
        if not isinstance(self.rgba32f, bytes) or len(self.rgba32f) != self.width * self.height * 16:
            raise ValueError('mip requires tightly packed little-endian RGBA32F')
        np = _numpy()
        if np is None:
            finite = all(math.isfinite(v) for v in _floats(self.rgba32f))
        else:
            finite = np.isfinite(np.frombuffer(self.rgba32f, dtype='<f4')).all()
        if not finite:
            raise ValueError('mip contains nonfinite FP32 values')


@dataclass(frozen=True, slots=True)
class MipChain:
    semantic: str
    levels: tuple[MipLevel, ...]

    def __post_init__(self):
        if self.semantic not in ('linear_color_roughness4', 'normal_mean_second_moment',
                                 'linear_color_raw_roughness_field_v2', 'raw_normal_field_v2'):
            raise ValueError('unsupported mip semantic')
        if not isinstance(self.levels, tuple) or not self.levels:
            raise ValueError('mip levels must be a nonempty tuple')
        w, h = self.levels[0].width, self.levels[0].height
        for i, level in enumerate(self.levels):
            if not isinstance(level, MipLevel) or (level.width, level.height) != (w, h):
                raise ValueError('mip chain must follow max(1, floor(dimension / 2))')
            if (w, h) == (1, 1) and i != len(self.levels) - 1:
                raise ValueError('mip chain has levels beyond 1x1')
            w, h = max(1, w // 2), max(1, h // 2)
        if (self.levels[-1].width, self.levels[-1].height) != (1, 1):
            raise ValueError('mip chain must end at 1x1')


@dataclass(frozen=True, slots=True)
class MipAtlas:
    width: int
    height: int
    layers: int
    rgba32f: bytes
    # Each chain has (inner_x, inner_y, original_level_width, original_level_height).
    rectangles: tuple[tuple[tuple[int, int, int, int], ...], ...]
    semantic: str


def _floats(raw):
    values = array('f')
    values.frombytes(raw)
    if sys.byteorder != 'little':
        values.byteswap()
    return values


def _bytes(values):
    if sys.byteorder == 'little':
        return values.tobytes()
    result = array('f', values)
    result.byteswap()
    return result.tobytes()


def _integral_weights(source, target):
    """Integer overlap lengths; each row sums exactly to source.

    Source-cell width = target and target-cell width = source in the common
    integer coordinate system. This avoids NPOT boundary rounding/drift.
    """
    result = []
    for cell in range(target):
        lo, hi = cell * source, (cell + 1) * source
        first, last = lo // target, (hi - 1) // target
        result.append(tuple((j, min(hi, (j + 1) * target) - max(lo, j * target))
                            for j in range(first, last + 1)))
    return tuple(result)


def _area_level(base, source_w, source_h, width, height):
    xweights = _integral_weights(source_w, width)
    yweights = _integral_weights(source_h, height)
    # FP64 sums, one FP32 rounding per output. Filtering is directly from base;
    # repeated resampling of intermediate NPOT levels changes the kernel.
    horizontal = array('d', [0.0]) * (width * source_h * 4)
    for y in range(source_h):
        for x, weights in enumerate(xweights):
            dst = (y * width + x) * 4
            for channel in range(4):
                horizontal[dst + channel] = math.fsum(base[(y * source_w + sx) * 4 + channel] * overlap
                                                      for sx, overlap in weights) / source_w
    out = array('f', [0.0]) * (width * height * 4)
    for y, weights in enumerate(yweights):
        for x in range(width):
            dst = (y * width + x) * 4
            for channel in range(4):
                out[dst + channel] = math.fsum(horizontal[(sy * width + x) * 4 + channel] * overlap
                                               for sy, overlap in weights) / source_h
    return MipLevel(width, height, _bytes(out))


def _area_axis(np, values, axis, target):
    """Integrate over one axis using the same integer cell boundaries as _area_level."""
    source = values.shape[axis]
    if source == target:
        return values
    if source % target == 0:
        shape = values.shape[:axis] + (target, source // target) + values.shape[axis + 1:]
        return values.reshape(shape).mean(axis=axis + 1, dtype=np.float64)
    # NPOT cells may span fractional source texels. Sum only overlapping strips,
    # avoiding a dense source x target matrix and cancellation in prefix sums.
    strips = np.moveaxis(values, axis, 0)
    result = np.empty((target,) + strips.shape[1:], dtype=np.float64)
    for cell, weights in enumerate(_integral_weights(source, target)):
        first = weights[0][0]
        block = strips[first:first + len(weights)]
        lengths = np.asarray([length for _, length in weights], dtype=np.float64)
        result[cell] = np.einsum('i,i...->...', lengths, block) / source
    return np.moveaxis(result, 0, axis)


def validate_prefilter_sigma(value):
    """Gaussian width in source texels. Zero preserves the original level zero."""
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 4:
        raise ValueError("prefilter_sigma must be a finite number in [0, 4] texels")
    return float(value)


def _periodic_gaussian(base, width, height, sigma, np):
    """Filter linear moments independently, once per source, before atlas packing.

    Wrapping occurs on the original texture. Each normalized, separable pass
    preserves the mean of every channel, including E[r^4] and E[|n|^2].
    """
    radius = math.ceil(3 * sigma)
    offsets = range(-radius, radius + 1)
    distances = (i / sigma for i in offsets)
    weights = [math.exp(-.5 * d * d) for d in distances]
    norm = math.fsum(weights)
    weights = [w / norm for w in weights]
    if np is not None:
        image = np.asarray(base).reshape(height, width, 4)
        for axis in (1, 0):
            if image.shape[axis] == 1:
                continue
            padding = [(0, 0)] * 3
            padding[axis] = (radius, radius)
            padded = np.pad(image, padding, mode='wrap')
            windows = np.lib.stride_tricks.sliding_window_view(padded, len(weights), axis=axis)
            # Windows is a view. Accumulate in FP64 and store one FP32 image.
            np.einsum('...k,k->...', windows, weights, dtype=np.float64,
                      out=image, casting='unsafe')
        return image.ravel()
    for count, stride in ((width, 4), (height, 4 * width)):
        if count == 1:
            continue
        out = array('f', [0.0]) * len(base)
        for i in range(len(base)):
            position = (i // stride) % count
            origin = i - position * stride
            out[i] = math.fsum(w * base[origin + ((position + offset) % count) * stride]
                               for w, offset in zip(weights, offsets))
        base = out
    return base


def _chain(base, width, height, semantic, prefilter_sigma=0.0):
    if width > 2048 or height > 2048 or width * height > _MAX_PIXELS:
        raise ValueError('native footprint source exceeds 2048x2048; no resizing')
    np = _numpy()
    if prefilter_sigma:
        base = _periodic_gaussian(base, width, height, prefilter_sigma, np)
    levels = [MipLevel(width, height, _bytes(base))]
    if np is not None:
        original = np.frombuffer(levels[0].rgba32f, dtype='<f4').reshape(height, width, 4)
        source = original
    w, h = width, height
    while (w, h) != (1, 1):
        w, h = max(1, w // 2), max(1, h // 2)
        if np is None:
            levels.append(_area_level(base, width, height, w, h))
            continue
        # Aligned partitions can reuse the unrounded FP64 means. Any fractional
        # boundary must integrate the original level, including subsequent levels.
        if source.shape[1] % w or source.shape[0] % h:
            source = original
        reduced = _area_axis(np, _area_axis(np, source, 1, w), 0, h)
        levels.append(MipLevel(w, h, reduced.astype('<f4').tobytes()))
        source = reduced
    return MipChain(semantic, tuple(levels))


def color_mips(color: TextureData | None, roughness: TextureData | None = None, *,
               channel='g', prefilter_sigma=0.0) -> MipChain:
    """RGB = linear colour; A = fourth moment of linear roughness-map factor.

    Material r is separate: effective alpha squared = r**4 * filtered(A).
    A is NOT colour alpha, sRGB data, or a prematurely normalized roughness.
    Optional periodic prefilter_sigma is measured in source texels, before mip generation.
    """
    sigma = validate_prefilter_sigma(prefilter_sigma)
    if color is not None and not isinstance(color, TextureData):
        raise TypeError('color must be TextureData or None')
    if roughness is not None and not isinstance(roughness, TextureData):
        raise TypeError('roughness must be TextureData or None')
    if channel not in ('r', 'g', 'b'):
        raise ValueError('roughness channel must be r, g or b')
    image = color if color is not None else roughness
    if image is None:
        raise ValueError('at least one source map is required')
    if color is not None and roughness is not None and (color.width, color.height) != (roughness.width, roughness.height):
        raise ValueError('paired colour and roughness maps require identical dimensions')
    index = 'rgb'.index(channel)
    np = _numpy()
    if np is not None:
        base = np.ones((image.width * image.height, 4), dtype=np.float32)
        if color is not None:
            codes = np.frombuffer(color.rgb8, np.uint8).reshape(-1, 3)
            base[:, :3] = np.asarray(_SRGB, dtype=np.float32)[codes]
        if roughness is not None:
            codes = np.frombuffer(roughness.rgb8, np.uint8)[index::3]
            moment = np.asarray([(c / 255) ** 4 for c in range(256)], dtype=np.float32)
            base[:, 3] = moment[codes]
        return _chain(base.ravel(), image.width, image.height, 'linear_color_roughness4', sigma)
    base = array('f', [1.0]) * (image.width * image.height * 4)
    for pixel in range(image.width * image.height):
        if color is not None:
            for c in range(3):
                base[4 * pixel + c] = _SRGB[color.rgb8[3 * pixel + c]]
        if roughness is not None:
            base[4 * pixel + 3] = (roughness.rgb8[3 * pixel + index] / 255) ** 4
    return _chain(base, image.width, image.height, 'linear_color_roughness4', sigma)


def normal_mips(image: TextureData, *, prefilter_sigma=0.0) -> MipChain:
    """RGB = mean unit tangent normals; A = mean squared length (one).

    Normalizing happens AFTER filtering. Central variance is A-dot(RGB,RGB),
    never inferred from sRGB-encoded bytes. This is a distribution summary,
    not a claim that a single GGX lobe exactly represents arbitrary normal maps.
    Optional periodic prefilter_sigma is in source texels. Do not normalize the mean.
    """
    sigma = validate_prefilter_sigma(prefilter_sigma)
    if not isinstance(image, TextureData):
        raise TypeError('normal source must be TextureData')
    np = _numpy()
    if np is not None:
        base = np.ones((image.width * image.height, 4), dtype=np.float32)
        vectors = np.frombuffer(image.rgb8, np.uint8).reshape(-1, 3).astype(np.float64)
        vectors *= 2
        vectors /= 255
        vectors -= 1
        lengths = np.sqrt(np.einsum('ij,ij->i', vectors, vectors))
        np.divide(vectors, lengths[:, None], out=base[:, :3])
        return _chain(base.ravel(), image.width, image.height, 'normal_mean_second_moment', sigma)
    base = array('f', [1.0]) * (image.width * image.height * 4)
    for pixel in range(image.width * image.height):
        v = tuple(2 * image.rgb8[3 * pixel + c] / 255 - 1 for c in range(3))
        length = math.hypot(*v)
        for c in range(3):
            base[4 * pixel + c] = v[c] / length
    return _chain(base, image.width, image.height, 'normal_mean_second_moment', sigma)


def mip_atlas(chains, *, max_bytes=_MAX_ATLAS_BYTES) -> MipAtlas:
    """One array layer/chain, explicit mip rectangles with one periodic guard.

    The largest level is on the left, remaining levels in a right-hand strip.
    All mip levels are stored at VkImage mip0; selection/trilinear interpolation
    is explicit. This preserves independent NPOT sizes and repeat seams.
    """
    chains = tuple(chains)
    if not chains or len(chains) > 64 or not all(isinstance(c, MipChain) for c in chains):
        raise ValueError('atlas requires 1..64 semantic mip chains')
    semantic = chains[0].semantic
    limit = (_MAX_RASTER_ATLAS_BYTES if semantic in ('linear_color_roughness4', 'normal_mean_second_moment')
             else _MAX_ATLAS_BYTES)
    if type(max_bytes) is not int or not 0 < max_bytes <= limit:
        raise ValueError(f'atlas byte limit must be 1..{limit // (1024 * 1024)} MiB')
    if any(c.semantic != semantic for c in chains):
        raise ValueError('atlas layers must have the same channel semantics')
    rectangles = []
    width = height = 0
    for chain in chains:
        first = chain.levels[0]
        row = [(1, 1, first.width, first.height)]
        right = first.width + 2
        y = 0
        for level in chain.levels[1:]:
            row.append((right + 1, y + 1, level.width, level.height))
            y += level.height + 2
        layer_w = right + max((l.width + 2 for l in chain.levels[1:]), default=0)
        width, height = max(width, layer_w), max(height, first.height + 2, y)
        rectangles.append(tuple(row))
    size = width * height * len(chains) * 16
    if size > max_bytes:
        raise ValueError(f'filtered mip atlas exceeds {max_bytes} bytes; no resizing')
    pixels = bytearray(size)
    np = _numpy()
    if np is not None:
        atlas = np.frombuffer(pixels, dtype='<f4').reshape(len(chains), height, width, 4)
    for layer, (chain, rects) in enumerate(zip(chains, rectangles, strict=True)):
        for level, (x0, y0, w, h) in zip(chain.levels, rects, strict=True):
            if np is not None:
                tile = atlas[layer, y0-1:y0+h+1, x0-1:x0+w+1]
                tile[1:-1, 1:-1] = np.frombuffer(level.rgba32f, dtype='<f4').reshape(h, w, 4)
                tile[1:-1, 0] = tile[1:-1, -2]
                tile[1:-1, -1] = tile[1:-1, 1]
                tile[0] = tile[-2]
                tile[-1] = tile[1]
                continue
            for y in range(-1, h + 1):
                for x in range(-1, w + 1):
                    source = (((y % h) * w) + x % w) * 16
                    target = (((layer * height + y0 + y) * width) + x0 + x) * 16
                    pixels[target:target + 16] = level.rgba32f[source:source + 16]
    return MipAtlas(width, height, len(chains), bytes(pixels), tuple(rectangles), semantic)


# Field-v2 deliberately has a different upload/shader semantic ABI. Its L0
# represents glTF's continuous bilinear field, never interpolated moments.
_GL3 = ((.1127016653792583, 5/18), (.5, 4/9), (.8872983346207417, 5/18))


def _field_parts(lo, hi):
    first = math.floor(lo - .5) + 1
    cuts = [lo] + [j + .5 for j in range(first, math.ceil(hi - .5)) if lo < j + .5 < hi] + [hi]
    return zip(cuts, cuts[1:])


def _bilinear_scalar(values, width, height, x, y):
    x -= .5; y -= .5
    ix, iy = math.floor(x), math.floor(y)
    tx, ty = x - ix, y - iy
    a = values[(iy % height)*width + ix % width]
    b = values[(iy % height)*width + (ix+1) % width]
    c = values[((iy+1) % height)*width + ix % width]
    d = values[((iy+1) % height)*width + (ix+1) % width]
    return (1-ty)*((1-tx)*a+tx*b) + ty*((1-tx)*c+tx*d)


def _roughness_cell_moment(values, width, height, x0, x1, y0, y1):
    """Integral of the actual bilinear r field's fourth parameter moment.

    Split at L0 texel centres (the bilinear polynomial's knots). Gauss3x3 is
    exact in real arithmetic on each patch: bilinear r**4 has degree4 in each
    coordinate. This is an alpha-squared parameter moment, not GGX variance.
    """
    terms = []
    for ya, yb in _field_parts(y0, y1):
        for xa, xb in _field_parts(x0, x1):
            total = math.fsum(wx*wy*_bilinear_scalar(values,width,height,
                xa+qx*(xb-xa), ya+qy*(yb-ya))**4
                for qx, wx in _GL3 for qy, wy in _GL3)
            terms.append(total*(xb-xa)*(yb-ya))
    return math.fsum(terms)/((x1-x0)*(y1-y0))


def field_color_mips(color: TextureData | None, roughness: TextureData | None = None, *, channel='g') -> MipChain:
    """Field-v2 RGB linear colour, L0 A raw r, coarser A bilinear-field E[r**4].

    L0 is reconstructed first and then exponentiated by a consumer if needed.
    Coarse moments can guide sampling; complete nonlinear BRDF integration
    must still evaluate the joint original colour/normal/roughness field.
    """
    original = color_mips(color, roughness, channel=channel)
    # With no authored roughness map the roughness channel is one in both
    # schemas: raw r at L0 and E[r**4] at coarse levels. Reuse immutable
    # levels instead of integrating the same constant on every patch.
    if roughness is None:
        return MipChain('linear_color_raw_roughness_field_v2', original.levels)
    first = original.levels[0]; base = _floats(first.rgba32f)
    for pixel in range(first.width*first.height):
        base[4*pixel+3] = roughness.rgb8[3*pixel+'rgb'.index(channel)]/255 if roughness is not None else 1.0
    levels = [MipLevel(first.width,first.height,_bytes(base))]
    scalar = tuple(base[i] for i in range(3,len(base),4))
    for old in original.levels[1:]:
        out = _floats(old.rgba32f)
        for y in range(old.height):
            for x in range(old.width):
                out[4*(y*old.width+x)+3] = _roughness_cell_moment(scalar,first.width,first.height,
                    x*first.width/old.width,(x+1)*first.width/old.width,
                    y*first.height/old.height,(y+1)*first.height/old.height)
        levels.append(MipLevel(old.width,old.height,_bytes(out)))
    return MipChain('linear_color_raw_roughness_field_v2',tuple(levels))


def field_normal_mips(image: TextureData) -> MipChain:
    """Field-v2: retain raw linear decoded normals, normalize AFTER L0 sampling.

    Coarse RGB is a raw-vector area summary and A=1 is reserved; it is NOT the
    mean unit-normal field or a variance estimator. Radiance uses cell-centred
    BRDF quadrature of normalized bilinear L0, not a normalized coarse moment.
    """
    if not isinstance(image,TextureData):
        raise TypeError('normal source must be TextureData')
    base = array('f',[1.0])*(image.width*image.height*4)
    for pixel in range(image.width*image.height):
        for channel in range(3):
            base[4*pixel+channel] = 2*image.rgb8[3*pixel+channel]/255-1
    return _chain(base,image.width,image.height,'raw_normal_field_v2')
