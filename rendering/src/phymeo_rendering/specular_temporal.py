"""Offline motion-compensated filtering of an additive scene-linear glossy pass.

Install the "temporal" extra. Coordinates refer to pixel centers in top-left row
order. Process each shot in one common exposure/color space, before tone mapping.
Inputs are borrowed arrays; keep them unchanged for the lifetime of their frame.
"""
from dataclasses import dataclass
from functools import cached_property
from math import isfinite

import cv2
import numpy as np


def _array(value, shape, name):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a real array of shape {shape}")
    return np.ascontiguousarray(a, dtype=np.float32)


@dataclass(frozen=True, eq=False)
class SpecularFrame:
    """Co-registered beauty and its additive specular contribution, both HDR RGB.

    Depth is positive camera depth or distance in consistent units; misses may
    use zero, inf or NaN. Normals use the same world axes across frames; a zero
    normal marks a miss. Roughness is perceptual roughness in [0,1]. Optional
    integer surface/material IDs must be stable across the shot. Shot IDs mark
    cuts. All guides correspond to the primary surface under the specular pass.
    """

    beauty: object
    specular: object
    depth: object
    normal: object
    roughness: object
    material_id: object = None
    shot: object = None

    def __post_init__(self):
        shape = np.shape(self.beauty)
        if len(shape) != 3 or shape[2] != 3 or min(shape[:2]) < 1 or max(shape[:2]) >= 32767:
            raise ValueError("expected an RGB image with positive dimensions below 32767 pixels")
        for name, dims in (("beauty", shape), ("specular", shape), ("depth", shape[:2]),
                           ("normal", shape), ("roughness", shape[:2])):
            a = _array(getattr(self, name), dims, name)
            if name != "depth" and not np.isfinite(a).all():
                raise ValueError(f"{name} must be finite")
            if name == "roughness" and ((a < 0).any() or (a > 1).any()):
                raise ValueError("roughness must lie in [0,1]")
            if name == "normal":
                a = a / np.maximum(np.linalg.norm(a, axis=2, keepdims=True), 1e-8)
            object.__setattr__(self, name, a)
        if self.material_id is not None:
            ids = np.asarray(self.material_id)
            if ids.shape != shape[:2] or ids.dtype.kind not in "iu":
                raise ValueError("material_id must be an integer HxW array")
            object.__setattr__(self, "material_id", ids)

    @cached_property
    def _base(self):
        return cv2.GaussianBlur(self.specular, (0, 0), 2.2)

    @cached_property
    def _luma(self):
        return np.maximum(self._base @ np.float32([.2126, .7152, .0722]), 0)

    def _match(self, other, sl, xy, sampled_base):
        return _confidence(self._base[sl], sampled_base)


class RawDirectFrame(SpecularFrame):
    """Primary geometry and raw additive direct specular radiance.

    Use the same raw radiance array for beauty and specular in this guide frame.
    Spatially averaged raw light drives correspondence; only the unfiltered
    radiance is accumulated. No denoised image is used to estimate motion.
    """

    @cached_property
    def _base(self):
        return cv2.GaussianBlur(self.specular, (0, 0), 3.)

    @cached_property
    def _local_error(self):
        # Spatial estimate of the standard error of the local Gaussian mean.
        # Compute squared residuals in float64 to keep finite HDR input finite.
        residual = np.abs(self.specular.astype(np.float64) - self._base).max(axis=2)
        variance = cv2.GaussianBlur(residual**2, (0, 0), 3.)
        return np.sqrt(variance / (4*np.pi*3.**2)).astype(np.float32)

    def _match(self, other, sl, xy, sampled_base):
        current = self._base[sl]
        error = np.abs(current-sampled_base).max(axis=2)
        signal = np.maximum(np.abs(current).max(axis=2), np.abs(sampled_base).max(axis=2))
        sigma = np.hypot(self._local_error[sl], _sample(other._local_error, xy))
        # Permit independently sampled noise, reject incompatible lighting even
        # when a very noisy patch would suggest unbounded reuse.
        scale = .15*signal + np.minimum(2*sigma, .23*signal) + 1e-8
        ratio = error / scale
        return np.where(ratio < 3., np.exp(-.5*ratio**2), 0.)

    @cached_property
    def _footprint_support(self):
        # A projected mean straddling a primary-surface edge cannot safely
        # supply a gain. Fade to identity within two Gaussian sigmas.
        z = self.depth
        interior = np.isfinite(z) & (z > 0)
        for dy, dx in ((1, 0), (0, 1)):
            a = (slice(None, -1) if dy else slice(None), slice(None, -1) if dx else slice(None))
            b = (slice(1, None) if dy else slice(None), slice(1, None) if dx else slice(None))
            with np.errstate(invalid="ignore"):
                same = (np.abs(z[a]-z[b]) <= .035*np.minimum(z[a], z[b]))
            same &= (self.normal[a]*self.normal[b]).sum(axis=2) > .866
            same &= np.abs(self.roughness[a]-self.roughness[b]) <= .12
            if self.material_id is not None:
                same &= self.material_id[a] == self.material_id[b]
            interior[a] &= same
            interior[b] &= same
        distance = cv2.distanceTransform(interior.astype(np.uint8), cv2.DIST_L2, 3)
        return np.minimum(distance/4., 1.)


@dataclass(frozen=True, eq=False)
class SpecularNeighbor:
    """An adjacent frame with (current -> neighbor) XY displacement in pixels.

    Positive dx points right, positive dy down. Surface motion must include both
    object and camera motion. Invalid/nonfinite vectors reject history. Optional
    reflection_motion describes the movement of reflected radiance, independently
    of surface motion. reverse_motion is the neighbor -> current surface field.
    An optional projected_depth gives the primary point's expected depth in the
    neighboring camera (same depth convention as that frame's depth pass).
    """

    frame: SpecularFrame
    motion: object
    reflection_motion: object = None
    reverse_motion: object = None
    projected_depth: object = None


@dataclass(frozen=True, eq=False)
class SpecularResult:
    beauty: object
    specular: object
    history_weight: object


def _positions(grid, vectors, w, h):
    xy = grid + vectors
    valid = ((xy[..., 0] >= 0) & (xy[..., 0] <= w-1) &
             (xy[..., 1] >= 0) & (xy[..., 1] <= h-1))
    # Sanitize rejected coordinates before conversion to integer taps.
    return np.where(valid[..., None], xy, 0).astype(np.float32), valid


def _sample(image, xy):
    return cv2.remap(image, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _visible(cur, other, sl, xy, valid, expected_z):
    """Reject mixed-edge footprints before fetching bilinearly filtered radiance."""
    ix = xy[..., 0].astype(np.int32)
    iy = xy[..., 1].astype(np.int32)
    fx, fy = xy[..., 0] - ix, xy[..., 1] - iy
    depth = expected_z[sl]
    ok = valid & np.isfinite(depth) & (depth > 0) & np.isfinite(cur.depth[sl]) & (cur.depth[sl] > 0)
    tolerance = np.maximum(1e-5, .035 * depth)
    with np.errstate(invalid="ignore"):
        for dy, wy in ((0, 1-fy), (1, fy)):
            yp = np.minimum(iy + dy, other.depth.shape[0]-1)
            for dx, wx in ((0, 1-fx), (1, fx)):
                xp = np.minimum(ix + dx, other.depth.shape[1]-1)
                z = other.depth[yp, xp]
                accept = ((z > 0) & np.isfinite(z) & (np.abs(z-depth) <= tolerance)
                          & ((cur.normal[sl] * other.normal[yp, xp]).sum(axis=2) > .866)
                          & (np.abs(cur.roughness[sl] - other.roughness[yp, xp]) <= .12))
                if cur.material_id is not None:
                    accept &= cur.material_id[sl] == other.material_id[yp, xp]
                ok &= accept | (wx * wy <= 1e-6)
    return ok


def _estimate_flow(cur, other):
    h, w = cur.depth.shape
    if min(h, w) < 40:
        return None, None
    # Match radiance with a shared exposure. The two input images must have the
    # same mapping for both forward and reverse consistency checks.
    exposure = max(.0001, np.percentile(cur._luma[::8, ::8], 98),
                   np.percentile(other._luma[::8, ::8], 98))
    size = (max(40, w//2), max(40, h//2))

    def guide(frame):
        small = cv2.resize(frame._luma, size, interpolation=cv2.INTER_AREA)
        return np.rint(255 * small / (small + .2 * exposure)).astype(np.uint8)

    a, b = guide(cur), guide(other)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    dis.setFinestScale(0)

    def field(first, second):
        flow = cv2.resize(dis.calc(first, second, None), (w, h))
        flow *= np.float32([w/size[0], h/size[1]])
        return flow

    return field(a, b), field(b, a)


def _confidence(a, b):
    # Per-channel agreement of the low-frequency radiance. Limit reuse across
    # lighting changes while allowing finite-sampling disagreement in the detail.
    delta = np.max(np.abs(a-b), axis=2)
    scale = np.maximum(np.abs(a).max(axis=2), np.abs(b).max(axis=2))
    relative = delta / np.maximum(scale, 1e-7)
    return np.exp(-.5 * (relative/.22)**2)


def denoise_specular(current, neighbors, *, strength=1., estimate_reflection_motion=True):
    """Filter only reflected HDR radiance, recomposing before display conversion.

    Pass adjacent original frames (typically previous and next) without recursion.
    The caller groups cuts by shot ID or omits neighbors across cuts. Depth,
    normal, roughness and optional ID/round-trip motion guard against
    disocclusion. For glossy motion, measured reflection displacement can be
    supplied, or estimated from HDR radiance and checked in both directions.
    Where the surface tracks the shading better, surface reprojection wins.

    history_weight is the effective fractional weight of valid neighbor samples.
    Output RGB can exceed one. Alpha and non-radiance channels are caller-owned.
    """
    result, weight = _accumulate(current, neighbors, strength, estimate_reflection_motion,
                                 preserve_current_lobe=True)
    return SpecularResult(current.beauty + (result-current.specular), result, weight)


def _accumulate(current, neighbors, strength, estimate_reflection_motion, *, preserve_current_lobe, values=None):
    if not isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("strength must be between zero and one")
    h, w = current.depth.shape
    vector_shape = (h, w, 2)
    def signal(frame):
        if values is None:
            return frame.specular
        value = _array(values[frame], frame.specular.shape, "radiance")
        if not np.isfinite(value).all():
            raise ValueError("radiance must be finite")
        return value

    current_signal = signal(current)
    correction = np.zeros_like(current_signal)
    nonnegative = current_signal >= 0
    weight_sum = np.zeros((h, w), dtype=np.float32)
    for record in neighbors:
        other = record.frame
        if current.shot != other.shot or strength == 0:
            continue
        if other.depth.shape != (h, w) or (current.material_id is None) != (other.material_id is None):
            raise ValueError("neighbor dimensions and presence of material IDs must match")
        other_signal = signal(other)
        motion = _array(record.motion, vector_shape, "motion")
        reverse = None if record.reverse_motion is None else _array(record.reverse_motion, vector_shape, "reverse_motion")
        expected_z = current.depth if record.projected_depth is None else _array(record.projected_depth, (h,w), "projected_depth")
        reflection = reflection_back = None
        if record.reflection_motion is not None:
            reflection = _array(record.reflection_motion, vector_shape, "reflection_motion")
        elif estimate_reflection_motion:
            reflection, reflection_back = _estimate_flow(current, other)
        for row in range(0, h, 96):
            sl = slice(row, min(h, row+96))
            yy, xx = np.mgrid[sl, :w]
            grid = np.stack((xx, yy), axis=-1).astype(np.float32)
            surface, in_frame = _positions(grid, motion[sl], w, h)
            visible = _visible(current, other, sl, surface, in_frame, expected_z)
            if reverse is not None:
                roundtrip = motion[sl] + _sample(reverse, surface)
                visible &= np.linalg.norm(roundtrip, axis=2) <= 1.25
            if not visible.any():
                continue
            chosen = surface
            base = _sample(other._base, surface)
            confidence = current._match(other, sl, surface, base)
            if reflection is not None:
                reflected, valid = _positions(grid, reflection[sl], w, h)
                candidate = _sample(other._base, reflected)
                score = current._match(other, sl, reflected, candidate)
                valid = _visible(current, other, sl, reflected, valid & visible, expected_z)
                if reflection_back is not None:
                    roundtrip = reflection[sl] + _sample(reflection_back, reflected)
                    valid &= np.linalg.norm(roundtrip, axis=2) <= 1.25
                better = score >= confidence if record.reflection_motion is not None else score > confidence
                use = valid & better
                chosen = np.where(use[..., None], reflected, surface)
                base = np.where(use[..., None], candidate, base)
                confidence = np.where(use, score, confidence)
            weight = strength * confidence * visible
            raw = _sample(other_signal, chosen)
            nonnegative[sl] &= (raw >= 0) | (weight[..., None] == 0)
            # Retain most of the current wide lobe so a moving illumination
            # gradient does not acquire a long tail. Accumulate aligned detail.
            delta = raw - current_signal[sl]
            if preserve_current_lobe:
                delta += .75*(current._base[sl] - base)
            correction[sl] += weight[..., None] * delta
            weight_sum[sl] += weight
    correction /= 1 + weight_sum[..., None]
    # Nonnegative radiance stays nonnegative. Signed working RGB is permitted
    # and does not get unconditionally clamped to the display gamut.
    result = current_signal + correction
    np.maximum(result, 0., out=result, where=nonnegative)
    return result, weight_sum/(1+weight_sum)


@dataclass(frozen=True, eq=False)
class RawSpecularFrame:
    """A same-sample raw direct/indirect reflection split and spatial OIDN guides.

    direct is a RawDirectFrame; neighbors point to each other frame's direct.
    residual is the current frame's already spatially filtered non-specular
    radiance. All RGB is scene-linear; albedo and normal are the renderer's
    denoising guides, which can differ from primary-hit reprojection guides.
    """
    direct: RawDirectFrame
    indirect: object
    residual: object
    albedo: object
    denoising_normal: object

    def __post_init__(self):
        if not isinstance(self.direct, RawDirectFrame):
            raise TypeError("direct must contain raw radiance and primary geometry in a RawDirectFrame")
        for name in ("indirect", "residual", "albedo", "denoising_normal"):
            image = _array(getattr(self, name), self.direct.specular.shape, name)
            if not np.isfinite(image).all():
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, image)
        if (self.direct.specular < 0).any() or (self.indirect < 0).any():
            raise ValueError("OIDN requires nonnegative raw specular radiance")


def denoise_raw_specular(current, neighbors, *, denoiser, strength=1., estimate_reflection_motion=True):
    """Accumulate raw direct light across a shot, then spatially filter total specular once.

    Supply an open OIDNDenoiser shared across a shot. A singleton/cut or
    strength=0 uses exactly the same spatial filter with the current raw data.
    No current-frame indirect contribution or residual is transported in time.
    """
    if strength == 0:
        direct = current.direct.specular
        weight = np.zeros(current.direct.depth.shape, dtype=np.float32)
    else:
        direct, weight = accumulate_raw_direct(current.direct, neighbors, strength=strength,
                                              estimate_reflection_motion=estimate_reflection_motion)
    raw = direct + current.indirect
    # Cycles' denoising albedo can contain environment/emissive values >1.
    # Bound only OIDN's auxiliary input; preserve physical HDR light and residual.
    filtered = denoiser.denoise(raw, albedo=np.clip(current.albedo, 0., 1.),
                                normal=np.clip(current.denoising_normal, -1., 1.),
                                prefilter_aux=True).rgb
    miss = ~np.isfinite(current.direct.depth) | (current.direct.depth <= 0)
    filtered[miss & (raw == 0).all(axis=2)] = 0
    return SpecularResult(current.residual + filtered, filtered, weight)


def accumulate_raw_direct(current, neighbors, *, strength=1., estimate_reflection_motion=True, values=None):
    """Transfer aligned local mean radiance to the current raw sampling footprint.

    current and each SpecularNeighbor.frame must be RawDirectFrame instances.
    Optional values maps each frame object to alternate, co-registered RGB;
    correspondence and weights still use the original raw direct measurements.
    Only the low-frequency luminance correction is transferred. Applying it as
    one bounded gain retains sparse zero samples, RGB hue and the original
    high-frequency noise pattern seen by OIDN. The returned weights account
    for the support lost next to primary-surface discontinuities.
    """
    if not isinstance(current, RawDirectFrame):
        raise TypeError("current must be a RawDirectFrame")
    estimate, weight = _accumulate(current, neighbors, strength, estimate_reflection_motion,
                                   preserve_current_lobe=False, values=values)
    raw = current.specular if values is None else _array(values[current], current.specular.shape, "radiance")
    if not weight.any():
        return raw.copy(), weight
    luma = np.float32([.2126, .7152, .0722])
    local = cv2.GaussianBlur(raw @ luma, (0, 0), 2.)
    aligned = cv2.GaussianBlur(estimate @ luma, (0, 0), 2.)
    floor = np.maximum(.08*local, 1e-5)
    gain = np.clip((aligned+floor)/(local+floor), .5, 2.)
    support = current._footprint_support * (weight > 0)
    return raw * (1.+support*(gain-1.))[..., None], weight*support
