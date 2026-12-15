"""Causal temporal antialiasing for independently shaded, jittered HDR frames.

Install the temporal extra. Process one shot in one exposure space at a time,
after isolating/denoising noisy lobes and before display conversion.
"""
from dataclasses import dataclass, replace
from numbers import Integral, Real

import cv2
import numpy as np

from .cameras import Camera
from .specular_temporal import SpecularFrame, _array, _confidence, _positions, _sample, _visible


# Visit every eighth-pixel stratum once along both axes. Exact zero mean.
_OFFSETS = ((-7, -1), (1, -7), (5, 3), (-3, 5), (-5, -5), (3, -3), (7, 7), (-1, 1))


def jitter_offset(index):
    """Principal point displacement (dx, dy) in output pixels, period eight."""
    if isinstance(index, bool) or not isinstance(index, Integral) or index < 0:
        raise ValueError("index must be a nonnegative integer")
    dx, dy = _OFFSETS[int(index) % len(_OFFSETS)]
    return dx / 16., dy / 16.


def jitter_camera(camera, index):
    """Offset the projection, leaving the pose, focus and source frame intact."""
    if not isinstance(camera, Camera):
        raise TypeError("camera must be a Camera")
    dx, dy = jitter_offset(index)
    return replace(camera, cx_px=camera.cx_px + dx, cy_px=camera.cy_px + dy)


@dataclass(frozen=True, eq=False)
class TemporalHistory:
    """Caller-owned state for one shot. Pass unchanged into the next resolve."""
    frame: SpecularFrame
    samples: np.ndarray
    jitter: tuple


def _prepare(rgb, instance_id, depth, normals, shot, jitter):
    shape = np.shape(rgb)
    if (len(shape) != 3 or shape[2] != 3 or min(shape[:2]) < 1 or max(shape[:2]) >= 32767
            or np.asarray(rgb).dtype.kind != "f"):
        raise ValueError("rgb must be floating-point HxWx3 with positive dimensions below 32767")
    image = _array(rgb, shape, "rgb")
    if not np.isfinite(image).all() or (image < 0).any():
        raise ValueError("rgb must be finite nonnegative scene-linear RGB")
    ids = np.asarray(instance_id)
    if ids.shape != shape[:2] or ids.dtype.kind not in "iu" or (ids < 0).any():
        raise ValueError("instance_id must be nonnegative HxW integers")
    z = _array(depth, shape[:2], "forward_depth").copy()
    z[ids == 0] = np.inf
    if normals is None:
        normals = np.broadcast_to(np.float32([0, 0, 1]), shape)
    if any(jitter):
        # An increased principal coordinate displaces the image right/down.
        # Gather there to reconstruct the current nominal pixel center.
        image = cv2.warpAffine(image, np.float32([[1, 0, jitter[0]], [0, 1, jitter[1]]]),
                               (shape[1], shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)
    # Offsets are strictly subpixel. Nearest guides stay at the original integer
    # index, so an interpolated depth or ID never defines a phantom surface.
    return SpecularFrame(image, image, z, normals, np.zeros(shape[:2], np.float32), ids.copy(), shot)


def _clip_fraction(padded, inner, previous):
    """Intersect the segment toward history with a local RGB envelope.

    One fraction for all channels avoids inventing hues at a chromatic edge.
    Include the current point even if it is a narrow, high-energy highlight.
    """
    lo = cv2.erode(padded, None)[inner]
    hi = cv2.dilate(padded, None)[inner]
    current = padded[inner]
    delta = previous - current
    limit = np.where(delta > 0, hi - current, current - lo)
    fraction = np.ones_like(current)
    # A constant channel can differ by a few FP32 ulps after interpolation.
    # Do not let its zero-width interval cancel all three history channels.
    noise_floor = (8. * np.finfo(np.float32).eps) * current
    np.divide(limit, np.abs(delta), out=fraction, where=np.abs(delta) > limit + noise_floor)
    return fraction.min(axis=2)


def temporal_antialias(rgb, instance_id, forward_depth, *, motion=None, history=None,
                       jitter=(0., 0.), projected_depth=None, normals=None, shot=None,
                       reset=False, strength=.85):
    """Return (nominal-grid RGB, history, statistics) for a full linear HDR frame.

    jitter is the principal point shift used for this capture. Positive X is
    right, positive Y down. Supply HxWx2 current-to-previous pixel displacements
    including the jitter difference; nonfinite vectors reject history. With no
    motion field, assume stationary surfaces in the nominal camera. Pass their
    expected previous-camera depth as projected_depth when depth changes.

    Provide stable positive integer instance IDs, positive forward depths and
    optional HxWx3 world normals. Background ID 0, invalid depth, zero normals
    and mixed reprojection footprints reject history. Pass reset=True or change
    shot at a cut. Strength caps the history fraction; zero still resolves the
    current jitter to the nominal sensor. Only RGB is reconstructed.
    """
    if isinstance(strength, bool) or not isinstance(strength, Real) or not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")
    if not isinstance(reset, bool):
        raise TypeError("reset must be bool")
    if history is not None and not isinstance(history, TemporalHistory):
        raise TypeError("history must come from temporal_antialias")
    shift = _array(jitter, (2,), "jitter")
    if not (np.abs(shift) < .5).all():
        raise ValueError("principal point shifts must be strictly inside half a pixel")
    frame = _prepare(rgb, instance_id, forward_depth, normals, shot, shift)
    h, w = frame.depth.shape
    if motion is not None:
        motion = _array(motion, (h, w, 2), "motion")
    expected = frame.depth if projected_depth is None else _array(projected_depth, (h, w), "projected_depth")
    reuse = bool(strength and not reset and history is not None and history.frame.shot == shot
                 and history.frame.depth.shape == (h, w))
    result = frame.beauty.copy()
    samples = np.ones((h, w), np.float32)
    observed = clipped = 0
    total = 0.
    if reuse:
        old = history.frame
        for y in range(0, h, 96):
            sl = slice(y, min(y + 96, h))
            yy, xx = np.mgrid[sl, :w]
            grid = np.stack((xx, yy), axis=-1).astype(np.float32)
            # Both RGB histories live on the nominal grid. Remove only the
            # known camera dither from physical screen-space motion.
            flow = 0. if motion is None else motion[sl] + (shift - np.float32(history.jitter))
            xy, valid = _positions(grid, flow, w, h)
            visible = _visible(frame, old, sl, xy, valid, expected)
            if not visible.any():
                continue
            confidence = _confidence(frame._base[sl], _sample(old._base, xy))
            accept = visible & (confidence > .1)
            previous = _sample(old.beauty, xy)
            # One true neighboring row on each side avoids clipping seams at
            # work-block boundaries. Image borders use only available samples.
            top = max(y - 1, 0)
            padded = slice(top, min(sl.stop + 1, h))
            inner = slice(y - top, sl.stop - top)
            bound = _clip_fraction(frame.beauty[padded], inner, previous)
            count = _sample(history.samples, xy)
            weight = np.minimum(count / (1 + count), float(strength)) * confidence * bound
            weight[~accept] = 0.
            result[sl] += weight[..., None] * (previous - frame.beauty[sl])
            # Reduce the effective sample count after clipping and disocclusion.
            samples[sl] = np.minimum(32., 1. / (1. - weight))
            observed += int(np.count_nonzero(weight))
            clipped += int(np.count_nonzero(accept & (bound < 1.)))
            total += float(weight.sum(dtype=np.float64))
    stored = result.copy()
    state = TemporalHistory(replace(frame, beauty=stored, specular=stored),
                            samples, tuple(map(float, shift)))
    return result, state, dict(history_available=reuse, history_pixels=observed,
                               history_clipped=clipped, mean_history_weight=total/(h*w))
