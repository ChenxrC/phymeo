"""Guided filtering of a signed, linear-HDR reflection replacement.

Requires the temporal extra. Isolate the lobe with a matched pair of renders,
before display conversion. The reflected render may be darker than the
reference when a local occluder replaces bright environment lighting.
"""
from dataclasses import replace
from numbers import Real

import numpy as np

from .specular_temporal import SpecularFrame, _array, _confidence, _positions, _sample, _visible


def _strength(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be between zero and one")
    return float(value)


def _frame(reference, reflected, ids, depth, normals, roughness, shot):
    shape = np.shape(reference)
    if len(shape) != 3 or shape[2] != 3 or min(shape[:2]) < 1 or max(shape[:2]) >= 32767:
        raise ValueError("expected HxWx3 RGB with positive dimensions below 32767")
    for name, value in (("reference", reference), ("reflected", reflected)):
        if np.asarray(value).dtype.kind != "f":
            raise ValueError(f"{name} must be floating-point scene-linear RGB")
    base = _array(reference, shape, "reference")
    full = _array(reflected, shape, "reflected")
    if not np.isfinite(base).all() or (base < 0).any() or (full < 0).any():
        raise ValueError("reference and reflected radiance must be finite and nonnegative")
    ids = np.asarray(ids)
    if ids.shape != shape[:2] or ids.dtype.kind not in "iu" or (ids < 0).any():
        raise ValueError("instance_id must be a nonnegative integer HxW array")
    if normals is None:
        normals = np.broadcast_to(np.float32([0, 0, 1]), shape)
    if roughness is None:
        roughness = .35
    if np.ndim(roughness) == 0:
        roughness = np.broadcast_to(roughness, shape[:2])
    # Own the guides across frames even if the capture backend reuses a buffer.
    z = _array(depth, shape[:2], "forward_depth").copy()
    z[ids == 0] = np.inf
    frame = SpecularFrame(full, full - base, z, normals, np.copy(roughness), ids.copy(), shot)
    return frame, base


def _diffuse(frame, base, support, strength, temporal):
    """Symmetric edge fluxes conserve each RGB sum without normalizing across seams."""
    z, n, r = frame.depth, frame.normal, frame.roughness
    signal = frame.specular
    change = np.zeros_like(signal)
    if strength:
        # An isolated positive outlier in the signed pass is different from
        # a coherent bright rim. Relax contrast rejection only if all eight
        # neighbors are much weaker and this is not a mirror or a silhouette.
        import cv2
        kernel = np.ones((3, 3), np.uint8)
        kernel[1, 1] = 0
        peak_signal = np.maximum(signal.max(axis=2), 0.)
        neighbors = cv2.dilate(peak_signal, kernel, borderType=cv2.BORDER_REPLICATE)
        isolated = ((peak_signal > 3. * neighbors) &
                    (peak_signal > .75 * base.max(axis=2)) & (support > .5))
        coherent = (peak_signal > .75 * base.max(axis=2)) & (neighbors >= .67 * peak_signal)
        ids = frame.material_id
        core = isolated[1:-1, 1:-1]
        for y in range(3):
            for x in range(3):
                core &= ids[1:-1, 1:-1] == ids[y:y+core.shape[0], x:x+core.shape[1]]
    if temporal:
        lower, upper = signal.copy(), signal.copy()
    else:
        lower = upper = None
    # Each undirected pair contributes once. Four axial and four diagonal
    # weights per pixel sum to at most 1, including next to image boundaries.
    for dy, dx, kernel in ((0, 1, 1/6), (1, 0, 1/6), (1, 1, 1/12), (1, -1, 1/12)):
        a = (slice(None, -dy or None), slice(max(0, -dx), -max(0, dx) or None))
        b = (slice(dy, None), slice(max(0, dx), min(0, dx) or None))
        common = (frame.material_id[a] == frame.material_id[b]) & (np.abs(r[a] - r[b]) <= .12)
        with np.errstate(invalid="ignore"):
            common &= np.abs(z[a] - z[b]) <= .015 * np.minimum(z[a], z[b])
        angular = np.clip(((n[a] * n[b]).sum(axis=2) - .87) / .13, 0, 1)
        guide = _confidence(base[a], base[b])
        allowed = common & (angular > 0) & (guide > .1) & (support[a] > 0) & (support[b] > 0)
        if temporal:
            # Clip history against only compatible present-frame neighbors.
            for dest, src in ((a, b), (b, a)):
                np.minimum(lower[dest], signal[src], out=lower[dest], where=allowed[..., None])
                np.maximum(upper[dest], signal[src], out=upper[dest], where=allowed[..., None])
        if not strength:
            continue
        weight = strength * kernel * angular * guide * np.minimum(support[a], support[b])
        diff = signal[b] - signal[a]
        # Guard sharp radiance edges that are absent in the material guides.
        # Signed near-zero noise on a lit surface is still allowed to mix.
        peak = np.maximum(frame.beauty[a], frame.beauty[b]).max(axis=2)
        contrast = np.abs(diff).max(axis=2) / np.maximum(peak, 1e-7)
        edge = np.clip((1. - contrast) / .55, 0., 1.)
        # Preserve a continuous high-contrast reflection, including its endpoints.
        edge[(coherent[a] | coherent[b]) & (contrast > .7)] = 0.
        weight *= np.where(isolated[a] | isolated[b], 1., edge)
        weight[~allowed] = 0
        # Limit paired transport by available radiance in each direction.
        # This avoids adding energy by clipping a dark channel afterwards.
        flux = np.clip(diff, -frame.beauty[a], frame.beauty[b]) * weight[..., None]
        change[a] += flux
        change[b] -= flux
    return change, lower, upper


def _reproject(frame, base, history, signal, lower, upper, support, motion, expected, strength):
    """Use the specular pass's four-tap visibility test before accessing history."""
    h, w = frame.depth.shape
    weights = np.zeros((h, w), np.float32)
    for y in range(0, h, 96):
        sl = slice(y, min(y + 96, h))
        yy, xx = np.mgrid[sl, :w]
        grid = np.stack((xx, yy), axis=-1).astype(np.float32)
        xy, valid = _positions(grid, motion[sl], w, h)
        visible = _visible(frame, history, sl, xy, valid, expected)
        if not visible.any():
            continue
        previous = _sample(history.specular, xy)
        guide = _confidence(base[sl], _sample(history.beauty, xy) - previous)
        current = signal[sl]
        # A moving highlight can slide over a stationary surface. Reject
        # incompatible light, then clip accepted samples to the current lobe.
        peak = np.maximum(np.abs(current), np.abs(previous)).max(axis=2)
        local_range = (upper[sl] - lower[sl]).max(axis=2)
        tolerance = .24 * peak + .09 * base[sl].max(axis=2) + np.minimum(.25 * local_range, .17 * peak)
        error = np.abs(current - previous).max(axis=2) / np.maximum(tolerance, 1e-7)
        keep = visible & (guide > .1) & (error <= 2.2)
        weight = strength * support[sl] * guide * np.exp(-.5 * error**2)
        weight[~keep] = 0
        margin = .06 * np.abs(current) + .005 * base[sl]
        clipped = np.clip(previous, lower[sl] - margin, upper[sl] + margin)
        current += weight[..., None] * (clipped - current)
        weights[sl] = weight
    return weights


def denoise_reflections(reference, reflected, instance_id, forward_depth, *, history=None,
                        reset=False, motion=None, projected_depth=None, shot=None,
                        normals=None, roughness=None, spatial_strength=.8, temporal_strength=.7):
    """Return (filtered RGB, history for the next frame, statistics).

    Both inputs are complete nonnegative HxWx3 floating-point linear HDR
    renders. Match pose, exposure, lights, aperture samples and any other
    stochastic seeds. Change only the reflection mode. The signed difference
    includes replacement of environment light and is the only filtered signal.

    Use matching HxW integer instance IDs (zero is background) and positive
    forward depth. Optional normals are HxWx3 in common world axes. Perceptual
    roughness is a scalar or HxW in [0,1], default .35. Values <= .04 preserve
    mirrors. A zero normal or nonpositive/nonfinite depth disables filtering.

    Start with history=None. For motion supply HxWx2 current-to-previous
    displacement in pixels, positive right and down. Nonfinite vectors reject
    history. The default zero displacement assumes a static camera and surface.
    Supply projected_depth for the expected previous-camera depth if it changes.
    Change shot or set reset=True on cuts. Use temporal_strength=0 for stills.
    Spatial filtering conserves the sum per channel on each connected surface.
    Temporal reconstruction is causal and clamped to the present neighborhood.
    Output and history own separate buffers. Do not modify the history.
    """
    spatial = _strength(spatial_strength, "spatial_strength")
    temporal = _strength(temporal_strength, "temporal_strength")
    if not isinstance(reset, bool):
        raise TypeError("reset must be bool")
    if history is not None and (not isinstance(history, SpecularFrame) or history.material_id is None):
        raise TypeError("history must come from denoise_reflections")
    frame, base = _frame(reference, reflected, instance_id, forward_depth, normals, roughness, shot)
    h, w = frame.depth.shape
    if motion is not None:
        motion = _array(motion, (h, w, 2), "motion")
    if projected_depth is not None:
        projected_depth = _array(projected_depth, (h, w), "projected_depth")
    valid = np.isfinite(frame.depth) & (frame.depth > 0) & np.any(frame.normal != 0, axis=2)
    support = np.clip((frame.roughness - .04) / .20, 0., 1.) * valid
    reuse = bool(temporal and not reset and history is not None and history.shot == shot
                 and history.depth.shape == (h, w))
    change = np.zeros_like(frame.specular)
    if spatial or reuse:
        change, lower, upper = _diffuse(frame, base, support, spatial, reuse)
    stats = dict(spatial_pixels=int(np.any(change != 0, axis=2).sum()), history_pixels=0,
                 mean_history_weight=0., history_available=reuse)
    if reuse:
        signal = frame.specular + change
        vectors = motion if motion is not None else np.broadcast_to(np.float32(0.), (h, w, 2))
        expected = frame.depth if projected_depth is None else projected_depth
        weights = _reproject(frame, base, history, signal, lower, upper, support, vectors,
                             expected, temporal)
        stats.update(history_pixels=int(np.count_nonzero(weights)), mean_history_weight=float(weights.mean()))
        change += signal - (frame.specular + change)
    result = np.maximum(frame.beauty + change, 0.)
    next_history = replace(frame, beauty=result.copy(), specular=result - base)
    return result, next_history, stats
