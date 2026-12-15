"""Offline edge-adaptive supersampling for aligned clip-mode camera sessions."""

from dataclasses import replace
from math import isfinite, isqrt
from numbers import Real

from .backends import UnsupportedRequestError
from .cameras import validate_exposure
from .color_management import recover_clip_brackets
from .outputs import Capture, Channel
from .pipeline import CaptureRequest, RenderPath


def _edge_weights(rgb, threshold):
    """Use the strongest adjacent RGB transition, including equal-luma edges."""
    import numpy as np

    contrast = np.zeros(rgb.shape[:2], np.float32)
    for axis in (0, 1):
        image = rgb.swapaxes(0, axis)
        delta = np.abs(image[1:] - image[:-1]).max(axis=2)
        peak = np.maximum(image[1:], image[:-1]).max(axis=2)
        # Suppress isolated quantization steps near black.
        delta /= np.maximum(peak, 1 / 64)
        plane = contrast.swapaxes(0, axis)
        np.maximum(plane[1:], delta, out=plane[1:])
        np.maximum(plane[:-1], delta, out=plane[:-1])

    # Enlarge by one pixel to include both sides of a narrow highlight.
    # Smoothly enter refinement as contrast crosses the threshold.
    halo = np.pad(contrast, 1)
    weight = np.lib.stride_tricks.sliding_window_view(halo, (3, 3)).max(axis=(2, 3))
    weight = np.clip((weight - threshold) / max(threshold, np.finfo(np.float32).tiny), 0, 1)
    return weight * weight * (3 - 2 * weight)


def _expanded(rect, halo, w, h):
    x, y, right, bottom = rect
    return max(x - halo, 0), max(y - halo, 0), min(right + halo, w), min(bottom + halo, h)


def _regions(weights, tile_size, scale, halo=0, max_capture_pixels=2048**2):
    """Coalesce dense runs and bound the temporary high-res image per capture."""
    import numpy as np

    h, w = weights.shape
    tile_size = min(tile_size, isqrt(max_capture_pixels) // scale - 2 * halo)
    rows = np.arange(0, h, tile_size)
    cols = np.arange(0, w, tile_size)
    active = np.maximum.reduceat(np.maximum.reduceat(weights, rows, axis=0), cols, axis=1) > 0
    pending = [(0, 0, len(cols), len(rows))]
    while pending:
        x, y, right, bottom = pending.pop()
        yy, xx = np.nonzero(active[y:bottom, x:right])
        if not xx.size:
            continue
        right, bottom = x + int(xx.max()) + 1, y + int(yy.max()) + 1
        x, y = x + int(xx.min()), y + int(yy.min())
        left_px, top_px = x * tile_size, y * tile_size
        right_px, bottom_px = min(w, right * tile_size), min(h, bottom * tile_size)
        rect = left_px, top_px, right_px, bottom_px
        x0, y0, x1, y1 = _expanded(rect, halo, w, h)
        pixels = (x1 - x0) * (y1 - y0) * scale ** 2
        if xx.size * 2 >= (right - x) * (bottom - y) and pixels <= max_capture_pixels:
            yield rect
        elif right - x >= bottom - y:
            mid = (x + right) // 2
            pending.extend([(x, y, mid, bottom), (mid, y, right, bottom)])
        else:
            mid = (y + bottom) // 2
            pending.extend([(x, y, right, mid), (x, mid, right, bottom)])


def _bracket(sessions, gains, frame, lens):
    import numpy as np

    request = CaptureRequest(lens, RenderPath.RASTER, (Channel.RGB,))
    if not all(session.supports(request) for session in sessions):
        raise UnsupportedRequestError("unsupported RGB exposure size or camera")
    clips = []
    for session in sessions:
        result = session.capture(frame, request)
        if (not isinstance(result, Capture) or result.camera != lens
                or result.frame_key != frame.key or result.time_s != frame.time_s
                or tuple(p.channel for p in result.planes) != request.channels):
            raise ValueError("capture does not match the requested exposure")
        clips.append(np.frombuffer(result.planes[0].data, np.uint8).reshape(lens.height, lens.width, 3))
    return recover_clip_brackets(clips, gains)


def _tent(linear, scale):
    """Integrate a unit-radius triangle at pixel centers, extending the sensor edge."""
    import numpy as np

    radius = scale // 2
    taps = scale + 2 * radius
    distance = np.abs(np.arange(taps) - (taps - 1) / 2) / scale
    weights = (1 - distance) / scale
    for axis in (0, 1):
        pixels = linear.swapaxes(0, axis)
        count = pixels.shape[0]
        padded = np.pad(pixels, ((radius, radius), (0, 0), (0, 0)), mode='edge')
        result = np.zeros((count // scale, *pixels.shape[1:]), dtype=np.float64)
        for start, weight in enumerate(weights):
            result += padded[start:start + count:scale] * weight
        linear = result.swapaxes(0, axis)
    return linear


def _integrate(sessions, gains, frame, lenses, rectangle, scale, reconstruction='box'):
    """Crop and magnify each physical lens pose about its own principal point."""
    import numpy as np

    x, y, right, bottom = rectangle
    h, w = bottom - y, right - x
    total = np.zeros((h, w, 3), np.float32)
    for lens in lenses:
        subcamera = replace(lens, width=w * scale, height=h * scale,
                            fx_px=lens.fx_px * scale, fy_px=lens.fy_px * scale,
                            cx_px=(lens.cx_px - x) * scale, cy_px=(lens.cy_px - y) * scale)
        linear = _bracket(sessions, gains, frame, subcamera)
        if reconstruction == 'tent':
            linear = _tent(linear, scale)
        elif scale > 1:
            linear = linear.reshape(h, scale, w, scale, 3).mean(axis=(1, 3), dtype=np.float64)
        total += linear / len(lenses)
    return total


def capture_edge_supersampled(sessions, frame, camera, *, exposure_gains, lens_cameras=None,
                              scale=2, tile_size=96, contrast_threshold=.12, reconstruction='box',
                              max_capture_pixels=None):
    """Return a scene-linear float32 RGB array and sampling statistics.

    Use aligned StudioRenderer sessions with display_transform='clip', one per
    gain in descending order, as for recover_clip_brackets. The sessions remain
    caller-owned. Each must support resizing without carrying progressive history.
    Pass an iterable of off-axis cameras for aperture integration, or omit it
    for a pinhole. Apply the desired display transform only after this call.

    A pilot identifies high-contrast edges. Selected sensor regions are rendered
    again at scale times the resolution along both axes. The linear blend is
    per pixel, independent of tile boundaries. A threshold of zero refines the
    entire sensor (also handles detail wholly missed by the pilot). A scale of
    one disables refinement. Tile size controls the selection grid in output
    pixels. As for native captures the output has at most 4096² pixels.
    max_capture_pixels bounds each exposure submission, including halos.
    Default 512² for occluded_bounce, 2048² otherwise. Use the same explicit
    budget and contrast_threshold=0 on all passes for a signed difference.
    Stochastic shaders seeded from local pixel coordinates may give different
    results for different tile layouts.

    'box' averages the samples inside each pixel. 'tent' reconstructs in linear
    light with a separable triangle (at 2x, [1, 3, 3, 1] / 8 along each axis).
    A one-pixel halo supplies real neighbors between regions. Only the outer
    sensor boundary is extended by replicating its last subpixel.

    refined_pixels counts nonzero blend weights. The total pixel budget
    including coalesced rectangles and halos is (pilot_pixels + high_res_pixels)
    multiplied by lens_samples and exposure_count.
    """
    import numpy as np

    validate_exposure(frame, camera)
    h, w = camera.height, camera.width
    if h * w > 4096 ** 2:
        raise ValueError("output exceeds the native 4096² pixel budget")
    if type(scale) is not int or not 1 <= scale <= 8:
        raise ValueError("scale must be an integer from 1 to 8")
    if reconstruction not in ('box', 'tent'):
        raise ValueError("reconstruction must be 'box' or 'tent'")
    if type(tile_size) is not int or not 1 <= tile_size <= 2048 // scale:
        raise ValueError("tile_size must be a positive integer with tile_size * scale <= 2048")
    if (isinstance(contrast_threshold, bool) or not isinstance(contrast_threshold, Real)
            or not isfinite(contrast_threshold) or not 0 <= contrast_threshold < 1):
        raise ValueError("contrast_threshold must be finite in [0, 1)")
    sessions, gains = tuple(sessions), tuple(exposure_gains)
    if not sessions or len(sessions) != len(gains):
        raise ValueError("one clip-mode session per exposure gain is required")
    heavy = False
    for session in sessions:
        if hasattr(session, 'diagnostics'):
            info = session.diagnostics()
            heavy |= (info.get('indirect') or {}).get('mode') == 'occluded_bounce'
            if info.get('display_transform') != 'clip':
                raise ValueError("use display_transform='clip' for scene-linear supersampling")
            if info.get('progressive'):
                raise ValueError("use independent exposures without progressive camera history")
    if max_capture_pixels is None:
        max_capture_pixels = 512**2 if heavy else 2048**2
    if type(max_capture_pixels) is not int or not (3*scale)**2 <= max_capture_pixels <= 2048**2:
        raise ValueError('max_capture_pixels must fit one pixel and its halo and be at most 2048²')
    lenses = (camera,) if lens_cameras is None else tuple(lens_cameras)
    if not lenses:
        raise ValueError("lens_cameras must contain at least one camera")
    for lens in lenses:
        validate_exposure(frame, lens)
        if (lens.width, lens.height, lens.fx_px, lens.fy_px) != (w, h, camera.fx_px, camera.fy_px):
            raise ValueError("lens cameras must share the sensor dimensions and focal lengths")

    pilot = scale == 1 or contrast_threshold > 0
    if pilot and h * w <= max_capture_pixels:
        output = _integrate(sessions, gains, frame, lenses, (0, 0, w, h), 1)
    else:
        output = np.empty((h, w, 3), np.float32)
        if pilot:
            for rect in _regions(np.ones((h, w), np.uint8), tile_size, 1,
                                 max_capture_pixels=max_capture_pixels):
                x, y, right, bottom = rect
                output[y:bottom, x:right] = _integrate(sessions, gains, frame, lenses, rect, 1)
    stats = dict(scale=scale, reconstruction=reconstruction, lens_samples=len(lenses), exposure_count=len(gains),
                 pilot_pixels=h * w if pilot else 0, refined_pixels=0, high_res_pixels=0, regions=0)
    if scale == 1:
        return output, stats

    weights = _edge_weights(output, contrast_threshold) if pilot else np.ones((h, w), np.float32)
    stats["refined_pixels"] = int(np.count_nonzero(weights))
    halo = int(reconstruction == 'tent')
    for rect in _regions(weights, tile_size, scale, halo, max_capture_pixels):
        x, y, right, bottom = rect
        window = _expanded(rect, halo, w, h)
        x0, y0, x1, y1 = window
        patch = _integrate(sessions, gains, frame, lenses, window, scale, reconstruction)
        refined = patch[y - y0:bottom - y0, x - x0:right - x0]
        part = output[y:bottom, x:right]
        if pilot:
            part += (refined - part) * weights[y:bottom, x:right, None]
        else:
            part[:] = refined
        stats["high_res_pixels"] += (x1 - x0) * (y1 - y0) * scale ** 2
        stats["regions"] += 1
    return output, stats
