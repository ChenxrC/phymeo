"""Reconstruct linear HDR captures and convert them for display with OpenColorIO."""

from functools import lru_cache
from math import isfinite
from os import PathLike


@lru_cache(maxsize=1)
def _clip_decode_tables():
    import numpy as np

    codes = np.arange(256, dtype=np.float32)
    srgb = codes / 255
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    # Crossfade over codes 239..251; reserve the last four codes as clip headroom.
    weight = np.clip((251 - codes) / 12, 0, 1)
    return linear, weight


def recover_clip_brackets(clips, exposure_gains):
    """Merge aligned native clip + sRGB8 captures into a float32 scene-linear RGB estimate.

    Supply H x W x 3 uint8 images from longest to shortest exposure. Each
    corresponding gain is the positive linear multiplier applied to scene
    radiance before clipping (renderer exposure times any common storage scale).
    All geometry, visibility and samples must be identical across exposures.
    Where the shortest capture saturates, output stops at 1 / shortest gain.
    """
    import numpy as np

    clips = tuple(clips)
    with np.errstate(over="ignore", under="ignore"):
        gains = np.asarray(tuple(exposure_gains), dtype=np.float32)
    if not clips or gains.shape != (len(clips),):
        raise ValueError("provide one exposure gain per image and at least one clip")
    if (not np.isfinite(gains).all() or (gains <= 0).any() or (gains[1:] >= gains[:-1]).any()
            or 1.0 / float(gains[-1]) > float(np.finfo(np.float32).max)):
        raise ValueError("exposure gains must be positive, finite and strictly descending within float32 range")

    scene = None
    linear, weight = _clip_decode_tables()
    for image, gain in zip(reversed(clips), reversed(gains)):
        rgb = np.asarray(image)
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or not all(rgb.shape[:2]) or rgb.dtype != np.uint8:
            raise ValueError("clip images must be nonempty H x W x 3 uint8 RGB arrays")
        if scene is not None and scene.shape != rgb.shape:
            raise ValueError("all clip images must have the same dimensions")
        value = linear[rgb] / gain
        if scene is None:
            scene = value
        else:
            scene += weight[rgb] * (value - scene)
    return scene


class OCIODisplay:
    """Build a reusable display processor from an OCIO config and its LUTs.

    Input RGB is scene-linear in the config's scene_linear role primaries.
    The default view and look target Blender's AgX sRGB display. Pass look=None
    to use just the configured view. Keep the processor across movie frames.
    No Blender executable is needed at render time.
    """

    def __init__(self, config_path: str | PathLike, *, display: str = "sRGB",
                 view: str = "AgX", look: str | None = "AgX - Medium High Contrast"):
        try:
            import PyOpenColorIO as ocio
            import numpy as np
        except ImportError as exc:
            raise ImportError("OCIODisplay requires phymeo-rendering[color-management]") from exc

        config = ocio.Config.CreateFromFile(str(config_path))
        scene_linear = config.getRoleColorSpace(ocio.ROLE_SCENE_LINEAR)
        if not scene_linear:
            raise ValueError("OCIO config must define the scene_linear role")
        sequence = ocio.GroupTransform()
        if look:
            sequence.appendTransform(ocio.LookTransform(src=scene_linear, dst=scene_linear, looks=look))
        display_view = ocio.DisplayViewTransform(src=scene_linear, display=display, view=view)
        # An explicit look replaces the view's default look, as in a DCC viewer.
        display_view.setLooksBypass(bool(look))
        sequence.appendTransform(display_view)
        self._processor = config.getProcessor(sequence).getDefaultCPUProcessor()
        self._np = np

    def apply_rgb(self, scene_linear_rgb, *, exposure_ev: float = 0.0):
        """Map floating-point H x W x 3 scene RGB to a new display-encoded RGB8 image.

        Exposure is in stops and applies before both look and display conversion.
        Supply untonemapped HDR samples, with any capture/storage gain undone.
        """
        np = self._np
        source = np.asarray(scene_linear_rgb)
        if source.ndim != 3 or source.shape[-1] != 3 or not all(source.shape[:2]):
            raise ValueError("expected a nonempty H x W x 3 RGB image")
        if not np.issubdtype(source.dtype, np.floating):
            raise TypeError("expected floating-point scene-linear RGB")
        if not isfinite(exposure_ev):
            raise ValueError("exposure_ev must be finite")
        try:
            gain = 2.0 ** exposure_ev
            with np.errstate(over="ignore", invalid="ignore"):
                rgb = np.array(source, dtype=np.float32, order="C", copy=True)
                rgb *= gain
        except OverflowError as exc:
            raise ValueError("exposure exceeds the float32 HDR range") from exc
        if not np.isfinite(rgb).all():
            raise ValueError("exposed scene-linear RGB must be finite in float32")
        self._processor.applyRGB(rgb)
        return np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
