"""Offline temporal reconstruction of a premultiplied surface reflection."""

import numpy as np


def filter_coverage_specular(direct, coverage, neighbors, *, support=None):
    """Fuse scene-linear RGB at corresponding, visible points on one surface.

    direct contains only the current surface's *premultiplied* direct specular
    signal. Each neighbor is (warped_direct, warped_coverage, valid, weight).
    Warp premultiplied RGB and coverage identically before calling. valid must
    account for crop boundaries, occluders, reprojection and cuts. weight is
    a nonnegative temporal weight. support is an optional current-frame mix.
    The return is premultiplied by the original current coverage. No other
    surface's contribution or background radiance belongs in these inputs.
    """
    current = np.asarray(direct, dtype=np.float32)
    alpha = np.asarray(coverage, dtype=np.float32)
    if alpha.ndim != 2 or current.shape != (*alpha.shape, 3):
        raise ValueError("Expected HxW coverage and HxWx3 direct reflection")
    if not np.isfinite(current).all() or not np.isfinite(alpha).all():
        raise ValueError("Current samples must be finite")
    if np.any((alpha < 0) | (alpha > 1)):
        raise ValueError("Coverage must lie in [0, 1]")
    mix = np.ones_like(alpha) if support is None else np.asarray(support, dtype=np.float32)
    if mix.shape != alpha.shape or not np.isfinite(mix).all() or np.any((mix < 0) | (mix > 1)):
        raise ValueError("support must be a finite HxW image in [0, 1]")

    # Each cross-difference vanishes for equal unassociated radiance even
    # when the surface occupies different fractions of the pixel.
    delta = np.zeros_like(current)
    denominator = alpha.copy()
    for premul, cov, valid, weight in neighbors:
        premul = np.asarray(premul, dtype=np.float32)
        cov = np.asarray(cov, dtype=np.float32)
        valid = np.asarray(valid, dtype=bool)
        if premul.shape != current.shape or cov.shape != alpha.shape or valid.shape != alpha.shape:
            raise ValueError("Warp every neighbor to the shape of the current image")
        if not np.isscalar(weight) or not np.isfinite(weight) or weight < 0:
            raise ValueError("Temporal weight must be a finite, nonnegative scalar")
        finite = np.isfinite(cov) & np.isfinite(premul).all(axis=-1)
        accepted = valid & finite & (cov > 0) & (cov <= 1) & (alpha > 0) & (mix > 0)
        cov = np.where(accepted, cov, 0)
        premul = np.where(accepted[..., None], premul, 0)
        confidence = np.maximum(0.0, 1.0 - np.square((cov - alpha) / 0.30))
        w = np.float32(weight) * confidence**2 * accepted
        delta += w[..., None] * (alpha[..., None] * premul - cov[..., None] * current)
        denominator += w * cov

    ratio = np.divide(mix, denominator, out=np.zeros_like(alpha), where=denominator > 0)
    return current + ratio[..., None] * delta
