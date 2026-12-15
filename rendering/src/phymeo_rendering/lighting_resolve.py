"""Offline reconstruction of matched opaque HDR passes before display conversion."""
from dataclasses import dataclass

import numpy as np

from .reflection_denoising import denoise_reflections
from .specular_temporal import SpecularFrame
from .temporal_aa import TemporalHistory, temporal_antialias


@dataclass(frozen=True)
class LightingHistory:
    """Caller-owned state for one continuous camera, sensor and exposure."""
    indirect: SpecularFrame
    reflection: SpecularFrame
    color: TemporalHistory | None


def resolve_lighting(reference, indirect, beauty, instance_id, forward_depth, *,
                     roughness=None, normals=None, motion=None, projected_depth=None,
                     history=None, shot=None, reset=False, jitter=None,
                     spatial_strength=.8, temporal_strength=.6, aa_strength=.7):
    """Return linear RGB, next history and per-stage sample statistics.

    Use three matching captures of the same frame. Reference uses ordinary
    environment lighting. Indirect replaces diffuse fill with occluded_bounce.
    Beauty uses the same indirect settings and adds rough_specular. Keep the
    camera, seed, pixel windows, exposure and filter identical. The two
    differences can be negative, including where geometry blocks the sky.

    Supply current-to-previous motion (including the principal point shift).
    Without motion, only unjittered stationary pixels are aligned for reuse.
    Set jitter=(dx,dy) for a jittered camera and full-color temporal AA.
    Change shot or reset state at a cut. Keep jitter=None for stills.
    """
    if history is not None and not isinstance(history, LightingHistory):
        raise TypeError('history must come from resolve_lighting')
    if history is not None and not reset and history.indirect.shot == shot:
        if (history.color is None) != (jitter is None):
            raise ValueError('reset history when changing the jitter policy')
        if jitter is not None and motion is None:
            raise ValueError('jittered lighting history requires motion including jitter')
    options = dict(normals=normals, motion=motion, projected_depth=projected_depth,
                   shot=shot, reset=reset, spatial_strength=spatial_strength,
                   temporal_strength=temporal_strength)
    # Preserve direct texture by filtering only the diffuse replacement.
    diffuse, d_state, d_stats = denoise_reflections(
        reference, indirect, instance_id, forward_depth, roughness=1.,
        history=history.indirect if history else None, **options)
    # Keep the original signed specular replacement, with the cleaned
    # diffuse base as the edge guide. Do not smooth the full RGB image.
    full = np.asarray(beauty)
    if full.dtype.kind != 'f' or full.shape != diffuse.shape or not np.isfinite(full).all() or (full < 0).any():
        raise ValueError('beauty must be a matching nonnegative finite HDR RGB image')
    corrected = np.maximum(0., full.astype(np.float32, copy=False) + (diffuse - np.asarray(indirect, np.float32)))
    rgb, r_state, r_stats = denoise_reflections(
        diffuse, corrected, instance_id, forward_depth, roughness=roughness,
        history=history.reflection if history else None, **options)
    color = aa_stats = None
    if jitter is not None:
        rgb, color, aa_stats = temporal_antialias(
            rgb, instance_id, forward_depth, history=history.color if history else None,
            reset=reset, shot=shot, jitter=jitter, motion=motion, projected_depth=projected_depth,
            normals=normals, strength=aa_strength)
    return rgb, LightingHistory(d_state, r_state, color), dict(
        indirect=d_stats, reflection=r_stats, color=aa_stats)
