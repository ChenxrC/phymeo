"""Regression coverage for isolated glossy returns and paired transport."""
from dataclasses import replace

import numpy as np
import pytest

from phymeo_rendering.gpu_lighting import GpuLightingRenderer
from test_gpu_diffuse_transport import _equal, _motion, _options
from test_gpu_lighting import corner, device
from test_gpu_secondary_budget import _panel
from test_gpu_variance_budget import _reflector, _renderer
from phymeo_rendering.studio import StudioLighting


def test_realtime_requires_queue_and_four_samples():
    opts = _options(ray_budget='realtime', rough_reflection_samples=4)
    for changes in (dict(reuse_lighting=False), dict(ray_scheduling='forward'),
                    dict(reflection_cache='combined'), dict(reflection_cache='off'),
                    dict(rough_reflection_samples=2), dict(panel_samples=4)):
        with pytest.raises(ValueError):
            GpuLightingRenderer(**(opts | changes))


def test_realtime_motion_sampling_matches_fused_and_resets(device, tmp_path):
    scene = replace(corner(tmp_path), lights=())
    studio = replace(_panel(), environment_radiance=.1)
    pair = (0., .25)

    def capture(budget, scheduling):
        options = _options(ray_budget=budget, rough_reflection_samples=4, studio=studio,
                           diffuse_scheduling=scheduling, diffuse_reuse='interleaved')
        with GpuLightingRenderer(**device, **options).open_scene(scene) as session:
            steps = ((pair, 4.25, {}), (pair, 4.375, {}), (pair, 4.375, dict(reset=True)),
                     (pair, 4.25, dict(temporal=0.)), ((0.,), 4.25, {}), ((0.,), 4.375, {}))
            return [_motion(session, i, offsets, shift=shift, **opts)
                    for i, (offsets, shift, opts) in enumerate(steps)]

    control = capture('variance', 'split')
    fused = capture('realtime', 'fused')
    split = capture('realtime', 'split')
    for i, (image, raw, stats) in enumerate(split):
        assert stats['ray_budget'] == 'realtime'
        assert stats['primary_panel_sample_range'] == (8, 16)
        assert stats['glossy_brdf_sample_range'] == (4, 8)
        assert stats['diffuse_direction_range'] == (4, 16)
        assert stats['variance'] == fused[i][2]['variance']
        _equal(raw, fused[i][1])
        _equal(image, fused[i][0])
        if i == 1:
            assert stats['reuse_active']
            assert np.max(abs(raw[..., :3, :3] - control[i][1][..., :3, :3])) > 1e-5
        else:
            # First, reset, reuse disabled, lens-count change and single lens.
            _equal(raw, control[i][1])
            _equal(image, control[i][0])


def test_isolated_rough_returns_preserve_energy_and_edges(device, tmp_path):
    scene = _reflector(tmp_path)
    studio = StudioLighting(environment_radiance=0., panel_strength=0.)
    with _renderer(device, 'realtime', studio=studio).open_scene(scene) as session:
        def sample(tick, spatial):
            return _motion(session, tick, (0.,), reset=True, temporal=0., aa=0., spatial=spatial)
        original, raw, _ = sample(0, 0.)
        filtered, unchanged, _ = sample(1, 1.)
        _equal(raw, unchanged)
        floor = (raw[..., 2, 3] == 1.) & (raw[..., 3, 3] == 1.)
        before, after = original[..., 0], filtered[..., 0]
        np.testing.assert_allclose(after[floor].sum(), before[floor].sum(), rtol=.01, atol=0.)
        _equal(filtered[~floor & (raw[..., 3, 3] == 0.)], original[~floor & (raw[..., 3, 3] == 0.)])
        # The red wall generates real, sparse GGX returns. Find isolated
        # bright pixels from the raw layer without relying on GPU pixel IDs.
        windows = np.lib.stride_tricks.sliding_window_view
        patches = windows(before, (3, 3))
        center = before[1:-1, 1:-1]
        neighbors = patches.reshape(*center.shape, 9)[..., [0, 1, 2, 3, 5, 6, 7, 8]]
        peaks = (center > 1e-4) & (center > 2. * neighbors.max(axis=-1))
        peaks &= windows(floor, (3, 3)).all(axis=(-2, -1))
        assert peaks.any()
        assert after[1:-1, 1:-1][peaks].mean() < center[peaks].mean() * .7
        assert np.quantile(after[floor], .99) >= .7 * np.quantile(before[floor], .99)
