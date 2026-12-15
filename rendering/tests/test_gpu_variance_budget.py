"""Variance-guided reflection sampling, checked before and after reconstruction."""
from dataclasses import replace

import numpy as np
import pytest

from phymeo_rendering.gpu_lighting import GpuLightingRenderer
from phymeo_rendering.studio import StudioLighting
from test_gpu_diffuse_transport import _equal, _motion, _options
from test_gpu_lighting import corner, device


def test_variance_requires_an_unshared_four_ray_queue():
    options = _options(ray_budget='variance', rough_reflection_samples=4)
    for cache in ('off', 'temporal', 'hits', 'combined'):
        with pytest.raises(ValueError, match='queue_only'):
            GpuLightingRenderer(**(options | dict(reflection_cache=cache)))
    for rays in (None, 1, 2, 3, 5):
        with pytest.raises(ValueError, match='rough_reflection_samples'):
            GpuLightingRenderer(**(options | dict(rough_reflection_samples=rays)))
    for changes in (dict(reuse_lighting=False), dict(ray_scheduling='compact'),
                    dict(panel_samples=4), dict(secondary_area_light_grid=2)):
        with pytest.raises(ValueError):
            GpuLightingRenderer(**(options | changes))
    for samples in (16, 64):
        GpuLightingRenderer(**(options | dict(panel_samples=samples)))
    # The fixed paired budget still accepts the smaller ray counts.
    GpuLightingRenderer(**_options(ray_budget='paired', rough_reflection_samples=2))


def _renderer(device, budget, **changes):
    options = _options(ray_budget=budget, rough_reflection_samples=4,
                       diffuse_scheduling='split', diffuse_reuse='interleaved', **changes)
    return GpuLightingRenderer(**device, **options)


def _full_budget(info):
    assert info['ray_budget'] == 'variance'
    assert info['glossy_panel_sample_range'] == (2, 16)
    assert info['variance'] == dict(low_variance_jobs=0, high_variance_jobs=0,
                                    saved_rays=0, added_rays=0)
    assert info['cache']['rays'] > 0
    assert not {'temporal_checks', 'temporal_reuses', 'hit_checks', 'hit_reuses'} & info['cache'].keys()


def test_variance_reset_and_disable_trace_the_original_paired_budget(device, tmp_path):
    scene = replace(corner(tmp_path), lights=())
    pair = (0., .25)

    def sequence(session):
        for tick, opts in ((0, {}), (2, dict(temporal=0., aa=.76)), (4, dict(reset=True))):
            # Keep ticks increasing and move the preceding camera. A rewind
            # or the stationary-camera shortcut would hide stale ray counts.
            if tick:
                _motion(session, tick - 1, pair, shift=4.25)
            yield tick, _motion(session, tick, pair, **opts)

    # Disabling temporal accumulation also disables diffuse reuse across
    # the two lenses. Compare against the same options and camera sequence.
    with _renderer(device, 'paired').open_scene(scene) as control:
        references = dict(sequence(control))
    with _renderer(device, 'variance').open_scene(scene) as session:
        for tick, (_, raw, info) in sequence(session):
            _, reference, base = references[tick]
            assert 'variance' not in base
            _full_budget(info)
            assert not info['reuse_active']
            if tick != 2:
                assert not info['history_used']
            assert info['cache']['rays'] == base['cache']['rays']
            _equal(raw, reference)
        for tick, offsets in enumerate(((0.,), pair, (0., .25, .5)), start=5):
            _, _, info = _motion(session, tick, offsets)
            assert info['samples'] == len(offsets) and not info['history_used']
            _full_budget(info)


def _reflector(tmp_path):
    # The horizontal directional light illuminates the wall, not the floor.
    # One metallic lobe, no sky and no diffuse term isolate glossy radiance.
    scene = corner(tmp_path)
    floor = replace(scene.materials[0], metallic=1., roughness=.42, coat_weight=0.)
    return replace(scene, materials=(floor, *scene.materials[1:]))


def test_variance_reallocates_rays_without_changing_edges_or_other_lobes(device, tmp_path):
    scene = _reflector(tmp_path)
    studio = StudioLighting(environment_radiance=0., panel_strength=0.)

    def probe(budget):
        with _renderer(device, budget, studio=studio).open_scene(scene) as session:
            outputs = []
            for lenses in ((0.,), (0., 0.)):
                # A subpixel move prevents the identical-view shortcut.
                _motion(session, 0, lenses, shift=4.25, reset=True)
                _, raw, info = _motion(session, 1, lenses)
                assert info['reuse_active']
                outputs.append((raw, info))
            return outputs

    control = probe('paired')
    adaptive = probe('variance')
    for (actual, info), (reference, _) in zip(adaptive, control):
        stats = info['variance']
        assert stats['low_variance_jobs'] > 0 and stats['saved_rays'] > 0
        assert stats['high_variance_jobs'] > 0 and stats['added_rays'] > 0
        assert 0 < info['cache']['triangle_hits'] <= info['cache']['rays']
        _equal(actual[..., (0, 1, 3), :], reference[..., (0, 1, 3), :])
        np.testing.assert_array_equal(actual[..., 2, 3], reference[..., 2, 3])
        edge = (reference[..., 3, 3] == 0.) & (reference[..., 2, 3] > 0.)
        assert edge.any()
        _equal(actual[edge], reference[edge])
        floor = (reference[..., 2, 3] == 1.) & (reference[..., 3, 3] == 1.)
        expected = reference[floor][:, 2, 0]
        reflection = actual[floor][:, 2, 0]
        assert expected.mean() > .001
        assert np.count_nonzero(abs(reflection - expected) > 1e-5) > 10
        np.testing.assert_allclose(reflection.mean(), expected.mean(), rtol=.10, atol=0.)

    # Two identical cameras classify the very same previous image twice.
    # Missing a lens, or counting only the final dispatch, must be observable.
    first, both = (info['variance'] for _, info in adaptive)
    assert both == {key: 2 * value for key, value in first.items()}


def test_variance_clearcoat_extra_slots_are_disjoint_and_repeatable(device, tmp_path):
    scene = _reflector(tmp_path)
    floor = replace(scene.materials[0], coat_weight=.4, coat_roughness=.17)
    scene = replace(scene, materials=(floor, *scene.materials[1:]))
    studio = StudioLighting(environment_radiance=0., panel_strength=0.)
    lenses = (0., .25)

    def sequence(session, tick):
        _motion(session, tick, lenses, shift=4.25, reset=True)
        return _motion(session, tick + 1, lenses)

    with _renderer(device, 'variance', studio=studio).open_scene(scene) as session:
        first, raw, info = sequence(session, 0)
        repeated, again, check = sequence(session, 2)
        stats = info['variance']
        # A one-lobe job reserves four extra slots. Any larger total
        # exercises the high-budget second lobe in an adjacent MSAA slot.
        assert 0 < 4 * stats['high_variance_jobs'] < stats['added_rays'] <= 8 * stats['high_variance_jobs']
        assert 2 * stats['low_variance_jobs'] <= stats['saved_rays'] <= 4 * stats['low_variance_jobs']
        assert stats == check['variance']
        assert info['cache'] == check['cache']
        _equal(raw, again)
        _equal(first, repeated)


def test_variance_static_polished_floor_keeps_its_full_reflection(device, tmp_path):
    scene = corner(tmp_path)
    mirror = replace(scene.materials[0], roughness=.06, coat_roughness=.06)
    scene = replace(scene, lights=(), materials=(mirror, *scene.materials[1:]))
    with _renderer(device, 'variance').open_scene(scene) as session:
        _, original, _ = _motion(session, 0, (0., 0.))
        floor = (original[..., 2, 3] == 1.) & (original[..., 3, 3] == 1.)
        assert original[floor][:, 2, 0].max() > .001
        # Cover both phases of the 16x16 reuse pattern. The unrefreshed
        # tiles must agree with the protected glossy queue on every frame.
        for tick in (1, 2):
            _, warm, info = _motion(session, tick, (0., 0.))
            assert info['reuse_active'] and info['reused_pixels'] > 0
            _equal(warm[floor][:, 2, :], original[floor][:, 2, :])


def test_variance_spatial_filter_preserves_reflected_light_and_silhouettes(device, tmp_path):
    scene = _reflector(tmp_path)
    studio = StudioLighting(environment_radiance=0., panel_strength=0.)
    with _renderer(device, 'variance', studio=studio).open_scene(scene) as session:
        def sample(tick, strength):
            return _motion(session, tick, (0.,), reset=True, temporal=0., aa=0., spatial=strength)

        original, raw, _ = sample(0, 0.)
        filtered, unchanged, info = sample(1, .87)
        _full_budget(info)
        _equal(unchanged, raw)
        _equal(original[..., :3], raw[..., :3, :3].sum(axis=2).clip(min=0.))
        edge = (raw[..., 3, 3] == 0.) & (raw[..., 2, 3] > 0.)
        assert edge.any()
        _equal(filtered[edge], original[edge])
        floor = (raw[..., 2, 3] == 1.) & (raw[..., 3, 3] == 1.)
        before, after = (image[floor][:, 0] for image in (original, filtered))
        assert before.mean() > .001
        assert np.count_nonzero(abs(after - before) > 1e-5) > 10
        np.testing.assert_allclose(after.mean(), before.mean(), rtol=.03, atol=0.)
        # A uniform fill could conserve the mean while erasing the highlight.
        assert np.quantile(after, .99) >= .70 * np.quantile(before, .99)
