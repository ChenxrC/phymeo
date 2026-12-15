"""Opt-in reflection histories, checked before spatial or temporal filtering."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from phymeo_rendering.backends import BackendUnavailableError
from phymeo_rendering.gpu_lighting import GpuLightingRenderer
from phymeo_rendering.studio import StudioLighting
from test_gpu_lighting import corner, device
from test_gpu_lighting_reuse import capture
from test_gpu_secondary_budget import _panel
import test_native_indirect_device as indirect


MODES = ('temporal', 'hits', 'combined')


@pytest.mark.parametrize('mode', [True, 1, None, '', 'auto', 'HITS'])
def test_invalid_reflection_cache_is_rejected_before_open(mode):
    with pytest.raises((TypeError, ValueError)):
        GpuLightingRenderer(ray_scheduling='wavefront', reuse_lighting=True, reflection_cache=mode)


@pytest.mark.parametrize('mode', MODES)
def test_reflection_cache_requires_wavefront_and_reuse(mode):
    for schedule in ('forward', 'depth', 'compact'):
        with pytest.raises(ValueError):
            GpuLightingRenderer(ray_scheduling=schedule, reuse_lighting=True, reflection_cache=mode)
    with pytest.raises(ValueError):
        GpuLightingRenderer(ray_scheduling='wavefront', reuse_lighting=False, reflection_cache=mode)
    for budget in ('full', 'adaptive', 'balanced'):
        GpuLightingRenderer(ray_scheduling='wavefront', reuse_lighting=True,
                            reflection_cache=mode, ray_budget=budget)


def _renderer(device, mode, studio=None):
    return GpuLightingRenderer(**device, studio=_panel() if studio is None else studio,
                               ray_scheduling='wavefront', ray_budget='balanced',
                               reuse_lighting=True, reflection_cache=mode, indirect_seed=47)


def _frame(session, index, *, dx=0., lenses=1, wall=.6, block=10., epoch=0, **options):
    frame, camera = indirect.IndirectDevice().frame(index, wall=wall, block=block, epoch=epoch)
    camera = replace(camera, cx_px=camera.cx_px + dx)
    views = tuple(replace(camera, cx_px=camera.cx_px + .25*i) for i in range(lenses))
    return capture(session, (frame, camera), lens_cameras=views, jitter=(dx, 0.), **options)


def _no_reuse(stats, lenses=1):
    cache = stats['cache']
    assert cache['lenses'] == lenses
    assert cache['temporal_reuses'] == cache['hit_reuses'] == 0
    assert cache['saved_traversals'] == cache['saved_shades'] == 0


def _equal(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-6, atol=2e-6)


def test_jittered_reflections_reuse_the_requested_history_only(device, tmp_path):
    scene = replace(corner(tmp_path), lights=())
    # A tiny principal point shift leaves the nominal sampling lattice intact
    # but disables the existing identical-camera, identical-scene shortcut.
    dx = 1./128.
    with _renderer(device, 'off').open_scene(scene) as session:
        first, cold, stats = _frame(session, 0)
        assert stats['reflection_cache'] == 'off'
        _, moved, _ = _frame(session, 1, dx=dx)
    assert cold[20:44, 24:48, 2, 0].max() > .001

    for mode in MODES:
        with _renderer(device, mode).open_scene(scene) as session:
            image, raw, stats = _frame(session, 0)
            assert stats['reflection_cache'] == mode
            _no_reuse(stats)
            _equal(image, first)
            _equal(raw, cold)
            _, warm, stats = _frame(session, 1, dx=dx)
            assert stats['reuse_active']
            cache = stats['cache']
            assert cache['lenses'] == 1
            assert 0 < cache['saved_shades'] <= cache['triangle_hits'] <= cache['rays']
            assert cache['saved_traversals'] <= cache['rays'] - cache['triangle_hits']
            if mode == 'temporal':
                assert cache['temporal_reuses'] > 0 and cache['hit_reuses'] == 0
            elif mode == 'hits':
                assert cache['hit_reuses'] > 0 and cache['temporal_reuses'] == 0
                assert cache['saved_traversals'] == 0
            else:
                assert cache['temporal_reuses'] + cache['hit_reuses'] > 0
            if mode != 'temporal':
                assert cache['bytes'] > 0
            # The independent diffuse history, direct illumination, depth,
            # first-surface identifiers and guide normals survive the switch.
            _equal(warm[..., (0, 1, 3), :], moved[..., (0, 1, 3), :])
            np.testing.assert_array_equal(warm[..., 2, 3], moved[..., 2, 3])
            # Bound the error relative to a nonzero reflection, not to the
            # much brighter primary radiance or a frame dominated by sky.
            floor = np.s_[20:44, 24:48, 2, :3]
            assert np.abs(warm[floor] - moved[floor]).mean() < .05 * np.abs(moved[floor]).mean()


@pytest.mark.parametrize('mode', MODES)
def test_wall_reflection_appears_moves_and_vanishes_on_a_fixed_floor(device, tmp_path, mode):
    scene = replace(corner(tmp_path), lights=())
    floor = np.s_[20:44, 16:43]
    with _renderer(device, mode).open_scene(scene) as session:
        _, original, _ = _frame(session, 0)
        _, previous, stats = _frame(session, 1)
        assert stats['reuse_active']
        _equal(previous, original)
        # The wall moves entirely outside this receiver region. Its image in
        # the reflected directions changes independently of the primary hit.
        for tick, wall in enumerate((10., .6, .45), start=2):
            _, actual, info = _frame(session, tick, wall=wall)
            assert info['reuse_active']
            _, fresh, info = _frame(session, tick, wall=wall, reset=True)
            _no_reuse(info)
            np.testing.assert_array_equal(actual[floor][..., 2, 3], 1.)
            _equal(actual[floor][..., 0, :], original[floor][..., 0, :])
            reflection = fresh[floor][..., 2, :3]
            assert np.max(np.abs(reflection - previous[floor][..., 2, :3])) > .001
            _equal(actual[floor][..., 2, :3], reflection)
            previous = fresh


def test_moving_shadow_caster_changes_an_otherwise_identical_reflection_hit(device, tmp_path):
    # Horizontal directional light reaches the red wall from -X, but cannot
    # directly illuminate the floor. The blocker is behind the camera's
    # reflected rays to +X. Even the reflected triangle identity is unchanged.
    scene = corner(tmp_path)
    studio = StudioLighting(environment_radiance=0., panel_strength=0.)
    floor = np.s_[20:44, 34:48]
    with _renderer(device, 'combined', studio).open_scene(scene) as session:
        _, bright, _ = _frame(session, 0)
        _, dark, _ = _frame(session, 1, block=-.75)
        _, fresh, _ = _frame(session, 1, block=-.75, reset=True)
        _equal(bright[floor][..., 0, :], dark[floor][..., 0, :])
        lit = bright[floor][..., 2, 0].mean()
        assert lit > .001
        assert fresh[floor][..., 2, 0].mean() < .1 * lit
        _equal(dark[floor][..., 2, :3], fresh[floor][..., 2, :3])


def test_reflection_cache_lifecycle_across_lenses_and_cuts(device, tmp_path):
    scene = replace(corner(tmp_path), lights=())
    with _renderer(device, 'combined').open_scene(scene) as session:
        _, single, _ = _frame(session, 0)
        _, dual, info = _frame(session, 1, lenses=2)
        assert not info['history_used']
        _no_reuse(info, 2)
        assert np.max(np.abs(dual[..., 2, :3] - single[..., 2, :3])) > 1e-4
        _, warm, info = _frame(session, 2, dx=1./128., lenses=2)
        assert info['reuse_active'] and info['cache']['lenses'] == 2
        # If both apertures accidentally read the first lens's cache, the
        # second lens no longer resolves the wall's subpixel displacement.
        _, reference, _ = _frame(session, 2, dx=1./128., lenses=2, reset=True)
        floor = np.s_[20:44, 24:48, 2, :3]
        assert np.abs(warm[floor] - reference[floor]).mean() < .05 * np.abs(reference[floor]).mean()
        _, disabled, info = _frame(session, 3, lenses=2, temporal=0.)
        assert not info['reuse_active']
        _no_reuse(info, 2)
        _equal(disabled, dual)
        for tick, epoch, lenses, cut in ((1, 0, 2, False),   # rewind
                                          (2, 1, 2, False),   # new epoch
                                          (3, 1, 1, False),   # another lens count
                                          (4, 1, 1, True)):   # explicit cut
            _, fresh, info = _frame(session, tick, epoch=epoch, lenses=lenses, reset=cut)
            assert not info['history_used'] and not info['reuse_active']
            _no_reuse(info, lenses)
            _equal(fresh, dual if lenses == 2 else single)


def test_sky_history_skips_queries_and_invalidates_when_wall_returns(device, tmp_path):
    scene = replace(corner(tmp_path), lights=())
    with _renderer(device, 'combined').open_scene(scene) as session:
        _frame(session, 0, wall=10.)
        _, sky, info = _frame(session, 1, wall=10., block=9.)
        assert info['cache']['saved_traversals'] > 0
        # Move the red wall into the path of previously unobstructed rays.
        _, warm, _ = _frame(session, 2, wall=.6, block=9.)
        _, cold, _ = _frame(session, 2, wall=.6, block=9., reset=True)
        floor = np.s_[20:44, 24:48, 2, :3]
        assert np.abs(cold[floor] - sky[floor]).max() > .001
        _equal(warm[floor], cold[floor])


@pytest.mark.parametrize('budget, samples', [('full', 1), ('adaptive', 2), ('adaptive_indirect', 3),
                                            ('adaptive_glossy', 4), ('balanced', 4)])
def test_compacted_hits_match_uncached_across_budgets(device, tmp_path, budget, samples):
    scene = replace(corner(tmp_path), lights=())
    def render(mode):
        renderer = GpuLightingRenderer(**device, studio=_panel(), ray_scheduling='wavefront',
            lighting_resolution='adaptive', ray_budget=budget, reuse_lighting=True,
            reflection_cache=mode, rough_reflection_samples=samples, indirect_seed=47)
        with renderer.open_scene(scene) as session:
            _frame(session, 0)
            return _frame(session, 1, dx=.125)
    _, ref, _ = render('off')
    _, queued, info = render('queue_only')
    _equal(queued, ref)
    _no_reuse(info, 0)
    assert info['cache']['bytes'] == 32
    assert 0 < info['cache']['triangle_hits'] <= info['cache']['rays']


def test_queue_limits_do_not_restrict_ordinary_wavefront():
    options = dict(ray_scheduling='wavefront', reuse_lighting=True, rough_reflection_samples=8)
    GpuLightingRenderer(**options)
    for mode in (*MODES, 'queue_only'):
        with pytest.raises(ValueError, match='rough_reflection_samples'):
            GpuLightingRenderer(**options, reflection_cache=mode)


def test_static_transition_does_not_extend_the_lifetime_of_hit_lighting(device, tmp_path):
    scene = replace(corner(tmp_path), lights=())
    with _renderer(device, 'combined').open_scene(scene) as session:
        _frame(session, 0)
        _, _, moving = _frame(session, 1, dx=1./128.)
        assert moving['cache']['saved_shades'] > 0
        _, stopped, info = _frame(session, 2, dx=1./128.)
        _no_reuse(info)
        _, cold, _ = _frame(session, 2, dx=1./128., reset=True)
        _equal(stopped[..., 2, :], cold[..., 2, :])


def test_directional_light_change_invalidates_reflection_history(device, tmp_path, monkeypatch):
    import phymeo_rendering.gpu_lighting as lighting
    original = lighting._parameters
    def dim_light(*args, **kwargs):
        params = original(*args, **kwargs)
        for i in range(3):
            params.light_colors[0][i] *= .25
        return params
    scene = corner(tmp_path)
    studio = StudioLighting(environment_radiance=0., panel_strength=0.)
    with _renderer(device, 'combined', studio).open_scene(scene) as session:
        _, bright, _ = _frame(session, 0)
        monkeypatch.setattr(lighting, '_parameters', dim_light)
        _, dim, info = _frame(session, 1)
        assert not info['history_used']
        _no_reuse(info)
        _, fresh, _ = _frame(session, 1, reset=True)
        _equal(dim, fresh)
        assert np.abs(bright[..., 2, :3]-fresh[..., 2, :3]).max() > .001


def test_reflection_cache_rejects_a_stale_shader(device, tmp_path, monkeypatch):
    scene = corner(tmp_path)
    read_bytes = Path.read_bytes

    def missing_marker(path):
        data = read_bytes(path)
        if path.name.endswith('.cache.comp.spv'):
            assert b'PR_REFLECTION_CACHE_ABI\0' in data
            return data.replace(b'PR_REFLECTION_CACHE_ABI\0', b'XX_REFLECTION_CACHE_ABI\0')
        return data

    monkeypatch.setattr(Path, 'read_bytes', missing_marker)
    with pytest.raises(BackendUnavailableError, match='(?i)cache'):
        with _renderer(device, 'combined').open_scene(scene):
            pytest.fail('cache shader without its ABI marker was accepted')
