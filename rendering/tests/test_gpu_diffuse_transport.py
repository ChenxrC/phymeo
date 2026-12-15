"""Wavefront diffuse transport, measured in raw layers before denoising."""
from dataclasses import replace

import numpy as np
import pytest

from phymeo_rendering.gpu_lighting import GpuLightingRenderer
from phymeo_rendering.studio import StudioLighting
from test_gpu_lighting import corner, device
from test_gpu_lighting_reuse import capture
from test_gpu_secondary_budget import _panel
import test_native_indirect_device as indirect


def _options(**changes):
    return dict(ray_scheduling='wavefront', reuse_lighting=True, reflection_cache='queue_only',
                ray_budget='balanced', panel_samples=16, indirect_seed=47, studio=_panel()) | changes


@pytest.mark.parametrize('key', ('diffuse_scheduling', 'diffuse_reuse'))
@pytest.mark.parametrize('invalid', (None, True, 1, '', 'auto', 'SPLIT'))
def test_invalid_diffuse_settings_are_rejected_before_open(key, invalid):
    with pytest.raises((TypeError, ValueError), match=key):
        GpuLightingRenderer(**_options(**{key: invalid}))


@pytest.mark.parametrize('changes', [
    dict(diffuse_scheduling='split'),
    dict(diffuse_reuse='aperture'),
    dict(diffuse_reuse='adaptive'),
    dict(diffuse_reuse='interleaved'),
    dict(diffuse_scheduling='split', diffuse_reuse='adaptive'),
    dict(diffuse_scheduling='split', diffuse_reuse='interleaved'),
])
def test_diffuse_modes_require_wavefront_queues_and_reuse(changes):
    for invalid in (dict(reflection_cache='off'), dict(reuse_lighting=False),
                    dict(ray_scheduling='forward'), dict(ray_scheduling='depth'),
                    dict(ray_scheduling='compact')):
        with pytest.raises(ValueError):
            GpuLightingRenderer(**_options(**changes, **invalid))
    for cache in ('queue_only', 'temporal', 'hits', 'combined'):
        GpuLightingRenderer(**_options(**changes, reflection_cache=cache))
    # The ordinary, no-history renderer keeps its original defaults.
    GpuLightingRenderer(diffuse_scheduling='fused', diffuse_reuse='standard')


def _shot(session, tick, *, offset=None, jitter=0., wall=.6, block=10., **options):
    frame, cam = indirect.IndirectDevice().frame(tick, wall=wall, block=block)
    cam = replace(cam, cx_px=cam.cx_px + jitter)
    lenses = (cam,) if offset is None else (cam, replace(cam, cx_px=cam.cx_px + offset))
    return capture(session, (frame, cam), lens_cameras=lenses, jitter=(jitter, 0.), **options)


def test_paired_budget_does_not_store_half_panel_estimates():
    for cache in ('off', 'temporal', 'hits', 'combined'):
        with pytest.raises(ValueError, match='queue_only'):
            GpuLightingRenderer(**_options(ray_budget='paired', reflection_cache=cache))


def test_paired_glossy_panel_diagonals_restore_quadrature(device, tmp_path):
    scene = replace(corner(tmp_path), lights=())

    def render(budget):
        with GpuLightingRenderer(**device, **_options(ray_budget=budget)).open_scene(scene) as session:
            raw = []
            for offsets in ((0.,), (0., 0.), (0., .75), (0., 2., 4.)):
                _motion(session, 0, offsets, shift=0., reset=True)
                _, layers, info = _motion(session, 1, offsets)
                assert info['glossy_panel_sample_range'] == ((2 if budget == 'paired' else 4), 16)
                raw.append(layers)
            return raw

    control = render('balanced')
    result = render('paired')
    for i in (0, 1, 3):
        _equal(result[i], control[i])
    # Separated lens samples evaluate distinct positions. Primary lighting
    # and diffuse transport are unchanged, only reflected light may differ.
    _equal(result[2][..., (0, 1, 3), :], control[2][..., (0, 1, 3), :])
    assert np.any(np.abs(result[2][..., 2, :3] - control[2][..., 2, :3]) > 1.e-6)


def _equal(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-6, atol=2e-6)


def _same_non_diffuse(actual, expected):
    _equal(actual[..., (0, 2, 3), :], expected[..., (0, 2, 3), :])
    np.testing.assert_array_equal(actual[..., 1, 3], expected[..., 1, 3])


@pytest.mark.parametrize('budget, grid, rays, offset, cache, resolution', [
    ('full', 16, 1, None, 'queue_only', 'full'),
    ('adaptive', 64, 2, .25, 'combined', 'full'),
    ('adaptive_glossy', 16, 3, None, 'hits', 'adaptive'),
    ('adaptive_indirect', 16, 4, .25, 'temporal', 'adaptive'),
    ('balanced', 64, 4, .125, 'queue_only', 'full'),
])
def test_split_second_hit_matches_fused_raw_transport(
        device, tmp_path, budget, grid, rays, offset, cache, resolution):
    # The coated floor and red wall exercise independent roughnesses, panel
    # visibility masks, terminal hits, sky misses and nonzero signed deltas.
    scene = replace(corner(tmp_path), lights=())

    def render(schedule):
        options = _options(diffuse_scheduling=schedule, ray_budget=budget, panel_samples=grid,
                           rough_reflection_samples=rays, reflection_cache=cache,
                           lighting_resolution=resolution)
        with GpuLightingRenderer(**device, **options).open_scene(scene) as session:
            image, raw, stats = _shot(session, 0, offset=offset, spatial=0., temporal=0., aa=0.)
            assert stats['diffuse_scheduling'] == schedule
            assert stats['diffuse_reuse'] == 'standard'
            assert stats['samples'] == (1 if offset is None else 2)
            assert not stats['history_used']
            return image, raw

    reference, original = render('fused')
    image, split = render('split')
    assert original[20:44, 24:42, 1, 0].mean() > .001
    _equal(split[..., 1, :3], original[..., 1, :3])
    _same_non_diffuse(split, original)
    _equal(image, reference)


@pytest.mark.parametrize('mode', ['aperture', 'adaptive', 'interleaved'])
def test_aperture_reuses_only_compatible_diffuse_samples(device, tmp_path, mode):
    # Small parallax preserves the first lens's surface for much of the floor.
    # A four-pixel displacement no longer maps to the same pixel-seeded rays.
    scene = replace(corner(tmp_path), lights=())

    def render(reuse):
        with GpuLightingRenderer(**device, **_options(diffuse_reuse=reuse)).open_scene(scene) as session:
            _, single, _ = _shot(session, 0)
            _, near, info = _shot(session, 1, offset=.25)
            assert info['diffuse_reuse'] == reuse
            assert not info['history_used']  # Lens count changed.
            _, far, _ = _shot(session, 2, offset=4., reset=True)
            _, disabled, info = _shot(session, 3, offset=.25, temporal=0.)
            assert not info['reuse_active']
            _, replay, info = _shot(session, 4, offset=.25, reset=True)
            assert not info['history_used']
            _equal(replay, near)
            return single, near, far, disabled

    single, exact, wide, _ = render('standard')
    first, shared, fallback, disabled = render(mode)
    _equal(first, single)
    _same_non_diffuse(shared, exact)
    _equal(fallback, wide)
    _equal(disabled, exact)
    mixed = exact[..., 3, 3] == 0.
    assert np.any(mixed)
    _equal(shared[mixed], exact[mixed])
    # A pass-through implementation would not share any of the changed rays.
    roi = np.s_[20:44, 24:42, 1, :3]
    changed = np.max(abs(exact[roi] - single[roi]), axis=-1) > 1e-5
    reused = np.max(abs(shared[roi] - single[roi]), axis=-1) < 2e-6
    assert np.count_nonzero(changed & reused) > 0
    assert np.abs(shared[roi] - exact[roi]).mean() < .05 * np.abs(exact[roi]).mean()


def test_adaptive_expands_only_subpixel_temporal_reuse(device, tmp_path):
    # Opposite jitter offsets shift the actual sample by .9 px while the
    # nominal point and seed remain unchanged. Use a single lens to isolate
    # the temporal gate from the within-frame aperture path.
    scene = corner(tmp_path)
    studio = StudioLighting(environment_radiance=0., panel_strength=0.)
    floor = np.s_[20:44, 16:36]

    def sequence(mode):
        options = _options(diffuse_reuse=mode, studio=studio)
        with GpuLightingRenderer(**device, **options).open_scene(scene) as session:
            _, cold, _ = _shot(session, 0, jitter=-.45)
            _, warm, info = _shot(session, 1, jitter=.45)
            assert info['reuse_active']
            _, fresh, reset = _shot(session, 2, jitter=.45, reset=True)
            assert not reset['history_used']
            return cold, warm, info['reused_pixels'], fresh

    _, _, ordinary, ref = sequence('aperture')
    previous, warm, expanded, fresh = sequence('adaptive')
    assert expanded > ordinary
    _equal(fresh, ref)
    _equal(warm[..., (0, 2), :], fresh[..., (0, 2), :])
    # read_layers() normalizes the guide's reuse sentinel before exposing it.
    # Identify copied samples by matching nonconstant raw values instead.
    old = previous[floor][..., 1, :3]
    changed = np.max(abs(old - fresh[floor][..., 1, :3]), axis=-1) > 1e-5
    copied = np.max(abs(old - warm[floor][..., 1, :3]), axis=-1) < 2e-6
    assert np.count_nonzero(changed & copied) > 0


def test_adaptive_shadow_change_and_indirect_only_refresh(device, tmp_path):
    # A horizontal directional light illuminates only the red wall. Moving a
    # blocker changes the floor's incoming bounce without any direct signal
    # on the floor, so reuse must end by the next refresh.
    scene = corner(tmp_path)
    studio = StudioLighting(environment_radiance=0., panel_strength=0.)
    options = _options(diffuse_reuse='adaptive', studio=studio)
    floor = np.s_[20:44, 16:36]
    with GpuLightingRenderer(**device, **options).open_scene(scene) as session:
        _, lit, _ = _shot(session, 0)
        _, stable, info = _shot(session, 1)
        assert info['reused_pixels'] > 0
        _equal(stable, lit)
        _shot(session, 2, block=.3)
        _, refreshed, _ = _shot(session, 3, block=.3)
        _, fresh, _ = _shot(session, 4, block=.3, reset=True)
        _equal(lit[floor][..., 0, :], fresh[floor][..., 0, :])
        red = lit[floor][..., 1, 0].mean()
        assert red > .01
        assert fresh[floor][..., 1, 0].mean() < .1*red
        _equal(refreshed[floor], fresh[floor])


def test_two_lens_direct_shadow_invalidates_both_reuse_paths(device, tmp_path):
    scene = replace(corner(tmp_path), lights=())
    options = _options(diffuse_reuse='adaptive')
    floor = np.s_[20:44, 24:42]
    with GpuLightingRenderer(**device, **options).open_scene(scene) as session:
        _, lit, _ = _shot(session, 0, offset=.125)
        _, blocked, _ = _shot(session, 1, offset=.125, block=-.5, wall=10.)
        _, fresh, _ = _shot(session, 2, offset=.125, block=-.5, wall=10., reset=True)
        assert lit[floor][..., 0, 0].mean() > .01
        assert lit[floor][..., 1, 0].mean() > .001
        assert fresh[floor][..., 0, 0].mean() < .1 * lit[floor][..., 0, 0].mean()
        _equal(blocked[floor], fresh[floor])
        np.testing.assert_array_equal(lit[20:44, 52:60, 2, 3], 2.)
        np.testing.assert_array_equal(blocked[20:44, 52:60, 2, 3], 1.)
        _equal(blocked[20:44, 52:60], fresh[20:44, 52:60])


@pytest.mark.parametrize("width,height,submissions", [(519, 65, 1), (1025, 769, 1), (1025, 897, 2)])
def test_split_bounds_submissions_and_counts_all_edge_tiles(device, tmp_path, width, height, submissions):
    frame, camera = indirect.IndirectDevice().frame()
    camera = replace(camera, width=width, height=height, cx_px=width - 23.5, cy_px=height - 27.5)
    scene = corner(tmp_path)

    def render(schedule):
        options = _options(diffuse_scheduling=schedule, timing='stages')
        with GpuLightingRenderer(**device, **options).open_scene(scene) as session:
            result = np.empty((height, width, 4), np.float32)
            assert session.capture(frame, camera, reset=True, out=result) is result
            info = session.last_timing()
            assert info['submissions'] == session.diagnostics()['lighting']['tiles']
            for stage in ('direct', 'shade', 'resolve'):
                assert info['calls'][stage] == ((width + 127) // 128) * ((height + 127) // 128)
            return result, info['submissions']

    reference, tiles = render('fused')
    assert tiles == ((width + 511) // 512) * ((height + 511) // 512)
    actual, tiles = render('split')
    assert tiles == submissions
    _equal(actual, reference)


def _dim_floor(tmp_path):
    # Red illumination is visible on this neutral receiver only via a bounce.
    scene = corner(tmp_path)
    dim = replace(scene.materials[0], base_color=(.15,)*3)
    return replace(scene, materials=(dim, *scene.materials[1:]))


def _motion(session, tick, offsets, *, shift=4.375, **options):
    frame, camera = indirect.IndirectDevice().frame(tick)
    # Actual motion beyond the old tap's search area. The fractional part
    # ensures that the floor silhouette contains mixed MSAA pixels.
    camera = replace(camera, cx_px=camera.cx_px + shift)
    lenses = tuple(replace(camera, cx_px=camera.cx_px + x) for x in offsets)
    return capture(session, (frame, camera), lens_cameras=lenses, **options)


def _moving_layers(device, scene, offsets, **changes):
    studio = StudioLighting(environment_radiance=0., panel_strength=0.)
    with GpuLightingRenderer(**device, **_options(studio=studio, **changes)).open_scene(scene) as session:
        _, cold, _ = _motion(session, 0, offsets, shift=0.)
        _, warm, stats = _motion(session, 1, offsets)
        assert stats['reuse_active'] and stats['samples'] == len(offsets)
        assert stats['diffuse_reuse'] == changes.get('diffuse_reuse', 'standard')
        return cold, warm


def test_two_lens_motion_keeps_original_default(device, tmp_path):
    scene = _dim_floor(tmp_path)
    implicit = _moving_layers(device, scene, (0., 4.))
    explicit = _moving_layers(device, scene, (0., 4.), diffuse_reuse='standard',
                              diffuse_scheduling='fused')
    for actual, expected in zip(implicit, explicit):
        _equal(actual, expected)


@pytest.mark.parametrize('offsets', [(0.,), (0., 4., -4.)])
def test_interleaving_needs_exactly_two_lenses(device, tmp_path, offsets):
    # Without an exact pair a subset would lose half the angular samples.
    scene = _dim_floor(tmp_path)
    exact = _moving_layers(device, scene, offsets, diffuse_reuse='adaptive')
    paired = _moving_layers(device, scene, offsets, diffuse_reuse='interleaved')
    for actual, expected in zip(paired, exact):
        _equal(actual, expected)


def test_coincident_lens_pair_restores_all_strata_including_edges(device, tmp_path):
    scene = _dim_floor(tmp_path)
    _, exact = _moving_layers(device, scene, (0., 0.), diffuse_reuse='standard')
    _, paired = _moving_layers(device, scene, (0., 0.), diffuse_reuse='interleaved')
    mixed = (exact[..., 3, 3] == 0.) & (np.abs(exact[..., 1, :3]).max(axis=-1) > 1e-5)
    assert mixed.any()
    _same_non_diffuse(paired, exact)
    # The second lens must evaluate the complementary directions. Copying
    # the first lens's partial estimate would fail even on a smooth floor.
    _equal(paired[mixed, 1, :3], exact[mixed, 1, :3])
    _equal(paired[..., 1, :3], exact[..., 1, :3])


def test_interleaved_motion_only_changes_low_contribution_diffuse(device, tmp_path):
    # The two offset views now sample different points. This case distinguishes
    # a real interleaved implementation from silently tracing both full sets.
    offsets = (0., 4.)
    dim = _dim_floor(tmp_path)
    cold, exact = _moving_layers(device, dim, offsets, diffuse_reuse='adaptive')
    first, paired = _moving_layers(device, dim, offsets, diffuse_reuse='interleaved')
    _equal(first, cold)
    _same_non_diffuse(paired, exact)
    floor = np.s_[20:44, 20:46, 1, 0]
    assert exact[floor].mean() > .001
    assert np.count_nonzero(np.abs(paired[floor] - exact[floor]) > 1e-5) > 10
    np.testing.assert_allclose(paired[floor].mean(), exact[floor].mean(), rtol=.10, atol=0.)

    # An interior patch of the bright receiver stays at the full ray budget.
    # Keep this crop away from the two triangles' shared edge in both views.
    bright = replace(dim.materials[0], base_color=(.85,)*3)
    scene = replace(dim, materials=(bright, *dim.materials[1:]))
    _, full = _moving_layers(device, scene, offsets, diffuse_reuse='adaptive')
    _, protected = _moving_layers(device, scene, offsets, diffuse_reuse='interleaved')
    interior = np.s_[13:19, 34:44, 1, :3]
    assert full[interior].max() > .001
    _equal(protected[interior], full[interior])


@pytest.mark.parametrize('offsets', [(0., 0.), (0., 4.)])
def test_interleaved_stops_refreshes_and_resets(device, tmp_path, offsets):
    scene = _dim_floor(tmp_path)
    options = _options(diffuse_reuse='interleaved',
                       studio=StudioLighting(environment_radiance=0., panel_strength=0.))
    with GpuLightingRenderer(**device, **options).open_scene(scene) as session:
        _, initial, _ = _motion(session, 0, offsets)
        _, still, _ = _motion(session, 1, offsets)
        _equal(still, initial)
        _motion(session, 2, offsets, shift=0.)
        _motion(session, 3, offsets)
        # At most one previous raw estimate can remain in circulation.
        _motion(session, 4, offsets)
        _, settled, _ = _motion(session, 5, offsets)
        _equal(settled, initial)
        # A wide baseline makes using stale half-sets after a cut observable.
        offsets = (0., 4.)
        _, reference, _ = _motion(session, 6, offsets, reset=True)
        _motion(session, 7, offsets, shift=0.)
        _, disabled, info = _motion(session, 8, offsets, temporal=0.)
        assert not info['reuse_active']
        _equal(disabled, reference)
        _motion(session, 9, offsets, shift=0.)
        _, reset, info = _motion(session, 10, offsets, reset=True)
        assert not info['history_used']
        _equal(reset, reference)
