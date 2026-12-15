"""Secondary ray budgets for the opaque GPU lighting path."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from phymeo_rendering.assets import CoatedMaterial
from phymeo_rendering.backends import BackendUnavailableError
from phymeo_rendering.gpu_lighting import GpuLightingRenderer
from phymeo_rendering.studio import AreaEmitter, StudioLighting
from test_gpu_lighting import corner, device
import test_native_indirect_device as indirect


@pytest.mark.parametrize('value', ['auto', '', None, True, 1])
def test_invalid_ray_budget_is_rejected_before_open(value):
    with pytest.raises((ValueError, TypeError)):
        GpuLightingRenderer(ray_budget=value)


@pytest.mark.parametrize('samples,secondary', [(4, None), (16, 2), (64, 2), (64, 4)])
def test_adaptive_requires_room_to_reduce_the_secondary_grid(samples, secondary):
    with pytest.raises(ValueError):
        GpuLightingRenderer(ray_budget='adaptive', panel_samples=samples,
                            secondary_area_light_grid=secondary)


def test_budget_selection_does_not_require_a_device():
    for samples in (16, 64):
        for mode in ('full', 'adaptive'):
            GpuLightingRenderer(ray_budget=mode, panel_samples=samples)
    # The existing full and explicitly split modes remain valid.
    GpuLightingRenderer(panel_samples=4)
    GpuLightingRenderer(ray_budget='full', panel_samples=64, secondary_area_light_grid=2)


@pytest.mark.parametrize('samples', [16, 64])
def test_adaptive_secondary_light_preserves_primary_energy_and_reset(device, tmp_path, samples):
    scene = replace(corner(tmp_path), lights=())
    # The only light faces +X, illuminating the glossy floor and the diffuse
    # red wall at x=.6. With no sky, the diffuse delta measures actual bounce.
    lamp = AreaEmitter((-1.3, 0., .95), (0., .45, 0.), (0., 0., .30), (16.,) * 3)
    studio = StudioLighting(environment_radiance=0., emitters=(lamp,))
    shot = indirect.IndirectDevice().frame
    roi = np.s_[20:44, 24:42]  # Floor between the camera and the red wall.
    luma = np.array([.2126, .7152, .0722])

    def capture(mode):
        # Exercise the implicit default at 16 and explicit full at 64.
        options = {} if samples == 16 and mode == 'full' else dict(ray_budget=mode)
        renderer = GpuLightingRenderer(**device, studio=studio, panel_samples=samples,
                                       indirect_seed=47, rough_reflection_samples=4, **options)
        with renderer.open_scene(scene) as session:
            first = session.capture(*shot())
            layers = session.read_layers()
            stats = session.diagnostics()['lighting']
            assert stats['ray_budget'] == mode
            assert stats['primary_panel_samples'] == stats['glossy_panel_samples'] == samples
            assert stats['diffuse_panel_samples'] == (4 if mode == 'adaptive' else samples)
            assert np.isfinite(layers).all()
            np.testing.assert_array_equal(layers[roi][..., 2, 3], 1.)
            assert (layers[roi][..., 0, :3] @ luma).mean() > .01
            assert layers[roi][..., 1, 0].mean() > .001

            # Insert a full-height black blocker between lamp and receiver.
            # The receiver is still visible to the camera at the same depth.
            blocked = session.capture(*shot(1, block=-.5))
            assert session.diagnostics()['lighting']['history_used']
            assert (blocked[roi][..., :3] @ luma).mean() < .1 * (first[roi][..., :3] @ luma).mean()

            # Advance time so a rewind cannot silently perform this reset.
            replay = session.capture(*shot(2), reset=True)
            assert not session.diagnostics()['lighting']['history_used']
            np.testing.assert_allclose(replay, first, rtol=0, atol=2e-6)
            return layers, first[roi][..., :3] @ luma

    full, full_light = capture('full')
    adaptive, adaptive_light = capture('adaptive')
    # Direct radiance, depth, roughness, dense slot, normals and coverage.
    np.testing.assert_allclose(adaptive[..., 0, :3], full[..., 0, :3], rtol=2e-6, atol=2e-6)
    # The primary reflection, including secondary surface lighting, keeps
    # its original proposal count. Only diffuse paths may change.
    np.testing.assert_allclose(adaptive[..., 2, :3], full[..., 2, :3], rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(adaptive[..., :3, 3], full[..., :3, 3])
    np.testing.assert_array_equal(adaptive[..., 3, :], full[..., 3, :])

    # A renamed full shader would pass the energy check alone. Compare the
    # isolated indirect contribution before any spatial or temporal filtering.
    bounce = full[roi][..., 1, :3] @ luma
    reduced = adaptive[roi][..., 1, :3] @ luma
    assert np.max(np.abs(reduced - bounce)) > 1e-5
    np.testing.assert_allclose(reduced.mean(), bounce.mean(), rtol=.05, atol=0)
    np.testing.assert_allclose(adaptive_light.mean(), full_light.mean(), rtol=.05, atol=0)


@pytest.mark.parametrize('samples', [16, 64])
def test_clearcoat_visibility_is_per_emitter_and_sample(device, tmp_path, samples):
    scene = replace(corner(tmp_path), lights=())
    # Exercise all eight mask slots. Red panels behind the wall are fully
    # blocked over the ROI, but the last (green) panel is visible.
    lights = tuple(AreaEmitter(
        (1.3 if j < 7 else -.6, (j-3.5)*.08, 1.), (.24, 0., 0.), (0., -.25, 0.),
        (3., 0., 0.) if j < 7 else (0., 12., 0.)) for j in range(8))
    studio = StudioLighting(environment_radiance=0., emitters=lights)
    shot = indirect.IndirectDevice().frame()
    renderer = GpuLightingRenderer(**device, panel_samples=samples, studio=studio)
    roi = np.s_[18:46, 18:46]

    def reference(weight):
        # Matching F0 and roughness give the same direct response in both
        # layers. Only the analytic clearcoat transmission changes.
        floor = CoatedMaterial('white', (.04,)*3, 1., .4, coat_weight=weight, coat_roughness=.4)
        material_scene = replace(scene, materials=(floor, *scene.materials[1:]))
        with renderer.open_scene(material_scene) as session:
            session.capture(*shot)
            return session.read_layers()[roi][..., 0, :3]

    bare = reference(0.)
    coated = reference(1.)
    assert bare[..., 1].mean() > .001
    np.testing.assert_array_equal(coated[..., 0], 0.)
    y, x = np.mgrid[18:46, 18:46]
    cosine = 1. / np.sqrt(1. + ((x-31.5)**2 + (y-31.5)**2) / 60.**2)
    transmission = .96 * (1. - (1. - cosine)**5) * (1. - .04 - .96/21.)
    np.testing.assert_allclose(coated, bare*(1. + transmission[..., None]), rtol=2e-5, atol=1e-6)


@pytest.mark.parametrize('mode,stage', [('forward', 'frag'), ('compact', 'comp')])
def test_adaptive_rejects_mismatched_primary_grid(device, tmp_path, monkeypatch, mode, stage):
    scene = corner(tmp_path)
    read_bytes = Path.read_bytes

    def wrong_grid(path):
        suffix = f'_lighting_area4.{stage}.spv'
        if path.name.endswith(suffix):
            path = path.with_name(path.name.replace(suffix, f'_lighting_area8.{stage}.spv'))
        return read_bytes(path)

    monkeypatch.setattr(Path, 'read_bytes', wrong_grid)
    renderer = GpuLightingRenderer(**device, panel_samples=16, ray_budget='adaptive', ray_scheduling=mode)
    with pytest.raises(BackendUnavailableError, match='matching unsplit'):
        with renderer.open_scene(scene):
            pytest.fail('wrong grid accepted')
