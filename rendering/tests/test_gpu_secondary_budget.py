"""Wavefront hit-lighting budgets. Compare raw lobes before reconstruction."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from phymeo_rendering.backends import BackendUnavailableError
from phymeo_rendering.gpu_lighting import GpuLightingRenderer
from phymeo_rendering.scene import Pose
from phymeo_rendering.studio import AreaEmitter, StudioLighting
from test_gpu_lighting import corner, device
from test_gpu_lighting_reuse import capture
import test_native_indirect_device as indirect


BUDGETS = ('adaptive_glossy', 'adaptive_indirect', 'balanced')


@pytest.mark.parametrize('budget', BUDGETS)
def test_secondary_budgets_require_wavefront_and_an_unsplit_grid(budget):
    for scheduler in ('forward', 'depth', 'compact'):
        with pytest.raises(ValueError, match='wavefront'):
            GpuLightingRenderer(ray_budget=budget, ray_scheduling=scheduler)
    for samples, secondary in ((4, None), (16, 2), (64, 4)):
        with pytest.raises(ValueError, match='primary samples'):
            GpuLightingRenderer(ray_scheduling='wavefront', ray_budget=budget,
                                panel_samples=samples, secondary_area_light_grid=secondary)
    for samples, secondary in ((16, None), (64, 8)):
        GpuLightingRenderer(ray_scheduling='wavefront', ray_budget=budget,
                            panel_samples=samples, secondary_area_light_grid=secondary)


def _panel():
    # Faces +X, lighting both the red wall and its reflection in the floor.
    lamp = AreaEmitter((-1.3, 0., .95), (0., .45, 0.), (0., 0., .30), (16.,) * 3)
    return StudioLighting(environment_radiance=0., emitters=(lamp,))


@pytest.mark.parametrize('samples', [16, 64])
def test_secondary_budgets_are_independent_and_replayable(device, tmp_path, samples):
    scene = replace(corner(tmp_path), lights=())
    shot = indirect.IndirectDevice().frame
    options = dict(**device, ray_scheduling='wavefront', panel_samples=samples,
                   reuse_lighting=True, indirect_seed=47, studio=_panel())
    floor = np.s_[20:44, 24:42]
    raw = {}
    for mode in ('adaptive', *BUDGETS):
        renderer = GpuLightingRenderer(**options, ray_budget=mode)
        with renderer.open_scene(scene) as session:
            initial, layers, stats = capture(session, shot())
            raw[mode] = layers
            assert stats['ray_budget'] == mode
            assert stats['primary_panel_samples'] == samples
            glossy = mode in ('adaptive_glossy', 'balanced')
            diffuse = mode in ('adaptive_indirect', 'balanced')
            assert stats['diffuse_panel_samples'] == (2 if diffuse else 4)
            assert stats['diffuse_brdf_samples_per_panel'] == (2 if diffuse else 8)
            if mode != 'adaptive':
                assert session.diagnostics()['area_light_budget']['diffuse_brdf_samples_per_panel'] == (
                    stats['diffuse_brdf_samples_per_panel'])
            if glossy:
                assert stats['glossy_panel_samples'] is None
                assert stats['glossy_panel_sample_range'] == (4, samples)
            else:
                assert stats['glossy_panel_samples'] == samples
            # Identical input and a fixed seed must select identical nodes
            # regardless of queue packing, reuse phase and invocation order.
            _, warm, stats = capture(session, shot(1))
            assert stats['reuse_active'] and stats['reused_pixels'] > 0
            np.testing.assert_allclose(warm, layers, atol=2e-6, rtol=2e-6)
            # A black wall now separates the emitter from the floor. Depth
            # and receiver IDs are unchanged, but the old light is invalid.
            shadow, blocked, _ = capture(session, shot(2, block=-.5))
            np.testing.assert_array_equal(blocked[floor][..., 2, 3], 1.)
            np.testing.assert_array_equal(blocked[floor][..., 0, 3], layers[floor][..., 0, 3])
            assert initial[floor][..., :3].mean() > .01
            assert shadow[floor][..., :3].mean() < .1 * initial[floor][..., :3].mean()
            replay, fresh, stats = capture(session, shot(3), reset=True)
            assert not stats['history_used'] and not stats['reuse_active']
            np.testing.assert_allclose(fresh, layers, rtol=2e-6, atol=2e-6)
            np.testing.assert_allclose(replay, initial, rtol=2e-6, atol=2e-6)

    ref = raw['adaptive']
    for mode in BUDGETS:
        # Direct radiance, depth, roughness, slot, normals and MSAA reliability.
        np.testing.assert_allclose(raw[mode][..., 0, :3], ref[..., 0, :3], rtol=2e-6, atol=2e-6)
        np.testing.assert_array_equal(raw[mode][..., :3, 3], ref[..., :3, 3])
        np.testing.assert_array_equal(raw[mode][..., 3, :], ref[..., 3, :])
    for lobe, enabled, disabled in ((1, 'adaptive_indirect', 'adaptive_glossy'),
                                    (2, 'adaptive_glossy', 'adaptive_indirect')):
        # Each switch must have a measurable effect on its own transport and
        # compose exactly with the other, independently of the denoiser.
        baseline = ref[..., lobe, :3]
        updated = raw[enabled][..., lobe, :3]
        assert np.abs(updated - baseline).max() > 1e-5
        np.testing.assert_allclose(raw[disabled][..., lobe, :3], baseline, rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(raw['balanced'][..., lobe, :3], updated, rtol=2e-6, atol=2e-6)

    # No sky contributes. This channel is the bright red diffuse bounce.
    # Omitting the subset probability correction would halve its energy.
    red = ref[floor][..., 1, 0].mean()
    assert red > .001
    np.testing.assert_allclose(raw['balanced'][floor][..., 1, 0].mean(), red, rtol=.05, atol=0.)


def test_polished_reflector_retains_full_panel_quadrature(device, tmp_path):
    scene = corner(tmp_path)
    polished = replace(scene.materials[0], roughness=.06, coat_roughness=.06)
    scene = replace(scene, lights=(), materials=(polished, *scene.materials[1:]))
    shot = indirect.IndirectDevice().frame()

    def reflection(budget):
        renderer = GpuLightingRenderer(**device, studio=_panel(), ray_scheduling='wavefront',
                                       ray_budget=budget, panel_samples=16)
        with renderer.open_scene(scene) as session:
            _, layers, _ = capture(session, shot)
            return layers[..., 2, :3][layers[..., 2, 3] == 1.]

    expected = reflection('adaptive')
    assert expected[..., 0].max() > .001
    np.testing.assert_allclose(reflection('adaptive_glossy'), expected, atol=2e-6, rtol=2e-6)


def test_glossy_banks_share_one_tile_without_mixing_surfaces(device, tmp_path):
    scene = corner(tmp_path)
    mirror = replace(scene.materials[0], id='polished', roughness=.06, coat_roughness=.06)
    low = replace(scene.instances[0], local_pose=Pose((0., -1., 0.)))
    high = replace(low, id=4, material_id=mirror.id, local_pose=Pose((0., 1., 0.)))
    scene = replace(scene, lights=(), materials=(*scene.materials, mirror),
                    instances=(low, *scene.instances[1:], high))
    shot = indirect.IndirectDevice().frame()

    def layers(mode):
        renderer = GpuLightingRenderer(**device, studio=_panel(), ray_scheduling='wavefront',
                                       ray_budget=mode, panel_samples=16)
        with renderer.open_scene(scene) as session:
            return capture(session, shot)[1]

    ref, split = layers('adaptive'), layers('adaptive_glossy')
    # MSAA retains the first sample's ID even when the wall covers other
    # samples. Compare all non-glossy layers everywhere, but identify a
    # single material's reflection only where the guide is reliable.
    np.testing.assert_array_equal(ref[..., 2, 3], split[..., 2, 3])
    np.testing.assert_allclose(ref[..., (0, 1, 3), :], split[..., (0, 1, 3), :], atol=2e-6, rtol=2e-6)
    rough, sharp = ((ref[..., 2, 3] == slot) & (ref[..., 3, 3] == 1.) for slot in (1., 4.))
    assert rough.sum() > 500 and sharp.sum() > 500
    assert ref[sharp][:, 2, 0].max() > .001
    np.testing.assert_allclose(ref[sharp], split[sharp], atol=2e-6, rtol=2e-6)
    assert np.abs(ref[rough][:, 2, :3] - split[rough][:, 2, :3]).max() > 1e-5


def test_balanced_rejects_a_wave_shader_without_the_budget_marker(device, tmp_path, monkeypatch):
    scene = corner(tmp_path)
    read_bytes = Path.read_bytes

    def missing_marker(path):
        data = read_bytes(path)
        if path.name.endswith('.wave.comp.spv'):
            assert b'PR_LIGHTING_BUDGET\0' in data
            return data.replace(b'PR_LIGHTING_BUDGET\0', b'XX_LIGHTING_BUDGET\0')
        return data

    monkeypatch.setattr(Path, 'read_bytes', missing_marker)
    renderer = GpuLightingRenderer(**device, ray_scheduling='wavefront', ray_budget='balanced')
    with pytest.raises(BackendUnavailableError, match='secondary lighting budgets'):
        with renderer.open_scene(scene):
            pytest.fail('wave shader without the requested budget was accepted')
