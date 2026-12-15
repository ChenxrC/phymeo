"""Check scheduled secondary rays against the native compact integrator."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from phymeo_rendering.backends import BackendUnavailableError
from phymeo_rendering.gpu_lighting import GpuLightingRenderer
from phymeo_rendering.scene import Pose
from phymeo_rendering.studio import StudioLighting
from test_gpu_lighting import corner, device
from test_gpu_lighting_reuse import capture
import test_native_indirect_device as indirect


@pytest.mark.parametrize('resolution', [None, True, 0, '', 'auto', 'FULL'])
def test_wavefront_invalid_resolution_rejected_before_open(resolution):
    with pytest.raises(ValueError):
        GpuLightingRenderer(ray_scheduling='wavefront', lighting_resolution=resolution)


@pytest.mark.parametrize('mode', ['forward', 'depth', 'compact'])
def test_adaptive_resolution_requires_wavefront(mode):
    with pytest.raises(ValueError):
        GpuLightingRenderer(ray_scheduling=mode, lighting_resolution='adaptive')


def _compare(result, reference):
    rgba, layers, stats = result
    expected, raw, _ = reference
    assert stats['ray_scheduling'] == 'wavefront'
    assert stats['lighting_resolution'] == 'full'
    np.testing.assert_array_equal(layers[..., 2:, 3], raw[..., 2:, 3])
    np.testing.assert_allclose(layers, raw, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(rgba, expected, rtol=1e-5, atol=1e-5)


def test_split_grid_coat_and_empty_wave_queues(device, tmp_path):
    scene = corner(tmp_path)
    # Two distinct roughness lobes with the maximum sample count. The wall
    # spans x=512. Many tiles are all sky, including the first tile.
    shot = indirect.IndirectDevice().frame
    options = dict(**device, panel_samples=64, secondary_area_light_grid=2,
                   rough_reflection_samples=16, indirect_seed=47,
                   studio=StudioLighting(environment_radiance=.125, panel_strength=.05))

    def render(mode):
        with GpuLightingRenderer(**options, ray_scheduling=mode).open_scene(scene) as session:
            for i in range(3):
                frame, camera = shot(i)
                camera = replace(camera, width=519, height=73, cx_px=491.5, cy_px=35.5)
                if i == 1:
                    camera = replace(camera, world_pose=Pose((-20., 0., 2.)))
                result = capture(session, (frame, camera), reset=True, spatial=0., temporal=0., aa=0.)
                image, layers, stats = result
                assert stats['tiles'] > 1
                if i == 0:
                    first = result
                    np.testing.assert_array_equal(layers[35, [461, 509], 3, 3], 0.)
                    np.testing.assert_array_equal(layers[35, 510:, 2, 3], 2.)
                    for lobe in (1, 2):
                        assert np.abs(layers[:, 462:509, lobe, :3]).max() > 1e-4
                elif i == 1:
                    np.testing.assert_array_equal(image[..., :3], .125)
                    np.testing.assert_array_equal(layers[..., 1:, :], 0.)
                else:
                    # The same session must clear and refill the ray queues.
                    np.testing.assert_allclose(layers, first[1], rtol=1e-5, atol=1e-5)
            return first

    reference = render('compact')
    _compare(render('wavefront'), reference)


def test_wavefront_reuse_two_lenses_and_disocclusion(device, tmp_path):
    scene = corner(tmp_path)
    shot = indirect.IndirectDevice().frame
    options = dict(**device, ray_budget='adaptive', reuse_lighting=True, panel_samples=16,
                   studio=StudioLighting(environment_radiance=.125, panel_strength=.05))

    def sequence(mode):
        frames = []
        with GpuLightingRenderer(**options, ray_scheduling=mode).open_scene(scene) as session:
            for i, wall in enumerate((.6, .6, 10., .6)):
                frame, camera = shot(i, wall=wall)
                lenses = camera, replace(camera, cx_px=camera.cx_px + .25)
                result = capture(session, (frame, camera), lens_cameras=lenses, reset=i == 3)
                image, layers, stats = result
                assert stats['samples'] == 2
                assert stats['reuse_active'] == (i in (1, 2))
                if i == 1:
                    assert stats['reused_pixels'] > 0
                    np.testing.assert_array_equal(layers[20:44, 52:60, 2, 3], 2.)
                elif i == 2:
                    np.testing.assert_array_equal(layers[20:44, 52:60, 2, 3], 1.)
                    np.testing.assert_array_equal(image[20:44, 52:60, 3], 0.)
                elif i == 3:
                    assert not stats['history_used']
                    np.testing.assert_allclose(image, frames[0][0], rtol=1e-5, atol=1e-5)
                frames.append(result)
        return frames

    reference = sequence('compact')
    for actual, expected in zip(sequence('wavefront'), reference):
        _compare(actual, expected)


def test_adaptive_resolution_preserves_mixed_edges_and_reflections(device, tmp_path):
    # A rough uncoated receiver with a nearby red wall. The wall only
    # illuminates the floor indirectly. A black blocker removes the fill.
    scene = indirect.IndirectDevice().fixture(tmp_path)
    options = dict(**device, ray_scheduling='wavefront', panel_samples=16,
                   studio=StudioLighting(environment_radiance=0., panel_strength=0.))
    shot = indirect.IndirectDevice().frame

    def sequence(resolution):
        frames = []
        renderer = GpuLightingRenderer(**options, lighting_resolution=resolution)
        with renderer.open_scene(scene) as session:
            for i, block in enumerate((10., .3)):
                frame, camera = shot(i, block=block)
                # The floor crosses y=512, including a final unpaired row.
                camera = replace(camera, width=65, height=517, cx_px=32.5, cy_px=493.5)
                _, layers, stats = capture(session, (frame, camera), reset=True,
                                           spatial=0., temporal=0., aa=0.)
                assert stats['lighting_resolution'] == resolution
                frames.append(layers)
        return frames

    reference = sequence('full')
    adaptive = sequence('adaptive')
    for layers, raw in zip(adaptive, reference):
        # Only diffuse RGB is eligible for reduced spatial sampling.
        np.testing.assert_allclose(layers[..., [0, 2, 3], :], raw[..., [0, 2, 3], :], rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(layers[..., 1, 3], raw[..., 1, 3])
        edge = raw[..., 3, 3] == 0.
        assert edge[493, 2] and not edge[493, 8]
        np.testing.assert_allclose(layers[edge], raw[edge], rtol=1e-5, atol=1e-5)
    # A disabled specialization could otherwise satisfy every guard by
    # silently tracing all pixels. The smooth floor must actually share GI.
    assert np.any(adaptive[0][..., 1, :3] != reference[0][..., 1, :3])
    floor = np.s_[479:509, 12:33, 1, 0]
    lit, blocked = (float(layer[floor].mean()) for layer in adaptive)
    assert lit > .01 and blocked < .1 * lit
    np.testing.assert_allclose(lit, reference[0][floor].mean(), rtol=.1, atol=1e-5)


def test_wavefront_rejects_compact_trace_binary(device, tmp_path, monkeypatch):
    scene = corner(tmp_path)
    read_bytes = Path.read_bytes

    def wrong_stage(path):
        if path.name.endswith('.wave.comp.spv'):
            path = path.with_name(path.name.replace('.wave.comp.spv', '.comp.spv'))
        return read_bytes(path)

    monkeypatch.setattr(Path, 'read_bytes', wrong_stage)
    renderer = GpuLightingRenderer(**device, ray_scheduling='wavefront')
    with pytest.raises(BackendUnavailableError, match='wavefront shader mismatch'):
        with renderer.open_scene(scene):
            pytest.fail('ordinary trace shader accepted as wavefront')
