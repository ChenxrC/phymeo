"""Opt-in MRT, on-device filtering and temporal tests for an actual Vulkan slot."""
from contextlib import closing
from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import pytest

from phymeo_rendering.assets import CoatedMaterial
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.gpu_lighting import GpuLightingRenderer, _motion, _projectors
from phymeo_rendering.outputs import Channel
from phymeo_rendering.scene import Pose
from phymeo_rendering.pipeline import CaptureRequest, RenderPath
from phymeo_rendering.studio import StudioLighting
import test_native_indirect_device as indirect


@pytest.fixture
def device():
    if not os.getenv('PHYMEO_NATIVE_LIGHTING_DLL'):
        pytest.skip('set PHYMEO_NATIVE_LIGHTING_DLL for the lighting GPU tests')
    library = Path(os.environ['PHYMEO_NATIVE_LIGHTING_DLL'])
    return dict(library_path=library, shader_directory=library.parent,
                device_index=int(os.getenv('PHYMEO_NATIVE_DEVICE_INDEX', '1')),
                validation=os.getenv('PHYMEO_NATIVE_VALIDATION') == '1')


def renderer(device, studio):
    return GpuLightingRenderer(**device, studio=studio, panel_samples=4, rough_reflection_samples=4)


def corner(root):
    # The red wall receives a grazing directional light. Its floor reflection
    # adds red while blocking part of the neutral sky in the other channels.
    scene = indirect.IndirectDevice().fixture(root)
    floor = CoatedMaterial('white', (.65,) * 3, 0., .34, coat_weight=.5, coat_roughness=.135)
    # A float cannot safely represent this user ID. The guide needs dense slot 1.
    instance = replace(scene.instances[0], id=2**24 + 1)
    return replace(scene, materials=(floor, *scene.materials[1:]),
                   instances=(instance, *scene.instances[1:]))


def srgb8(linear):
    x = np.clip(linear, 0., 1.)
    return np.rint(255. * np.where(x <= .0031308, 12.92*x, 1.055*x**(1./2.4)-.055))


def test_motion_uses_dense_slots_column_major_and_forward_depth(tmp_path):
    scene = corner(tmp_path)
    shot = indirect.IndirectDevice().frame
    old = _projectors(scene, *shot())
    frame, camera = shot(1, wall=.4)
    camera = replace(camera, world_pose=Pose((.1, -.2, 2.5)), fx_px=50., fy_px=56.,
                     cx_px=32.25, cy_px=31.75)
    new = _projectors(scene, frame, camera)
    matrices = _motion(old, new)
    assert matrices.shape == (3, 4, 4) and matrices.dtype == np.float32
    assert matrices.flags.c_contiguous
    # Two points share current XY=(.4, 0). The floor is fixed at z=0, but
    # the wall point at z=.5 came from x=.6. The camera also changed pose.
    for slot, z, previous_u in [(0, 0., 44.), (1, .5, 56.)]:
        depth = 2.5 - z
        point = [32.25*depth + 50*.3, 31.75*depth - 56*.2, depth, 1.]
        u, v, d, _ = matrices[slot].T @ point
        np.testing.assert_allclose([u/d, v/d, d], [previous_u, 32., 2.-z], atol=1e-5)


def test_single_pass_reconstructs_all_three_legacy_captures(device, tmp_path):
    scene = corner(tmp_path)
    frame, camera = indirect.IndirectDevice().frame()
    studio = StudioLighting(environment_radiance=.125, panel_strength=.05)
    with renderer(device, studio).open_scene(scene) as session:
        rgba = session.capture(frame, camera, spatial=0., temporal=0., aa=0.)
        info = session.diagnostics()['lighting']
        assert info['samples'] == 1 and info['tiles'] == 1
        assert info['readback_bytes'] == rgba.nbytes
        assert not info['history_used']
        layers = session.read_layers()

    assert rgba.shape == (64, 64, 4) and layers.shape == (64, 64, 4, 4)
    assert rgba.dtype == layers.dtype == np.float32
    assert np.isfinite(rgba).all() and np.isfinite(layers).all()
    np.testing.assert_array_equal(rgba[..., 3], 0.)
    stages = np.cumsum(layers[:, :, :3, :3], axis=2)
    np.testing.assert_allclose(rgba[..., :3], stages[:, :, 2].clip(min=0.), atol=2e-6)

    # Restrict the display comparison to the unsaturated floor. The original
    # path clips each sample before 4x resolve and quantizes via RGBA16F.
    roi = np.s_[12:52, 10:48]
    floor = layers[roi]
    np.testing.assert_allclose(floor[..., 0, 3], 2., atol=1e-5)
    np.testing.assert_allclose(floor[..., 1, 3], .34, atol=1e-5)
    np.testing.assert_array_equal(floor[..., 2, 3], 1.)
    np.testing.assert_allclose(floor[..., 3, :], np.broadcast_to([0., 0., 1., 1.], floor[..., 3, :].shape),
                               atol=1e-5)
    assert layers[0, 0, 2, 3] == 0.  # sky
    for lobe in (1, 2):
        assert floor[..., lobe, 0].max() > .001
        assert floor[..., lobe, 2].min() < -.0001

    request = CaptureRequest(camera, RenderPath.RASTER, (Channel.RGB,))
    for stage, (indirect_mode, reflection_mode) in enumerate([
        ('none', 'environment'),
        ('occluded_bounce', 'environment'),
        ('occluded_bounce', 'rough_specular'),
    ]):
        legacy = NativeBackend(**device, studio=studio, resident=True, shadow_mode='ray_query',
                               texture_filtering='footprint', msaa_samples=4, area_light_grid=2,
                               indirect_mode=indirect_mode, reflection_mode=reflection_mode)
        with closing(legacy.open_scene(scene)) as old:
            capture = old.capture(frame, request)
            rgb = np.frombuffer(capture.planes[0].data, np.uint8).reshape(64, 64, 3)
            np.testing.assert_allclose(srgb8(stages[roi][:, :, stage]), rgb[roi], atol=1, rtol=0,
                                       err_msg=f'{indirect_mode=} {reflection_mode=}')


def test_unclipped_hdr_and_complete_lens_average_at_partial_workgroups(device, tmp_path):
    scene = corner(tmp_path)
    scene = replace(scene, instances=scene.instances[:1], lights=())
    frame, camera = indirect.IndirectDevice().frame()
    # Project the floor across the 512-pixel submission boundary. Neither
    # extent is divisible by the 8x8 compute group size.
    camera = replace(camera, width=519, height=65, fx_px=512., cx_px=258.)
    shifted = replace(camera, cx_px=camera.cx_px + 3.25)
    studio = StudioLighting(environment_radiance=4., panel_strength=0.)
    with renderer(device, studio).open_scene(scene) as session:
        first = session.capture(frame, camera, reset=True, spatial=0.)
        second = session.capture(frame, shifted, reset=True, spatial=0.)
        both = session.capture(frame, camera, lens_cameras=(camera, shifted), reset=True, spatial=0.)
        info = session.diagnostics()['lighting']
        assert info['samples'] == 2 and info['tiles'] == 4
        assert info['readback_bytes'] == both.nbytes
        # Actual transfer counters, independent of the logical output size.
        before = session.diagnostics()['device']['resident_readback']
        assert before['copied_bytes'] == 3 * both.nbytes
        assert before['capacity_bytes'] == both.nbytes
        assert before['map_calls'] == before['unmap_calls'] == 3
        layers = session.read_layers()
        after = session.diagnostics()['device']['resident_readback']
        assert after['copied_bytes'] - before['copied_bytes'] == layers.nbytes
        assert after['capacity_bytes'] == both.nbytes + layers.nbytes
    assert both.shape == (65, 519, 4)
    assert first[32, 258, 0] > 1.
    np.testing.assert_array_equal(layers[32, 511:514, 2, 3], 1.)
    np.testing.assert_allclose(both[32, 511, :3], both[32, 512, :3], atol=1e-3)
    assert np.max(np.abs(first - second)) > .1
    np.testing.assert_allclose(both, .5 * (first + second), atol=2e-6)
    np.testing.assert_allclose(layers[..., 1:3, :3], 0., atol=2e-6)
    np.testing.assert_array_equal(layers[..., 2, 3], np.rint(layers[..., 2, 3]))
    # At x=3 only the first lens sees the floor, invalidating temporal reuse.
    assert layers[32, 3, 2, 3] == 1. and layers[32, 3, 3, 3] == 0.


def test_spatial_denoising_history_and_disocclusion(device, tmp_path):
    scene = corner(tmp_path)
    shot = indirect.IndirectDevice().frame
    studio = StudioLighting(environment_radiance=.125, panel_strength=0.)
    with renderer(device, studio).open_scene(scene) as session:
        raw = session.capture(*shot(), spatial=0., reset=True)
        first = session.capture(*shot(), reset=True)
        region = np.s_[12:52, 12:42, 0]
        assert np.std(np.diff(first[region], axis=0)) < np.std(np.diff(raw[region], axis=0))
        repeated = session.capture(*shot())
        assert session.diagnostics()['lighting']['history_used']
        assert repeated[32, 32, 3] > 0.
        assert repeated[0, 0, 3] == 0.
        np.testing.assert_allclose(repeated[..., :3], first[..., :3], atol=2e-6)

        # The wall moves out of the frustum. Newly visible floor samples may
        # not borrow wall history, even though the rest of the floor is valid.
        moved = session.capture(*shot(1, wall=10.))
        assert np.any(moved[12:52, 6:22, 3] > 0.)
        np.testing.assert_array_equal(moved[20:44, 52:60, 3], 0.)
        reset = session.capture(*shot(1, wall=10.), reset=True)
        assert not session.diagnostics()['lighting']['history_used']
        np.testing.assert_array_equal(reset[..., 3], 0.)
        np.testing.assert_allclose(moved[20:44, 52:60, :3], reset[20:44, 52:60, :3], atol=2e-6)


def test_invalid_inputs_do_not_poison_a_valid_capture(device, tmp_path):
    scene = corner(tmp_path)
    frame, camera = indirect.IndirectDevice().frame()
    with renderer(device, StudioLighting()).open_scene(scene) as session:
        with pytest.raises(RuntimeError):
            session.read_layers()
        before = session.capture(frame, camera)
        for opts in (dict(lens_cameras=()), dict(reset=1), dict(spatial=-.1), dict(temporal=float('nan')), dict(aa=1.1),
                     dict(jitter=(0., float('inf'))),
                     dict(lens_cameras=(camera, replace(camera, width=65)))):
            with pytest.raises((ValueError, TypeError, UnsupportedRequestError)):
                session.capture(frame, camera, **opts)
        unfiltered = session.capture(frame, camera, temporal=0., aa=0.)
        assert not session.diagnostics()['lighting']['history_used']
        np.testing.assert_array_equal(unfiltered[..., 3], 0.)
        after = session.capture(frame, camera, reset=True)
        np.testing.assert_allclose(after, before, atol=2e-6)
        frame, camera = indirect.IndirectDevice().frame(epoch=1)
        for view in (camera, replace(camera, width=61)):
            jittered = replace(view, cx_px=view.cx_px + .25, cy_px=view.cy_px - .25)
            result = session.capture(frame, jittered, jitter=(.25, -.25))
            assert not session.diagnostics()['lighting']['history_used']
            np.testing.assert_array_equal(result[..., 3], 0.)
