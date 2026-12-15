"""Compare early visibility and compact ray jobs against opaque forward shading."""
from dataclasses import replace

import numpy as np
import pytest

from phymeo_rendering.gpu_lighting import GpuLightingRenderer
from phymeo_rendering.scene import Instance, NodePose, Pose
from phymeo_rendering.studio import StudioLighting
from test_gpu_lighting import corner, device
import test_native_indirect_device as indirect


@pytest.mark.parametrize('value', [None, True, 0, '', 'auto', 'COMPACT'])
def test_unknown_ray_scheduling_rejected_before_open(value):
    with pytest.raises(ValueError):
        GpuLightingRenderer(ray_scheduling=value)


def _capture(session, mode, frame, camera, **kwargs):
    image = session.capture(frame, camera, **kwargs)
    layers = session.read_layers()
    info = session.diagnostics()['lighting']
    assert info['ray_scheduling'] == mode
    assert info['readback_bytes'] == image.nbytes
    assert np.isfinite(image).all() and np.isfinite(layers).all()
    return image, layers, info


def _compare(actual, reference):
    rgba, layers, _ = actual
    expected, raw, _ = reference
    # A sample at an edge must retain the original dense slot and validity.
    np.testing.assert_array_equal(layers[..., 2:, 3], raw[..., 2:, 3])
    np.testing.assert_allclose(layers, raw, rtol=1.e-5, atol=1.e-5)
    np.testing.assert_allclose(rgba, expected, rtol=1.e-5, atol=1.e-5)


@pytest.mark.parametrize('mode', ['depth', 'compact'])
def test_nearest_surface_first_wins_ties_then_empty_and_refill(device, tmp_path, mode):
    scene = corner(tmp_path)
    scene = replace(scene, lights=(), instances=(
        scene.instances[0],
        Instance(22, 'floor', 'red', 'wall'),
        Instance(33, 'floor', 'black', 'block'),
    ))
    sky = .375
    renderer = GpuLightingRenderer(**device, ray_scheduling=mode, panel_samples=16,
                                   studio=StudioLighting(environment_radiance=sky, panel_strength=0.))
    # A single bin can fill every pixel. Moving slot 3 behind slot 2, then
    # moving both behind slot 1, also tests stale depth and stencil clears.
    with renderer.open_scene(scene) as session:
        for i, (red_z, black_z, winner) in enumerate((
                (.25, .25, 2), (.25, .50, 3), (.25, -.5, 2), (-.25, -.5, 1))):
            frame, camera = indirect.IndirectDevice().frame(i)
            camera = replace(camera, width=37, height=23, cx_px=18.5, cy_px=11.5)
            frame = replace(frame, nodes=(frame.nodes[0], NodePose('wall', Pose((0., 0., red_z))),
                                          NodePose('block', Pose((0., 0., black_z)))))
            _, layers, _ = _capture(session, mode, frame, camera, reset=True)
            np.testing.assert_array_equal(layers[..., 2, 3], winner)
            np.testing.assert_allclose(layers[..., 0, 3], 2. - max(0., red_z, black_z), atol=1.e-5)

        # Exactly representable near/far planes put the nearest floor at
        # depth 1. An EQUAL color pass alone would admit the depth clear.
        clipped = replace(camera, near_m=1., far_m=2.)
        outside = replace(camera, world_pose=Pose((10., 0., 2.)))
        for blank in (clipped, outside):
            image, layers, _ = _capture(session, mode, frame, blank, reset=True)
            np.testing.assert_array_equal(image[..., :3], sky)
            np.testing.assert_array_equal(layers[..., 0, :3], sky)
            np.testing.assert_array_equal(layers[..., 0, 3], 0.)
            np.testing.assert_array_equal(layers[..., 1:, :], 0.)
        _, restored, _ = _capture(session, mode, frame, camera, reset=True)
        np.testing.assert_array_equal(restored[..., 2, 3], 1.)


def test_partial_msaa_and_tile_seam_match_forward(device, tmp_path):
    scene = corner(tmp_path)
    frame, camera = indirect.IndirectDevice().frame()
    # A half-pixel silhouette at x=461.5, floor/wall transition at x=509.5,
    # and red wall spanning the x=512 boundary into a seven-pixel tile.
    camera = replace(camera, width=519, height=73, cx_px=491.5, cy_px=35.5)
    options = dict(**device, panel_samples=16, studio=StudioLighting(panel_strength=.05))
    for mode in ('forward', 'depth', 'compact'):
        # Exercise the implicit default as well as the two explicit schedules.
        schedule = {} if mode == 'forward' else dict(ray_scheduling=mode)
        with GpuLightingRenderer(**options, **schedule).open_scene(scene) as session:
            result = _capture(session, mode, frame, camera, spatial=0., temporal=0., aa=0.)
        _, layers, info = result
        assert info['tiles'] == 2
        np.testing.assert_array_equal(layers[35, [461, 509], 3, 3], 0.)
        np.testing.assert_array_equal(layers[35, 462:509, 2, 3], 1.)
        np.testing.assert_array_equal(layers[35, 510:519, 2, 3], 2.)
        if mode == 'forward':
            reference = result
        else:
            _compare(result, reference)


def test_invisible_surfaces_remain_in_secondary_ray_queries(device, tmp_path):
    scene = corner(tmp_path)
    studio = StudioLighting(environment_radiance=0., panel_strength=0.)
    renderer = GpuLightingRenderer(**device, studio=studio, ray_scheduling='compact')
    # The camera sees only floor. The red wall at x=.6 still illuminates
    # the floor until a black screen at x=.3 blocks the horizontal light.
    energy = []
    with renderer.open_scene(scene) as session:
        for i, block in enumerate((10., .3)):
            frame, camera = indirect.IndirectDevice().frame(i, block=block)
            camera = replace(camera, width=15, height=21, cx_px=7.5, cy_px=10.5)
            _, layers, _ = _capture(session, 'compact', frame, camera, reset=True)
            np.testing.assert_array_equal(layers[..., 2, 3], 1.)
            energy.append(layers[..., 1, 0].mean())
    assert energy[0] > .01
    assert energy[1] < .1 * energy[0]


def test_compact_multi_lens_reuse_and_disocclusion(device, tmp_path):
    scene = corner(tmp_path)
    studio = StudioLighting(environment_radiance=.125, panel_strength=.05)

    def sequence(mode):
        renderer = GpuLightingRenderer(**device, studio=studio, ray_scheduling=mode,
                                       ray_budget='adaptive', reuse_lighting=True)
        frames = []
        with renderer.open_scene(scene) as session:
            for i, wall in enumerate((.6, .6, 10., .6)):
                frame, camera = indirect.IndirectDevice().frame(i, wall=wall)
                lenses = camera, replace(camera, cx_px=camera.cx_px + .25)
                result = _capture(session, mode, frame, camera, lens_cameras=lenses, reset=i == 3)
                _, _, info = result
                assert info['samples'] == 2
                assert info['reuse_active'] == (i in (1, 2))
                if i == 1:
                    assert info['reused_pixels'] > 0
                frames.append(result)
        np.testing.assert_array_equal(frames[1][1][20:44, 52:60, 2, 3], 2.)
        np.testing.assert_array_equal(frames[2][1][20:44, 52:60, 2, 3], 1.)
        np.testing.assert_array_equal(frames[2][0][20:44, 52:60, 3], 0.)
        _compare(frames[3], frames[0])
        return frames

    reference = sequence('forward')
    for actual, expected in zip(sequence('compact'), reference):
        _compare(actual, expected)


@pytest.mark.parametrize('budget,secondary', [('adaptive', None), ('full', 2)])
def test_uncoated_compact_matches_large_grid_and_split_budget(device, tmp_path, budget, secondary):
    # With no coat anywhere the compute path can omit its visibility masks.
    scene = indirect.IndirectDevice().fixture(tmp_path)
    frame, camera = indirect.IndirectDevice().frame()
    studio = StudioLighting(environment_radiance=.125, panel_strength=.05)

    def capture(mode):
        renderer = GpuLightingRenderer(**device, studio=studio, ray_scheduling=mode,
                                       ray_budget=budget, panel_samples=64,
                                       secondary_area_light_grid=secondary)
        with renderer.open_scene(scene) as session:
            return _capture(session, mode, frame, camera, reset=True)

    reference = capture('forward')
    assert reference[1][..., 0, :3].max() > 0.
    _compare(capture('compact'), reference)
