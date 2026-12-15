"""Analytic mirror motion and disocclusion checks on an explicit Vulkan slot."""
from dataclasses import dataclass, replace
from math import sqrt

import numpy as np
import pytest

from phymeo_rendering._prepare_geometry import _mesh_bytes
from phymeo_rendering.assets import Material, Mesh
from phymeo_rendering.cameras import Camera
from phymeo_rendering.scene import DirectionalLight, FrameKey, Instance, NodePose, Pose, SceneFrame, VisualScene
from phymeo_rendering.studio import StudioLighting
from test_gpu_lighting import device
from test_gpu_variance_budget import _renderer


W, H, F = 128, 72, 120.
EYE, TARGET, STOP = 2., 3., 2.4
PITCH = (EYE + TARGET)/F


@dataclass(frozen=True)
class Shot:
    # Translate in units of the target's projected pixel pitch. Positive
    # values go right and down. Both reflecting objects lie behind the eye.
    card: tuple = (0., 0.)
    eye: tuple = (0., 0.)
    jitter: tuple = (0., 0.)
    blocker: float = 104.


def mirror_scene(root):
    def mesh(name, xy, sign):
        positions = np.array([(x, y, 0.) for x, y in xy])
        normals = np.tile([0., 0., sign], (len(xy), 1))
        faces = [(0, 1, 2)] if sign > 0 else [(0, 2, 1), (2, 0, 3)]
        path = root / (name + '.gltf')
        path.write_bytes(_mesh_bytes(positions, normals, None, faces))
        return Mesh(name, str(path))

    def card(name, half_width, half_height, depth):
        x, y = np.array([half_width, half_height])*(depth+EYE)/F
        return mesh(name, [(-x, -y), (x, -y), (x, y), (-x, y)], -1.)

    # One triangle covers the sensor. The light passes to its left at
    # z=0, strikes the cards on their -Z side and cannot light the mirror.
    meshes = (mesh('mirror', [(-4., -3.), (8., -3.), (-4., 9.)], 1.),
              card('target', 22, 18, TARGET), card('stop', 8, 30, STOP))
    materials = (Material('silver', (1., 1., 1.), 1., .045),
                 Material('orange', (.94, .23, .04), 0., .72),
                 Material('blue', (.03, .31, .82), 0., .72))
    instances = tuple(Instance(100+i, m.id, a.id, m.id)
                      for i, (m, a) in enumerate(zip(meshes, materials)))
    light = DirectionalLight((3/sqrt(10), 0., 1/sqrt(10)), (8.,)*3)
    return VisualScene('reflection-test', meshes, materials, instances, (light,))


def mirror_shot(scene, tick, shot):
    def pose(xy, z, scale=PITCH):
        return Pose((xy[0]*scale, -xy[1]*scale, z))

    key = FrameKey(scene.key, 'test', 0, tick, tick, 'authored')
    nodes = (NodePose('mirror', Pose()), NodePose('target', pose(shot.card, TARGET)),
             NodePose('stop', pose((shot.blocker, 0.), STOP, (EYE+STOP)/F)))
    camera = Camera('eye', key, pose(shot.eye, EYE), W, H, F, F,
                    W/2+shot.jitter[0], H/2+shot.jitter[1], .1, 20.)
    return SceneFrame(key, tick/30., nodes), camera


def projection(shot, slot):
    # Independent oracle. A point at z>0 appears at -z behind the mirror.
    # The receiver's projected translation uses depth 2, the card's uses 5.
    depth = {1: EYE, 2: EYE+TARGET, 3: EYE+STOP}[slot]
    center = {1: (0., 0.), 2: shot.card, 3: (shot.blocker, 0.)}[slot]
    return np.array([W/2, H/2])+shot.jitter+np.array(center)-np.array(shot.eye)*(F*PITCH/depth)


def motion(old, new, slot):
    return projection(old, slot)-projection(new, slot)


def core(shot, slot=2, margin=4.):
    y, x = np.indices((H, W), dtype=float) + .5
    u, v = projection(shot, slot)
    dx, dy = {2: (22, 18), 3: (8, 30)}[slot]
    return (abs(x-u) < dx-margin) & (abs(y-v) < dy-margin)


def open_mirror(device, scene, mode, budget='variance'):
    studio = StudioLighting(environment_radiance=0., panel_strength=0.)
    return _renderer(device, budget, studio=studio, reflection_motion=mode).open_scene(scene)


def capture(session, scene, tick, shot, **opts):
    cfg = dict(jitter=shot.jitter, spatial=0., temporal=.82, aa=.78) | opts
    result = session.capture(*mirror_shot(scene, tick, shot), **cfg)
    info = session.read_reflection_motion()
    assert info.shape == (H, W, 2, 4) and info.dtype == np.float32
    assert np.isfinite(info).all() and np.isfinite(result).all()
    return result, info


def test_virtual_image_and_surface_have_distinct_parallax():
    # Neither the card nor the blocker is visible in the primary camera.
    old = Shot()
    new = Shot(card=(3., 1.), eye=(-2., 1.), jitter=(.25, -.25))
    np.testing.assert_allclose(motion(old, new, 1), [-5.25, 2.75])
    np.testing.assert_allclose(motion(old, new, 2), [-5.25, .25])


def test_mirror_follows_reflected_object_and_camera(device, tmp_path):
    scene = mirror_scene(tmp_path)
    shots = (Shot(), Shot(card=(3., 1.)), Shot(card=(3., 1.), eye=(1., -.5)),
             Shot(card=(5., -1.), eye=(0., .5), jitter=(-.25, .125)))
    shots += (shots[-1],)  # sudden stop
    with open_mirror(device, scene, 'adaptive') as session:
        for i, shot in enumerate(shots):
            rgb, info = capture(session, scene, i, shot, aa=0.)
            roi = core(shot)
            assert np.median(rgb[..., 0][roi]) > .1
            if not i:
                np.testing.assert_array_equal(info[..., 1, :2], 0.)
                continue
            vec, state = info[..., 0, :][roi], info[..., 1, :][roi]
            assert np.mean(state[:, 3] == 2.) > .95
            np.testing.assert_array_equal(state[:, 1], 0.)
            for layer, slot in [(vec[:, :2], 1), (vec[:, 2:], 2)]:
                error = np.linalg.norm(layer-motion(shots[i-1], shot, slot), axis=1)
                assert np.percentile(error, 95) <= .5
            # A 'fix' that disables the reflection history must not pass.
            assert np.any(state[:, 0] > 0.)


def test_occlusion_rejects_history_and_full_color_reintroduction(device, tmp_path):
    scene = mirror_scene(tmp_path)
    clear, blocked = Shot(), Shot(blocker=0.)
    roi = core(blocked, 3) & core(clear, 2)
    with open_mirror(device, scene, 'adaptive', 'realtime') as session:
        tick = 0
        for temporal, aa in ((.82, .78), (0., .78), (.82, 0.)):
            rgb, debug = capture(session, scene, tick, clear, reset=True, temporal=temporal, aa=aa)
            np.testing.assert_array_equal(debug[..., 1, :2], 0.)
            assert np.median(rgb[..., 0][roi]) > .1
            for shot, slot in ((blocked, 3), (clear, 2)):
                tick += 1
                fresh, debug = capture(session, scene, tick, shot, temporal=temporal, aa=aa)
                state = debug[..., 1, :][roi]
                assert np.mean(state[:, 3] == slot) > .95
                np.testing.assert_array_equal(state[:, :2], 0.)
                if slot == 3:
                    assert np.median(fresh[..., 2][roi]) > np.median(fresh[..., 0][roi])
                else:
                    # No previous blue blocker may leak back through RGB AA.
                    np.testing.assert_allclose(fresh[..., :3][roi], rgb[..., :3][roi], atol=2e-5)
            tick += 1
        frame, cam = mirror_shot(scene, tick, clear)
        session.capture(frame, cam, lens_cameras=(cam, cam))
        np.testing.assert_array_equal(session.read_reflection_motion()[..., 1, :2], 0.)
        np.testing.assert_array_equal(capture(session, scene, tick+1, blocked, reset=True)[1][..., 1, :2], 0.)


def test_stationary_glossy_reflection_keeps_history_under_jitter(device, tmp_path):
    scene = mirror_scene(tmp_path)
    glossy = replace(scene.materials[0], roughness=.16)
    scene = replace(scene, materials=(glossy, *scene.materials[1:]))
    with open_mirror(device, scene, 'adaptive', 'realtime') as session:
        for i in range(6):
            shot = Shot(jitter=(.25 if i % 2 else -.25, .125 if i % 2 else -.125))
            _, info = capture(session, scene, i, shot)
            if i == 0:
                continue
            # Both the receiver and the reflected card are at rest. Changes
            # in GGX sample direction must not continually reset color AA.
            state = info[..., 1, :][core(shot)]
            hit = state[:, 3] == 2.
            assert np.mean(hit) > .6
            assert np.mean(state[hit, 2] == 10.) > .95
            assert np.median(state[hit, 1]) > .25
        frame, camera = mirror_shot(scene, 6, shot)
        session.capture(frame, replace(camera, id='other'), jitter=shot.jitter, temporal=.82, aa=.78)
        np.testing.assert_array_equal(session.read_reflection_motion()[..., 1, :2], 0.)


def test_diagnostic_motion_keeps_original_lighting(device, tmp_path):
    scene = mirror_scene(tmp_path)
    shots = (Shot(), Shot(card=(2., 0.)), Shot(eye=(1., 0.)), Shot(blocker=0.))
    with open_mirror(device, scene, 'off') as session:
        old = [session.capture(*mirror_shot(scene, i, shot), spatial=0., temporal=.82, aa=.78)
               for i, shot in enumerate(shots)]
    with open_mirror(device, scene, 'diagnostic') as session:
        for i, shot in enumerate(shots):
            result, info = capture(session, scene, i, shot)
            np.testing.assert_allclose(result, old[i], rtol=1e-5, atol=1e-6)
            if i == 1:
                assert np.mean(info[..., 1, 3][core(shot)] == 2.) > .95
