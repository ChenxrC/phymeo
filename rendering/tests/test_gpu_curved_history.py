"""Submesh continuity, indirect peaks and a jittered cap under an area light."""
from dataclasses import replace

import numpy as np

from phymeo_rendering._prepare_geometry import _mesh_bytes
from phymeo_rendering.assets import Material, Mesh
from phymeo_rendering.gpu_lighting import GpuLightingSession
from phymeo_rendering.scene import Instance, NodePose, Pose, VisualScene
from phymeo_rendering.studio import AreaEmitter, StudioLighting
from test_gpu_diffuse_transport import _motion
from test_gpu_geometric_filter import _scene, _shot
from test_gpu_lighting import corner, device
from test_gpu_lighting_output import _Readback, _session
from test_gpu_variance_budget import _renderer
import test_native_indirect_device as indirect


def test_aa_group_upload_keeps_projection_and_distinguishes_nodes(tmp_path):
    class Capture(_Readback):
        def pr_resident_lighting_capture(self, *args):
            self.matrices = np.ctypeslib.as_array(args[8], (args[2], 4, 4)).copy()
            return super().pr_resident_lighting_capture(*args)

    lib = Capture()
    owner = _session(lib)._owner
    scene = corner(tmp_path)
    a, b, c = scene.instances
    owner._delegate.scene = replace(scene, instances=(a, b, replace(c, node_id=a.node_id)))
    shot = indirect.IndirectDevice().frame

    def upload(mode):
        with GpuLightingSession(owner, 'full', False, 'forward', 'full', 'off', 'off',
                                'fused', 'standard', specular_aa=mode) as session:
            session.capture(*shot())
            session.capture(*shot(1, wall=.4))
            return lib.matrices

    ordinary, grouped = upload('off'), upload('adaptive')
    np.testing.assert_array_equal(grouped[:, 0, 3], [1., 2., 1.])
    grouped[:, 0, 3] = ordinary[:, 0, 3]
    np.testing.assert_array_equal(grouped, ordinary)


def test_small_indirect_source_preserves_diffuse_energy(device, tmp_path):
    # A small lit red surface casts very sparse but real returns on the
    # floor. They must not all disappear as isolated under-sampled peaks.
    scene = corner(tmp_path)
    pos = np.array([(0., -.085, .55), (0., .085, .55), (0., .085, .75), (0., -.085, .75)])
    normals = np.tile((-1., 0., 0.), (4, 1))
    (tmp_path/'wall.gltf').write_bytes(_mesh_bytes(pos, normals, None, [(0, 2, 1), (2, 0, 3)]))
    material = replace(scene.materials[0], roughness=.82, coat_weight=0.)
    scene = replace(scene, materials=(material, *scene.materials[1:]))
    studio = StudioLighting(environment_radiance=.015, panel_strength=0.)
    with _renderer(device, 'realtime', studio=studio).open_scene(scene) as session:
        def sample(tick, strength):
            return _motion(session, tick, (0.,), reset=True, temporal=0., aa=0., spatial=strength)
        original, raw, _ = sample(0, 0.)
        filtered, control, _ = sample(1, 1.)
        np.testing.assert_allclose(control, raw, rtol=1e-5, atol=1e-6)
        floor = (raw[..., 2, 3] == 1.) & (raw[..., 3, 3] > 0.)
        assert np.any(raw[..., 1, 0][floor] > raw[..., 0, 0][floor])
        np.testing.assert_allclose(filtered[..., 0][floor].sum(), original[..., 0][floor].sum(), rtol=.01)
        mixed = raw[..., 3, 3] == 0.
        np.testing.assert_allclose(filtered[mixed], original[mixed], rtol=1e-5, atol=2e-6)


def test_curved_panel_highlight_history_and_disocclusion(device, tmp_path):
    # An area-light edge across a coated cap, with no directional light
    # or secondary target. Only the image-plane sample locations oscillate.
    scene = replace(_scene(tmp_path, 'cap', True, .17), lights=())
    panel = AreaEmitter((.12, 0., 1.), (.12, 0., 0.), (0., -.18, 0.), (10.,)*3)
    studio = StudioLighting(environment_radiance=0., emitters=(panel,))
    frame, camera = _shot(scene, size=(81, 39))
    phases = ((-.25, -.25), (.25, -.25), (.25, .25), (-.25, .25))
    center = np.s_[12:27, 33:48]

    def capture(session, tick, x=0., *, reset=False):
        dx, dy = phases[tick % len(phases)]
        key = replace(frame.key, revision=tick, tick=tick)
        shot = replace(frame, key=key, time_s=tick/30., nodes=(NodePose('root', Pose((x, 0., 0.))),))
        lens = replace(camera, frame_key=key, cx_px=camera.cx_px+dx, cy_px=camera.cy_px+dy)
        image = session.capture(shot, lens, jitter=(dx, dy), reset=reset, temporal=.8, aa=.76)
        assert np.isfinite(image).all()
        return image

    def sequence(mode):
        renderer = _renderer(device, 'realtime', studio=studio,
                             specular_aa=mode, reflection_motion='adaptive')
        with renderer.open_scene(scene) as session:
            frames, extra = [], 0
            for i in range(8):
                frames.append(capture(session, i))
                if mode == 'adaptive':
                    extra += session.diagnostics()['lighting']['subpixel']['extra_shadings']
            patch = np.stack([image[center] for image in frames])
            assert np.any(patch[1:, ..., 3] > 0.)
            if mode == 'adaptive':
                assert extra > 0

            # At z=0 the cap spans +/-16 pixels. Move its center 27 pixels
            # right, exposing the entire old highlight against the background.
            moved = capture(session, 8, .5625)
            clean = capture(session, 8, .5625, reset=True)
            assert not session.diagnostics()['lighting']['history_used']
            np.testing.assert_array_equal(clean[..., 3], 0.)
            np.testing.assert_allclose(moved[center], clean[center], atol=2e-6)
            assert moved[:, 51:, :3].max() > clean[center][..., :3].max()
            # A cut back to the first pose and jitter must replay frame zero.
            np.testing.assert_allclose(capture(session, 12, reset=True), frames[0],
                                       rtol=1e-5, atol=2e-6)
            return patch[3:, ..., :3]

    # Measure one full cycle after warm-up, including the wraparound.
    # Relative frame differences avoid rewarding a dimmer highlight.
    def metrics(rgb):
        energy = rgb[1:].sum(dtype=np.float64)
        assert energy > 0.
        return energy, np.abs(np.diff(rgb, axis=0)).sum(dtype=np.float64) / energy

    baseline, flicker = metrics(sequence('off'))
    filtered, residual = metrics(sequence('adaptive'))
    np.testing.assert_allclose(filtered, baseline, rtol=.15)
    # A small absolute allowance also covers a nearly stable baseline.
    assert residual <= flicker + .02, (flicker, residual)


def test_moving_specular_seam_reconstructs_only_within_one_node(device, tmp_path):
    # Two touching metallic patches reflect a white environment. At normal
    # incidence the seam through the pixel center has known 50/50 coverage.
    meshes = []
    for name, x0, x1 in (('left', -.8, 0.), ('right', 0., .8)):
        pos = np.array([(x0, -.55, 0.), (x1, -.55, 0.), (x1, .55, 0.), (x0, .55, 0.)])
        path = tmp_path / (name + '.gltf')
        normals = np.tile((0., 0., 1.), (4, 1))
        path.write_bytes(_mesh_bytes(pos, normals, None, [(0, 1, 2), (2, 3, 0)]))
        meshes.append(Mesh(name, str(path)))
    materials = (Material('dark', (.04,)*3, 1., .19), Material('bright', (.95,)*3, 1., .19))
    studio = StudioLighting(environment_radiance=1., panel_strength=0.)

    def sequence(mode, same_node):
        names = ('root',) if same_node else ('root', 'other')
        instances = (Instance(1, 'left', 'dark', names[0]), Instance(2, 'right', 'bright', names[-1]))
        scene = VisualScene('metal-seam', tuple(meshes), materials, instances, ())
        frame, camera = _shot(scene)
        with _renderer(device, 'realtime', studio=studio, specular_aa=mode).open_scene(scene) as session:
            def capture(tick, shift):
                key = replace(frame.key, revision=tick, tick=tick)
                # 96 px focal length, 2 units from the camera.
                pose = Pose((shift / 48., 0., 0.))
                shot = replace(frame, key=key, time_s=tick / 30.,
                               nodes=tuple(NodePose(n, pose) for n in names))
                dx = .3 if tick % 2 else -.3
                lens = replace(camera, frame_key=key, cx_px=camera.cx_px+dx)
                image = session.capture(shot, lens, jitter=(dx, 0.), reset=tick == 0,
                                        temporal=0., spatial=0., aa=.8)
                return image[12].copy()

            tracked = np.stack([capture(i, i)[32+i] for i in range(9)])
            if same_node and mode == 'adaptive':
                # Crossing a half-pixel changes the nearest history texel.
                # The two interpolants must meet even on this steep edge.
                def pair(shift):
                    capture(0, 0.)
                    return capture(1, shift)[32:34]

                lower, upper = pair(.498), pair(.502)
                assert np.all(lower[:, 3] > 0.) and np.all(upper[:, 3] > 0.)
                np.testing.assert_allclose(lower[:, :3], upper[:, :3], atol=.015)
            return tracked

    ordinary = sequence('off', True)
    unrelated = sequence('adaptive', False)
    joined = sequence('adaptive', True)
    # Equal transforms alone must never permit crossing between nodes.
    np.testing.assert_allclose(unrelated, ordinary, atol=2e-6)
    np.testing.assert_array_equal(unrelated[:, 3], 0.)
    assert joined[0, 3] == 0.
    assert np.all((joined[1:, 3] > 0.) & (joined[1:, 3] <= 2./3. + 1e-5))
    stable = joined[3:, :3]
    np.testing.assert_allclose(stable.mean(axis=0), (.04+.95)/2., atol=.01)
    assert np.ptp(stable[:, 0]) < .8 * np.ptp(ordinary[3:, 0])
