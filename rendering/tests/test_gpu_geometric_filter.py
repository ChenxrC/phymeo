"""Opt-in Vulkan checks for untextured primary and reflected glossy curvature."""
from dataclasses import replace
from math import cos, pi, sin

import numpy as np
import pytest

from phymeo_rendering._prepare_geometry import _mesh_bytes
from phymeo_rendering.assets import CoatedMaterial, Material, Mesh
from phymeo_rendering.cameras import Camera
from phymeo_rendering.scene import DirectionalLight, FrameKey, Instance, NodePose, Pose, SceneFrame, VisualScene
from phymeo_rendering.studio import AreaEmitter, StudioLighting
from test_gpu_lighting import device
from test_gpu_variance_budget import _renderer


def _surface(root, shape):
    if shape in ('cap', 'vertex'):
        # Split the peak across a diagonal or a fan of triangles sharing
        # the central vertex. In the fan, centroid quads can be skewed.
        n, radius = (18, .75) if shape == 'cap' else (15, .62)
        axis = np.linspace(-.34, .34, n)
        x, y = np.meshgrid(axis, axis)
        normals = np.stack((x, y, np.sqrt(radius**2-x*x-y*y)), axis=-1).reshape(-1, 3)/radius
        positions = radius*(normals - [0., 0., 1.])
        indices = np.arange(n*n).reshape(n, n)[:-1, :-1].reshape(-1, 1)
        triangles = (indices + [0, 1, n+1, 0, n+1, n]).reshape(-1, 3)
        path = root / (shape + '.gltf')
        path.write_bytes(_mesh_bytes(positions, normals, None, triangles))
        return Mesh(shape, str(path))
    # Odd strip count puts the optical axis inside a facet. Asymmetric
    # heights move its diagonal off the central pixel, including all 4 taps.
    if shape == 'cylinder':
        angles = np.linspace(-1.36, 1.36, 18)
        rim = [(.5*sin(a), .5*(cos(a)-cos(.08)), sin(a), cos(a)) for a in angles]
    else:
        rim = [(x, 0., 0., 1.) for x in (-.75, .75)]
    positions, normals, triangles = [], [], []
    for i, (x, z, nx, nz) in enumerate(rim):
        positions.extend(((x, -.5, z), (x, 1.5, z)))
        normals.extend(((nx, 0., nz), (nx, 0., nz)))
        if i:
            j = 2*i
            triangles.extend(((j-2, j, j+1), (j-2, j+1, j-1)))
    path = root / (shape + '.gltf')
    path.write_bytes(_mesh_bytes(np.array(positions), np.array(normals), None, triangles))
    return Mesh(shape, str(path))


def _scene(root, shape, coat, roughness=.17, *, reflected=False):
    # Same normal-incidence F0 for bare metal and full coat on a black
    # conductor. Neither has a diffuse return or a normal/roughness map.
    surface = (CoatedMaterial('surface', (0.,)*3, 1., roughness, coat_weight=1.,
                              coat_roughness=roughness) if coat else
               Material('surface', (.04,)*3, 1., roughness))
    meshes, materials = (_surface(root, shape),), (surface,)
    pose = Pose()
    direction = (0., 0., -1.)
    if reflected:
        # The target is behind the camera. Tilt it 22.5 degrees so the
        # incident 45-degree beam clears the mirror and reflects down -Z.
        half = (pi + pi/8)/2
        pose = Pose((0., 0., 2.5), (0., sin(half), 0., cos(half)))
        direction = (sin(pi/4), 0., cos(pi/4))
        meshes += (_surface(root, 'plane'),)
        materials += (Material('mirror', (1.,)*3, 1., .045),)
    instances = (Instance(11, shape, 'surface', 'root', pose),)
    if reflected:
        instances += (Instance(12, 'plane', 'mirror', 'root'),)
    return VisualScene(f'{shape}-{coat}-{roughness}-{reflected}', meshes, materials,
                       instances, (DirectionalLight(direction, (1.,)*3),))


def _shot(scene, focal=96., *, shift=0., scale=1, size=(65, 25)):
    key = FrameKey(scene.key, 'world', 0, 0, 0, 'authored')
    frame = SceneFrame(key, 0., (NodePose('root', Pose()),))
    w, h = size
    camera = Camera('front', key, Pose((0., 0., 2.)), w*scale, h*scale,
                    focal*scale, focal*scale, (w/2+shift)*scale, h/2*scale, .1, 10.)
    return frame, camera


def _open(device, scene, budget='variance', **options):
    studio = StudioLighting(environment_radiance=0., panel_strength=0.)
    return _renderer(device, budget, studio=studio, **options).open_scene(scene)


def _layers(session, shot):
    session.capture(*shot, reset=True, spatial=0., temporal=0., aa=0.)
    raw = session.read_layers()
    assert np.isfinite(raw).all()
    return raw


@pytest.mark.parametrize('coat,budget', [(False, 'variance'), (True, 'realtime')])
def test_primary_curvature_tracks_pixel_size_and_preserves_plane(device, tmp_path, coat, budget):
    variances = []
    for shape in ('plane', 'cylinder'):
        scene = _scene(tmp_path, shape, coat)
        with _open(device, scene, 'paired') as session:
            control = _layers(session, _shot(scene))
            np.testing.assert_allclose(control[12, 32, 1, 3], .17, atol=1e-6)
        with _open(device, scene, budget) as session:
            for focal in (96., 192.):
                raw = _layers(session, _shot(scene, focal))
                center = raw[12, 32]
                np.testing.assert_allclose(center[[0, 2, 3], 3], [2., 1., 1.], atol=1e-5)
                np.testing.assert_allclose(center[3, :3], [0., 0., 1.], atol=1e-5)
                if focal == 96.:
                    np.testing.assert_array_equal(raw[..., 2:, 3], control[..., 2:, 3])
                    np.testing.assert_allclose(raw[..., 0, 3], control[..., 0, 3], atol=1e-5)
                    if shape == 'plane':
                        np.testing.assert_array_equal(raw, control)
                    else:
                        # Reconstructed shading normals can change at partial coverage.
                        # The center, geometric depth and IDs must remain unchanged.
                        np.testing.assert_allclose(center[3, :3], control[12, 32, 3, :3], atol=1e-5)
                        valid = raw[..., 3, 3] > 0
                        np.testing.assert_allclose(np.linalg.norm(raw[..., 3, :3][valid], axis=-1), 1., atol=1e-5)
                r = float(center[1, 3])
                # On axis, the directional GGX peak is F0 / (4 pi alpha²).
                # For the coat this also detects a missing or double variance.
                np.testing.assert_allclose(center[0, :3], .04/(4*pi*r**4), rtol=.002)
                if shape == 'plane':
                    np.testing.assert_allclose(raw[..., 1, 3], .17, atol=1e-6)
                else:
                    variances.append(r**4 - .17**4)
    # Doubling both focal lengths halves the normal derivatives.
    assert variances[0] > variances[1] > 0.
    np.testing.assert_allclose(variances[0]/variances[1], 4., rtol=.06)


def test_mirror_filters_secondary_curvature_without_widening_the_receiver(device, tmp_path):
    scene = _scene(tmp_path, 'cylinder', True, reflected=True)
    with _open(device, scene) as session:
        # Identical central view and GGX rays. Only the hit footprint shrinks.
        samples = [_layers(session, _shot(scene, f))[12, 32] for f in (96., 384.)]
    for sample in samples:
        np.testing.assert_allclose(sample[:, 3], [2., .045, 2., 1.], atol=1e-5)
        np.testing.assert_allclose(sample[:2, :3], 0., atol=1e-6)
    assert 0. < samples[0][2, 0] < .98 * samples[1][2, 0]


@pytest.mark.parametrize('shape,coat,budget,r', [
    ('cylinder', False, 'variance', .12),
    ('cylinder', True, 'realtime', .17),
    ('cap', True, 'variance', .08),
    ('vertex', True, 'realtime', .079),
])
def test_adaptive_highlights_follow_linear_area_reference(device, tmp_path, shape, coat, budget, r):
    scene = _scene(tmp_path, shape, coat, r)

    def shot(i, scale):
        angle = {'cap': 27, 'vertex': 67}.get(shape, 0)*pi/180
        focal = 117. if shape == 'vertex' else 96.
        size = (15, 31) if shape == 'cylinder' else (31, 31)
        frame, cam = _shot(scene, focal, shift=i/8*cos(angle), scale=scale, size=size)
        if shape == 'vertex':
            pose = Pose(orientation_xyzw=(0., 0., -sin(angle/2), cos(angle/2)))
            frame = replace(frame, nodes=(NodePose('root', pose),))
        return frame, replace(cam, cy_px=cam.cy_px+scale*i/8*sin(angle))

    def sweep(mode, scale=1, **options):
        with _open(device, scene, mode, **options) as session:
            layers = np.stack([
                _layers(session, shot(i, scale))
                for i in range(-8, 9)
            ])
            stats = session.diagnostics()['lighting']
            if options:
                counts = stats['subpixel']
                assert counts['four_point_jobs'] > 0
                assert counts['extra_shadings'] == counts['two_point_jobs'] + 3*counts['four_point_jobs']
            direct = layers[..., 0, 0].reshape(17, 31, scale, -1, scale).mean(axis=(2, 4))
            return direct, layers[..., [0, 2, 3], 3]

    # Paired has no geometric or angular filter. Integrate linear radiance
    # before any display mapping, without spatial filtering or history.
    # Resolve the quarter-pixel peak over the shared vertex with four
    # reference positions across its FWHM instead of just two.
    ref, _ = sweep('paired', 16 if shape == 'vertex' else 8)
    old, old_guides = sweep(budget)
    new, guides = sweep(budget, specular_aa='adaptive')
    np.testing.assert_array_equal(guides[..., 1:], old_guides[..., 1:])
    np.testing.assert_allclose(guides[..., 0], old_guides[..., 0], atol=1e-5, rtol=0.)

    def error(images):
        rows = slice(None) if shape == 'cylinder' else slice(12, 19)
        mid = images.shape[2] // 2
        return np.percentile(abs(np.diff(images-ref, axis=0))[:, rows, mid-3:mid+4], 95)

    assert error(new) < .7 * error(old)
    assert np.all(new.max(axis=(1, 2)) >= .5 * ref.max(axis=(1, 2)))
    assert abs(new.sum()/ref.sum()-1.) < .05
    if shape == 'vertex':
        assert np.max(abs(new.sum(axis=(1, 2))/ref.sum(axis=(1, 2))-1.)) < .05


def test_subpixel_budget_skips_flat_receivers(device, tmp_path):
    scene = _scene(tmp_path, 'plane', True, .12)
    with _open(device, scene) as session:
        baseline = _layers(session, _shot(scene))
    with _open(device, scene, specular_aa='adaptive') as session:
        np.testing.assert_array_equal(_layers(session, _shot(scene)), baseline)
        assert session.diagnostics()['lighting']['subpixel']['extra_shadings'] == 0


def test_panel_edge_triggers_two_positions_without_directional_lights(device, tmp_path):
    scene = replace(_scene(tmp_path, 'cylinder', False, .22), lights=())
    panel = AreaEmitter((.15, 0., 1.), (.15, 0., 0.), (0., -.5, 0.), (10.,)*3)
    studio = StudioLighting(environment_radiance=0., emitters=(panel,))
    renderer = _renderer(device, 'realtime', studio=studio, specular_aa='adaptive')
    with renderer.open_scene(scene) as session:
        first = _layers(session, _shot(scene))
        assert first[12, 32, 0, 0] > 0.
        assert session.diagnostics()['lighting']['subpixel']['two_point_jobs'] > 0
        np.testing.assert_array_equal(first, _layers(session, _shot(scene)))


def test_subpixel_highlight_stops_at_foreground_depth_winner(device, tmp_path):
    # A green front plane starts midway across the red cylinder's peak.
    # Translating the sensor moves the edge over all four coverage sites.
    base = _scene(tmp_path, 'cylinder', False, .12)
    wall = Instance(12, 'plane', 'green', 'root', Pose((.75, 0., .5)))
    scene = replace(base, key='occlusion', meshes=base.meshes + (_surface(tmp_path, 'plane'),),
                    instances=base.instances + (wall,),
                    materials=(Material('surface', (.04, 0., 0.), 1., .12),
                               Material('green', (0., .04, 0.), 1., .35)))
    shots = [_shot(scene, shift=t) for t in (-.375, 0., .375)]
    with _open(device, scene) as session:
        old = np.stack([_layers(session, shot) for shot in shots])
    with _open(device, scene, specular_aa='adaptive') as session:
        new = np.stack([_layers(session, shot) for shot in shots])
    np.testing.assert_array_equal(new[..., 2:, 3], old[..., 2:, 3])
    np.testing.assert_allclose(new[..., 0, 3], old[..., 0, 3], atol=1e-5, rtol=0.)
    assert np.all(new[:, 12, 31, 0, 0] > 0.)
    assert np.all(new[:, 12, 33, 0, 1] > 0.)
    assert np.all(new[1, 12, 32, 0, :2] > 0.)
    np.testing.assert_allclose(new[:, 12, 33, 0, :3], old[:, 12, 33, 0, :3], atol=1e-6)
    np.testing.assert_allclose(new[:, 12, 31, 0, 1], 0., atol=1e-6)
