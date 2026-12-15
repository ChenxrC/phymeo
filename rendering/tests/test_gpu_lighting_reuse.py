"""Cross-frame reuse of raw Vulkan transport, independently of temporal AA."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from phymeo_rendering.backends import BackendUnavailableError
from phymeo_rendering.gpu_lighting import GpuLightingRenderer
from phymeo_rendering.studio import AreaEmitter, StudioLighting
from test_gpu_lighting import corner, device
import test_native_indirect_device as indirect


@pytest.mark.parametrize('value', [0, 1, np.bool_(True), None, 'off'])
def test_lighting_reuse_requires_bool(value):
    with pytest.raises(TypeError):
        GpuLightingRenderer(reuse_lighting=value)


def capture(session, shot, **kwargs):
    rgba = session.capture(*shot, **kwargs)
    layers = session.read_layers()
    info = session.diagnostics()['lighting']
    assert info['readback_bytes'] == rgba.nbytes
    assert np.isfinite(layers).all()
    if info['reuse_enabled']:
        reliable = (layers[..., 3, 3] > 0.) & (layers[..., 2, 3] > 0.)
        assert 0 <= info['reused_pixels'] <= np.count_nonzero(reliable)
        if not info['reuse_active']:
            assert info['reused_pixels'] == 0
    return rgba, layers, info


@pytest.mark.parametrize('budget', ['full', 'adaptive'])
def test_reuse_preserves_static_raw_layers_and_resets(device, tmp_path, budget):
    scene = corner(tmp_path)
    shot = indirect.IndirectDevice().frame
    options = dict(**device, ray_budget=budget, panel_samples=16,
                   studio=StudioLighting(environment_radiance=.125, panel_strength=.05))
    with GpuLightingRenderer(**options).open_scene(scene) as baseline:
        original, traced, _ = capture(baseline, shot())
        _, _, disabled = capture(baseline, shot(1))
        assert disabled['history_used'] and not disabled['reuse_enabled'] and not disabled['reuse_active']

    with GpuLightingRenderer(**options, reuse_lighting=True).open_scene(scene) as session:
        first, cold, info = capture(session, shot())
        assert info['reuse_enabled'] and not info['reuse_active']
        np.testing.assert_allclose(first, original, rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(cold, traced, rtol=2e-6, atol=2e-6)
        # Both lobes carry nontrivial signed transport.
        for lobe in (1, 2):
            assert traced[..., lobe, :3].max() > .001
            assert traced[..., lobe, :3].min() < -.0001

        for index in (1, 2, 3):
            _, warm, info = capture(session, shot(index))
            assert info['reuse_active'] and info['reused_pixels'] > 0
            # A cache fed from the denoised image would progressively blur these lobes.
            np.testing.assert_allclose(warm, traced, rtol=2e-6, atol=2e-6)
        counts = session.diagnostics()['device']['resident_readback']
        assert counts['copied_bytes'] == 4 * (first.nbytes + cold.nbytes)
        replay, layers, info = capture(session, shot(4), reset=True)
        assert not info['reuse_active'] and not info['history_used']
        np.testing.assert_allclose(replay, original, rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(layers, traced, rtol=2e-6, atol=2e-6)


def test_reuse_lifecycle_with_lens_and_extent_changes(device, tmp_path):
    scene = corner(tmp_path)
    shot = indirect.IndirectDevice().frame
    with GpuLightingRenderer(**device, reuse_lighting=True).open_scene(scene) as session:
        capture(session, shot())
        # AA can still run when sample reuse is off.
        _, _, info = capture(session, shot(1), temporal=0., aa=.76)
        assert not info['reuse_active']
        for i, epoch, width, active in (
                (2, 0, 64, False),  # lens count change
                (3, 0, 64, True),
                (1, 0, 64, False),  # rewind
                (2, 1, 64, False),  # epoch
                (3, 1, 521, False),  # partial tile across x=512
                (4, 1, 521, True)):
            frame, camera = shot(i, epoch=epoch)
            if width > 512:
                camera = replace(camera, width=width, cx_px=510.)
            dx = .25 if active else 0.
            camera = replace(camera, cx_px=camera.cx_px + dx)
            lens = replace(camera, cx_px=camera.cx_px - .125)
            _, _, info = capture(session, (frame, camera), lens_cameras=(camera, lens), jitter=(dx, 0.))
            assert info['reuse_active'] == active
            if active:
                assert info['reused_pixels'] > 0


def test_new_direct_shadow_and_disocclusion_retrace_immediately(device, tmp_path):
    scene = replace(corner(tmp_path), lights=())
    lamp = AreaEmitter((-1.3, 0., .95), (0., .45, 0.), (0., 0., .30), (16.,) * 3)
    studio = StudioLighting(environment_radiance=0., emitters=(lamp,))
    renderer = GpuLightingRenderer(**device, studio=studio, ray_budget='adaptive', reuse_lighting=True)
    shot = indirect.IndirectDevice().frame
    floor = np.s_[20:44, 24:42]
    exposed = np.s_[20:44, 52:60]
    with renderer.open_scene(scene) as session:
        _, lit, _ = capture(session, shot())
        # A black panel blocks the emitter without moving the receiver. Removing
        # the red wall simultaneously reveals a strip of floor behind it.
        changed = shot(1, block=-.5, wall=10.)
        _, dark, info = capture(session, changed)
        _, reference, _ = capture(session, changed, reset=True)
        assert info['reuse_active']
        np.testing.assert_array_equal(lit[floor][..., 2, 3], 1.)
        np.testing.assert_array_equal(dark[floor][..., 2, 3], 1.)
        assert lit[floor][..., 0, 0].mean() > .01
        assert lit[floor][..., 1, 0].mean() > .001
        assert dark[floor][..., 0, 0].mean() < .1 * lit[floor][..., 0, 0].mean()
        np.testing.assert_array_equal(lit[exposed][..., 2, 3], 2.)
        np.testing.assert_array_equal(dark[exposed][..., 2, 3], 1.)
        for area in (floor, exposed):
            np.testing.assert_allclose(dark[area], reference[area], rtol=2e-6, atol=2e-6)


def test_indirect_only_change_cannot_recursively_reuse_stale_light(device, tmp_path):
    scene = corner(tmp_path)
    # A horizontal light illuminates only the red wall. The floor receives
    # reflected red light, but its direct lighting stays zero even after a
    # blocker is inserted between wall and light.
    studio = StudioLighting(environment_radiance=0., panel_strength=0.)
    shot = indirect.IndirectDevice().frame
    roi = np.s_[20:44, 16:36]
    with GpuLightingRenderer(**device, studio=studio, reuse_lighting=True).open_scene(scene) as session:
        _, lit, _ = capture(session, shot())
        _, _, info = capture(session, shot(1, block=.3))
        assert info['reuse_active']
        _, refreshed, _ = capture(session, shot(2, block=.3))
        _, reference, _ = capture(session, shot(3, block=.3), reset=True)
        np.testing.assert_allclose(lit[roi][..., 0, :], reference[roi][..., 0, :], atol=2e-6)
        assert lit[roi][..., 1, 0].mean() > .01
        assert reference[roi][..., 1, 0].mean() < .1 * lit[roi][..., 1, 0].mean()
        np.testing.assert_allclose(refreshed[roi], reference[roi], rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize('name', ['_lighting_reuse_area4.frag.spv', 'lighting_accumulate_reuse.comp.spv'])
def test_reuse_rejects_non_reuse_shader(device, tmp_path, monkeypatch, name):
    scene = corner(tmp_path)
    read = Path.read_bytes
    swapped = []

    def wrong_module(path):
        if path.name.endswith(name):
            swapped.append(path.name)
            path = path.with_name(path.name.replace('_reuse', ''))
        return read(path)

    monkeypatch.setattr(Path, 'read_bytes', wrong_module)
    renderer = GpuLightingRenderer(**device, panel_samples=16, reuse_lighting=True)
    with pytest.raises(BackendUnavailableError):
        with renderer.open_scene(scene):
            pytest.fail('accepted a shader without reuse support')
    assert len(swapped) == 1

def test_motion_reuses_reprojected_diffuse_but_refreshes_gloss(device, tmp_path):
    scene = corner(tmp_path)
    shot = indirect.IndirectDevice().frame
    studio = StudioLighting(environment_radiance=.125, panel_strength=.05)
    with GpuLightingRenderer(**device, studio=studio, reuse_lighting=True).open_scene(scene) as session:
        _, old, _ = capture(session, shot())
        frame, camera = shot(1)
        moved = frame, replace(camera, cx_px=camera.cx_px + 1.)
        _, warm, info = capture(session, moved)
        _, fresh, _ = capture(session, moved, reset=True)
        assert info['reused_pixels'] > 0
        # A one-pixel camera shift changes the pixel-seeded directions. Look
        # for previous samples from the pixel to the left, not the same index.
        previous = old[:, :-1, 1, :3]
        diff = warm[:, 1:, 1, :3]
        current = fresh[:, 1:, 1, :3]
        changed = np.max(abs(previous-current), axis=-1) > 1.e-4
        matches = np.max(abs(diff-previous), axis=-1) < 1.e-6
        assert np.count_nonzero(changed & matches) > 10
        np.testing.assert_allclose(warm[..., 2, :], fresh[..., 2, :], rtol=2e-6, atol=2e-6)
        # A reflected object can move with the receiving floor and camera fixed.
        _, old, _ = capture(session, shot(2), reset=True)
        wall = shot(3, wall=.45)
        _, warm, info = capture(session, wall)
        _, fresh, _ = capture(session, wall, reset=True)
        assert info['reused_pixels'] > 0
        floor = np.s_[20:44, 16:40]
        assert np.max(abs(fresh[floor][..., 2, :3]-old[floor][..., 2, :3])) > .001
        np.testing.assert_allclose(warm[..., 2, :], fresh[..., 2, :], rtol=2e-6, atol=2e-6)
