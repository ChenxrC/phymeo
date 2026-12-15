"""Reflection motion negotiation, camera resets and diagnostic readback."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from phymeo_rendering.backends import BackendUnavailableError
from phymeo_rendering.gpu_lighting import GpuLightingRenderer
from phymeo_rendering.scene import Pose
from test_gpu_diffuse_transport import _options
from test_gpu_lighting import device, corner
from test_gpu_lighting_output import _Readback, _session, CAMERA, FRAME
import test_native_indirect_device as indirect


@pytest.mark.parametrize('mode', [None, 1, True, '', [], 'on', 'ADAPTIVE'])
def test_motion_requires_explicit_mode(mode):
    with pytest.raises(ValueError, match='reflection_motion'):
        GpuLightingRenderer(**_options(ray_budget='variance', reflection_motion=mode))


@pytest.mark.parametrize('budget', ['full', 'adaptive', 'adaptive_glossy', 'adaptive_indirect',
                                    'balanced', 'paired'])
def test_motion_requires_queue_only_variance_or_realtime(budget):
    with pytest.raises(ValueError, match='reflection_motion'):
        GpuLightingRenderer(**_options(ray_budget=budget, reflection_motion='adaptive'))


def _mock_renderer(monkeypatch, root, **options):
    renderer = GpuLightingRenderer(**_options(**options))
    lib = _Readback()
    owner = _session(lib)._owner
    owner._delegate.area_light_grid = owner._delegate.secondary_area_light_grid = 4
    owner.diagnostics = lambda: {'area_light_budget': {}}
    monkeypatch.setattr(renderer._renderer, 'open_scene', lambda _: owner)
    native = owner._delegate.device
    native._area_light_grid = 4
    native.shader_directory = root
    native.shader_sha256 = {}
    native._shader_filename = lambda stage: 'resident_footprint_transport.frag.spv'
    monkeypatch.setattr(Path, 'read_bytes', lambda path: bytes(20))
    for name in ('setup', 'setup_scheduled', 'setup_cache', 'setup_diffuse', 'layers', 'cache_info'):
        setattr(lib, 'pr_resident_lighting_' + name, Mock(return_value=0))
    lib.pr_resident_lighting_capture = Mock(side_effect=lib.pr_resident_lighting_capture)
    return renderer, lib, owner._delegate.scene


@pytest.mark.parametrize('mode,flag', [('off', 0), ('diagnostic', 64), ('adaptive', 128)])
@pytest.mark.parametrize('budget,code,aa', [('variance', 15, 'off'), ('realtime', 63, 'adaptive')])
def test_motion_selection_and_readback(monkeypatch, tmp_path, mode, flag, budget, code, aa):
    renderer, lib, scene = _mock_renderer(monkeypatch, tmp_path, ray_budget=budget,
                                          specular_aa=aa, reflection_motion=mode)
    calls = []

    def motion(handle, ptr, size):
        calls.append(size)
        np.ctypeslib.as_array(ptr, (size//4,)).fill(len(calls))
        return 0

    if flag:
        lib.pr_resident_lighting_reflection_motion = Mock(side_effect=motion)
    with renderer.open_scene(scene) as session:
        assert lib.pr_resident_lighting_setup_cache.call_args.args[-2:] == (code | flag, 4)
        hashes = session._owner._delegate.device.shader_sha256
        assert ('lighting_temporal_motion.comp.spv' in hashes) == bool(flag)
        assert ('lighting_temporal.comp.spv' in hashes) != bool(flag)
        with pytest.raises(RuntimeError, match='capture|reflection_motion'):
            session.read_reflection_motion()
        session.capture(FRAME, CAMERA)
        assert session.diagnostics()['lighting']['reflection_motion'] == mode
        assert not calls
        if not flag:
            with pytest.raises(RuntimeError, match='reflection_motion'):
                session.read_reflection_motion()
            return
        first = session.read_reflection_motion()
        assert first.dtype == np.float32 and first.shape == (3, 7, 2, 4)
        np.testing.assert_array_equal(session.read_reflection_motion(), 2.)
        np.testing.assert_array_equal(first, 1.)
        assert calls == [first.nbytes]*2
        lib.result = None
        with pytest.raises(RuntimeError, match='readback failed'):
            session.capture(FRAME, CAMERA)
        with pytest.raises(RuntimeError, match='capture'):
            session.read_reflection_motion()


@pytest.mark.parametrize('change,cut', [
    (dict(id='new'), True), (dict(cx_px=6.), True), (dict(fy_px=10.), True),
    (dict(world_pose=Pose((2., 0., 0.))), True),
    (dict(world_pose=Pose(orientation_xyzw=(0., .6, 0., .8))), True),
    (dict(cx_px=3.375, cy_px=1.5), False),
    (dict(world_pose=Pose((.01, 0., 0.), (0., 0., 0., -1.))), False),
])
def test_motion_resets_on_lens_jump_but_not_jitter(monkeypatch, tmp_path, change, cut):
    renderer, lib, scene = _mock_renderer(monkeypatch, tmp_path, ray_budget='variance',
                                          reflection_motion='adaptive', diffuse_scheduling='split')
    lib.pr_resident_lighting_reflection_motion = Mock()
    with renderer.open_scene(scene) as session:
        assert lib.pr_resident_lighting_setup_diffuse.call_args.args[-3:] == (143, 4, 1)
        session.capture(FRAME, CAMERA, lens_cameras=(CAMERA, CAMERA))
        session.capture(FRAME, CAMERA, lens_cameras=(CAMERA, replace(CAMERA, **change)))
        session.capture(FRAME, CAMERA)
        assert lib.resets == [True, cut, True]


@pytest.mark.parametrize('suffix', ['lighting_temporal_motion.comp.spv', '.cache.comp.spv'])
def test_motion_enforces_matched_shaders(device, tmp_path, monkeypatch, suffix):
    scene = corner(tmp_path)
    read = Path.read_bytes

    def remove_marker(path):
        data = read(path)
        if path.name.endswith(suffix):
            assert b'PR_REFLECTION_MOTION_ABI\0' in data
            return data.replace(b'PR_REFLECTION_MOTION_ABI\0', b'XX_REFLECTION_MOTION_ABI\0')
        return data

    monkeypatch.setattr(Path, 'read_bytes', remove_marker)
    with pytest.raises(BackendUnavailableError, match='matching temporal and cache'):
        with GpuLightingRenderer(**_options(**device, ray_budget='variance',
                                           reflection_motion='adaptive')).open_scene(scene):
            pytest.fail('incompatible motion shaders were accepted')


def test_motion_and_layers_share_staging_in_either_order(device, tmp_path):
    scene = corner(tmp_path)
    renderer = GpuLightingRenderer(**_options(**device, ray_budget='variance', reflection_motion='diagnostic'))
    with renderer.open_scene(scene) as session:
        rgba = session.capture(*indirect.IndirectDevice().frame())
        first = session.read_reflection_motion()
        layers = session.read_layers()
        assert layers.shape == (*rgba.shape[:2], 4, 4)
        assert first.shape == (*rgba.shape[:2], 2, 4)
        assert np.isfinite(first).all() and np.isfinite(layers).all()
        np.testing.assert_array_equal(session.read_reflection_motion(), first)
        info = session.diagnostics()['lighting']
        assert info['cache_readback_bytes'] == 32
        assert info['cache']['bytes'] == 32 + 3*first.nbytes
