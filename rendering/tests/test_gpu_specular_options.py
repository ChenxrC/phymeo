"""Adaptive specular sampling options, native feature negotiation and counters."""
from pathlib import Path
from unittest.mock import Mock

import pytest

from phymeo_rendering.backends import BackendUnavailableError
from phymeo_rendering.gpu_lighting import GpuLightingRenderer
from test_gpu_diffuse_transport import _options
from test_gpu_lighting import corner, device
from test_gpu_lighting_output import CAMERA, FRAME, _Readback, _session


@pytest.mark.parametrize('value', [None, True, 1, [], '', 'on', 'ADAPTIVE'])
def test_specular_aa_rejects_unknown_options(value):
    with pytest.raises(ValueError, match='specular_aa'):
        GpuLightingRenderer(**_options(ray_budget='variance', specular_aa=value))


@pytest.mark.parametrize('budget', ['full', 'adaptive', 'adaptive_glossy', 'adaptive_indirect',
                                    'balanced', 'paired'])
def test_specular_aa_requires_variance_or_realtime(budget):
    options = _options(ray_budget=budget)
    GpuLightingRenderer(**options, specular_aa='off')
    with pytest.raises(ValueError, match='specular_aa'):
        GpuLightingRenderer(**options, specular_aa='adaptive')


@pytest.mark.parametrize('budget,code', [('variance', 15), ('realtime', 31)])
@pytest.mark.parametrize('split', [False, True])
@pytest.mark.parametrize('option', [{}, {'specular_aa': 'off'}, {'specular_aa': 'adaptive'}])
def test_specular_budget_and_readback(monkeypatch, tmp_path, budget, code, split, option):
    # The original native setup signatures and the 32-byte GPU readback stay
    # unchanged for both cache-only and split diffuse dispatches.
    enabled = option.get('specular_aa') == 'adaptive'
    renderer = GpuLightingRenderer(**_options(ray_budget=budget,
                                              diffuse_scheduling='split' if split else 'fused'), **option)
    lib = _Readback()
    owner = _session(lib)._owner
    delegate = owner._delegate
    delegate.area_light_grid = delegate.secondary_area_light_grid = 4
    owner.diagnostics = lambda: {'area_light_budget': {}}
    monkeypatch.setattr(renderer._renderer, 'open_scene', lambda scene: owner)
    native = delegate.device
    native._area_light_grid = 4
    native.shader_directory = tmp_path
    native.shader_sha256 = {}
    native._shader_filename = lambda stage: 'resident_footprint_transport.frag.spv'
    monkeypatch.setattr(Path, 'read_bytes', lambda path: bytes(20))
    for entry in ('setup', 'setup_scheduled', 'setup_cache', 'layers'):
        setattr(lib, 'pr_resident_lighting_' + entry, Mock(return_value=0))
    if split:
        lib.pr_resident_lighting_setup_diffuse = Mock(return_value=0)
    lib.pr_resident_lighting_capture = Mock(side_effect=lib.pr_resident_lighting_capture)
    counters = [3, 4, 6, 16, 119, 5 if enabled else 0, 25, 2 if enabled else 0, 0, 32]

    def read_counters(handle, out, size):
        assert size == 80
        out[:] = counters
        return 0

    lib.pr_resident_lighting_cache_info = Mock(side_effect=read_counters)
    with renderer.open_scene(delegate.scene) as session:
        setup = lib.pr_resident_lighting_setup_diffuse if split else lib.pr_resident_lighting_setup_cache
        expected = (7, 4, 1, 3, code + (32 if enabled else 0), 4)
        assert setup.call_args.args[2:] == expected + ((1,) if split else ())
        session.capture(FRAME, CAMERA)
        info = session.diagnostics()['lighting']
        assert info['specular_aa'] == option.get('specular_aa', 'off')
        assert info['cache_readback_bytes'] == 32
        assert info['cache'] == dict(rays=119, saved_traversals=0, triangle_hits=25,
                                     saved_shades=0, lenses=0, bytes=32)
        assert info['variance'] == dict(low_variance_jobs=3, high_variance_jobs=4, saved_rays=6, added_rays=16)
        if enabled:
            assert info['subpixel'] == dict(two_point_jobs=5, four_point_jobs=2, extra_shadings=11)
            info['subpixel'].clear()
            assert session.diagnostics()['lighting']['subpixel']['extra_shadings'] == 11
            counters[5] = counters[7] = 0
            session.capture(FRAME, CAMERA, reset=True)
            assert session.diagnostics()['lighting']['subpixel']['extra_shadings'] == 0
        else:
            assert 'subpixel' not in info


@pytest.mark.parametrize('suffix', ['_visibility.frag.spv', '.cache.comp.spv'])
def test_requires_matching_specular_aa_shaders(device, tmp_path, monkeypatch, suffix):
    scene = corner(tmp_path)
    read = Path.read_bytes

    def missing_marker(path):
        data = read(path)
        # The separate sky visibility shader never shades a surface.
        if path.name.endswith(suffix) and path.name != 'resident_sky_visibility.frag.spv':
            assert b'PR_SUBPIXEL_ABI\0' in data
            return data.replace(b'PR_SUBPIXEL_ABI\0', b'XX_SUBPIXEL_ABI\0')
        return data

    monkeypatch.setattr(Path, 'read_bytes', missing_marker)
    options = _options(ray_budget='variance', **device)
    with pytest.raises(BackendUnavailableError, match='visibility and cache shaders'):
        with GpuLightingRenderer(**options, specular_aa='adaptive').open_scene(scene):
            pytest.fail('incompatible visibility and cache shaders were accepted')
    with GpuLightingRenderer(**options).open_scene(scene):
        pass
