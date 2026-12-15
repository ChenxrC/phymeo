"""Opt-in timestamps for opaque lighting, including tile and lens boundaries."""
from dataclasses import replace
import math

import numpy as np
import pytest

from phymeo_rendering.backends import SessionClosedError
from phymeo_rendering.gpu_lighting import GpuLightingRenderer
from phymeo_rendering.studio import StudioLighting
from test_gpu_lighting import corner, device
import test_native_indirect_device as indirect


@pytest.mark.parametrize('value', [None, True, 0, '', 'auto', 'STAGES'])
def test_invalid_timing_rejected_before_open(value):
    with pytest.raises(ValueError, match='timing'):
        GpuLightingRenderer(timing=value)


def _check_snapshot(snapshot, mode, schedule, submissions, parts):
    assert snapshot['mode'] == mode
    assert snapshot['submissions'] == submissions
    assert 0 < snapshot['timestamp_valid_bits'] <= 64
    assert 0 < snapshot['timestamp_period_ns'] < math.inf
    if mode == 'total':
        expected = dict(span=submissions)
    else:
        expected = dict(scene=submissions, sky=submissions, resolve=parts,
                        spatial=1, temporal=1, copy=1)
        if schedule == 'wavefront':
            expected.update(depth=submissions, surface=submissions, queue=parts,
                            direct=parts, glossy=parts, intersect=parts, shade=parts, gather=parts)
        else:
            expected['fused'] = submissions
    assert snapshot['calls'] == expected
    assert snapshot['stamps'] == submissions + sum(expected.values())
    stages = snapshot['stages_ms']
    assert stages.keys() == expected.keys()
    assert all(0 <= ms < math.inf for ms in stages.values())
    assert snapshot['gpu_ms'] > 0
    assert sum(stages.values()) == pytest.approx(snapshot['gpu_ms'], rel=1e-9)
    host = snapshot['host_ms']
    assert host.keys() == {'submit', 'wait', 'query', 'hostcopy', 'capture', 'record', 'upload'}
    assert all(0 <= ms < math.inf for ms in host.values())
    # The fence wait overlaps GPU work. Only host intervals are additive.
    assert host['capture'] + 1e-6 >= sum(ms for k, ms in host.items() if k != 'capture')


@pytest.mark.parametrize('schedule', ['forward', 'wavefront'])
def test_timing_preserves_pixels_and_tracks_only_the_last_capture(device, tmp_path, schedule):
    scene = corner(tmp_path)
    shot = indirect.IndirectDevice().frame
    frame, camera = shot()
    # The last 7 columns require another submission per lens. The first
    # 512 columns contain four 128-wide wave tiles but just one raster tile.
    camera = replace(camera, width=519, height=65, cx_px=491.5)
    lenses = camera, replace(camera, cx_px=camera.cx_px + .25)
    studio = StudioLighting(environment_radiance=.125, panel_strength=.05)
    for mode in ('off', 'total', 'stages'):
        options = {} if mode == 'off' else dict(timing=mode)
        renderer = GpuLightingRenderer(**device, studio=studio, ray_scheduling=schedule, **options)
        with renderer.open_scene(scene) as session:
            with pytest.raises(RuntimeError, match='enable timing' if mode == 'off' else 'capture'):
                session.last_timing()
            rgba = session.capture(frame, camera, lens_cameras=lenses)
            report = session.diagnostics()
            assert report['lighting']['timing'] == mode
            assert report['lighting']['tiles'] == 4
            if mode == 'off':
                with pytest.raises(RuntimeError, match='enable timing'):
                    session.last_timing()
                reference = rgba, session.read_layers()
                continue

            snap = session.last_timing()
            _check_snapshot(snap, mode, schedule, 4, 10 if schedule == 'wavefront' else 4)
            submissions = report['device']['resident_telemetry']['submissions']
            assert session.diagnostics()['device']['resident_telemetry']['submissions'] == submissions
            layers = session.read_layers()
            np.testing.assert_array_equal(rgba, reference[0])
            np.testing.assert_array_equal(layers, reference[1])
            assert session.last_timing() == snap
            detached = session.last_timing()
            detached['calls'].clear()
            detached['stages_ms'].clear()
            detached['host_ms'].clear()
            assert session.last_timing() == snap
            assert session.diagnostics()['device']['resident_telemetry']['submissions'] == submissions + 1

            # Resize and switch to a single lens. No cumulative intervals.
            session.capture(*shot(1))
            _check_snapshot(session.last_timing(), mode, schedule, 1, 1)
            assert snap['submissions'] == 4
        with pytest.raises(SessionClosedError):
            session.last_timing()
        info = session.diagnostics()['device']
        assert info['validation_errors'] == 0
        assert info['live_resources'] == 0
