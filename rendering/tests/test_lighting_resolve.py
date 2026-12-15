"""Combined indirect/specular reconstruction and bounded submission contracts."""
import numpy as np
import pytest

from phymeo_rendering.edge_supersampling import capture_edge_supersampled
from phymeo_rendering.lighting_resolve import resolve_lighting
from test_edge_supersampling import Chart, FRAME, VIEW


@pytest.mark.parametrize('scale,threshold', [(1, .12), (2, 0.), (3, .12)])
def test_budget_covers_pilot_supersampling_and_neighbor_halos(scale, threshold):
    results = []
    for budget in [2048**2, 144]:
        session = Chart(.25)
        result, stats = capture_edge_supersampled(
            [session], FRAME, VIEW, exposure_gains=[.25], scale=scale,
            contrast_threshold=threshold, tile_size=96, reconstruction='tent',
            max_capture_pixels=budget)
        assert all(c.width * c.height <= budget for c in session.cameras)
        assert sum(c.width * c.height for c in session.cameras) == stats['pilot_pixels'] + stats['high_res_pixels']
        results.append(result)
    np.testing.assert_array_equal(*results)


def test_transport_budget_default_and_invalid_options():
    class Heavy(Chart):
        def diagnostics(self):
            return dict(display_transform='clip', indirect={'mode': 'occluded_bounce'})
    session = Heavy(.25)
    from dataclasses import replace
    camera = replace(VIEW, width=530, height=510)
    capture_edge_supersampled([session], FRAME, camera, exposure_gains=[.25], scale=1)
    assert len(session.cameras) > 1
    assert max(c.width*c.height for c in session.cameras) <= 512**2
    for limit in [0, 12, 2.5, True, 2048**2+1]:
        with pytest.raises(ValueError):
            capture_edge_supersampled([session], FRAME, VIEW, exposure_gains=[.25], max_capture_pixels=limit)


def fixture():
    x = np.indices((13,19))[1]
    ids = np.where(x < 9, 2, 5)
    depth = np.ones_like(x, dtype=np.float32)
    base = np.repeat(((x%2 + 1)*.2).astype('f4')[..., None], 3, axis=2)
    indirect = base + np.where((ids==2)[...,None], -.08, .03).astype('f4')
    beauty = indirect + np.where((ids==5)[...,None], -.05, .06).astype('f4')
    return base,indirect,beauty,ids,depth


def test_two_signed_replacements_preserve_direct_detail():
    inputs = fixture()
    for strength in [0., 1.]:
        rgb, history, stats = resolve_lighting(*inputs, spatial_strength=strength)
        np.testing.assert_allclose(rgb, inputs[2], atol=1e-6)
        assert stats['color'] is None
        assert history.color is None


def test_motion_and_temporal_history_do_not_cross_cuts():
    inputs = fixture()
    kwargs = dict(jitter=(.25, .25), shot='a')
    _, state, _ = resolve_lighting(*inputs, **kwargs)
    with pytest.raises(ValueError, match='requires motion'):
        resolve_lighting(*inputs, history=state, **kwargs)
    with pytest.raises(ValueError, match='jitter policy'):
        resolve_lighting(*inputs, history=state, shot='a')
    _, _, stats = resolve_lighting(*inputs, history=state, motion=np.zeros((13,19,2)), **kwargs)
    assert all(v['history_available'] for v in stats.values())
    _, _, stats = resolve_lighting(*inputs, history=state, shot='b', jitter=(.25,.25))
    assert all(not v['history_available'] for v in stats.values())
    with pytest.raises(ValueError, match='beauty'):
        resolve_lighting(inputs[0],inputs[1], -inputs[2], *inputs[3:])
