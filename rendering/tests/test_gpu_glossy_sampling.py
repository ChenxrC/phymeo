"""Check rough reflection integration on a lit red wall over a plane."""
import numpy as np

from phymeo_rendering.gpu_lighting import GpuLightingRenderer
from phymeo_rendering.studio import StudioLighting
from test_gpu_diffuse_transport import _motion, _options
from test_gpu_lighting import device
from test_gpu_variance_budget import _reflector, _renderer


def test_moving_rough_plane_converges_before_spatial_filter(device, tmp_path):
    # The reference takes a separate 16-ray path with neither the shared
    # packet scratch nor the adaptive ray count. Test signed reflection
    # increments with spatial filtering and full-color temporal AA off.
    scene = _reflector(tmp_path)
    studio = StudioLighting(environment_radiance=0., panel_strength=0.)
    opts = _options(ray_budget='full', reflection_cache='off',
                    rough_reflection_samples=16, studio=studio)
    reference = GpuLightingRenderer(**device, **opts)

    def probe(renderer):
        with renderer.open_scene(scene) as session:
            _motion(session, 0, (0.,), shift=4.25, reset=True)
            _, raw, info = _motion(session, 1, (0.,), spatial=0., aa=0.)
            return raw, info

    ref, _ = probe(reference)
    fixed, _ = probe(_renderer(device, 'paired', studio=studio))
    adaptive, info = probe(_renderer(device, 'realtime', studio=studio))
    assert info['reuse_active']
    assert info['variance']['low_variance_jobs'] > 0
    mask = (ref[..., 2, 3] == 1.) & (ref[..., 3, 3] > 0.)
    assert mask.any()
    np.testing.assert_array_equal(adaptive[..., 2:, 3], ref[..., 2:, 3])
    target = ref[mask][:, 2, 0]
    actual = adaptive[mask][:, 2, 0]
    control = fixed[mask][:, 2, 0]
    assert target.mean() > 0.
    np.testing.assert_allclose(actual.mean(), target.mean(), atol=0., rtol=.10)
    assert np.mean((actual-target)**2) < np.mean((control-target)**2)
