"""Exercise first use and reuse of optional device functions without a scene."""
import numpy as np
import pytest
from tyx.compat import warp as wp

from mujoco_tyx._src.collision_primitive_core import plane_sphere
from mujoco_tyx._src.collision_sdf import sphere
from mujoco_tyx._src.ray import ray_sphere
from mujoco_tyx._src.sensor import _clock
from phymeo._multibody._triangle_surfaces import _nearest_edge


@wp.kernel
def _probe(times: wp.array[float], result: wp.array2d[float]):
    i = wp.tid()
    origin = wp.vec3(0., 0., 0.)
    z = wp.vec3(0., 0., 1.)
    center = wp.vec3(0., 0., 2.)
    gap, point = plane_sphere(z, origin, center, 0.5)
    distance, normal = ray_sphere(center, 0.25, origin, z)
    edge = _nearest_edge(wp.vec3(0., 1., 0.25), origin, z)
    result[i, 0] = _clock(times, i)
    result[i, 1] = gap
    result[i, 2] = point[2]
    result[i, 3] = sphere(center, wp.vec3(0.5, 0., 0.))
    result[i, 4] = distance
    result[i, 5] = normal[2]
    result[i, 6] = edge[2]


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_optional_device_functions(device):
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA required")
    for n in (2, 7):
        times = np.arange(n, dtype=np.float32)
        out = wp.zeros((n, 7), dtype=float, device=device)
        wp.launch(_probe, dim=n, inputs=[wp.array(times, dtype=float, device=device), out], device=device)
        expected = np.tile([0., 1.5, 0.75, 1.5, 1.5, -1., 0.25], (n, 1))
        expected[:, 0] = times
        np.testing.assert_allclose(out.numpy(), expected, atol=1.e-6)


def test_primitive_dispatch_is_local_to_the_model(monkeypatch):
    """Alternating two models must not grow or mutate a static kernel table."""
    from types import SimpleNamespace

    from mujoco_tyx._src import collision_primitive as primitive
    from mujoco_tyx._src.types import GeomType

    sphere = (GeomType.SPHERE, GeomType.SPHERE)
    box = (GeomType.BOX, GeomType.BOX)
    recorded = []

    class Selected(Exception):
        pass

    def record(pairs, functions):
        recorded.append((pairs, functions))
        raise Selected

    monkeypatch.setattr(primitive, "_primitive_narrowphase", record)
    for pair in (sphere, box, sphere):
        index = primitive.upper_trid_index(len(GeomType), *(g.value for g in pair))
        model = SimpleNamespace(geom_pair_type_count={index: 1})
        with pytest.raises(Selected):
            primitive.primitive_narrowphase(model, None, None, [pair])
    assert recorded == [
        ((pair,), (primitive._PRIMITIVE_COLLISIONS[pair],)) for pair in (sphere, box, sphere)
    ]
