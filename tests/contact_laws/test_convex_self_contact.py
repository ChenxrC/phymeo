"""ME10-115734. Preserve the FP32 matrices, including rounding at the shared edge."""

import json
from pathlib import Path

import numpy as np
import pytest

FIXTURE = Path(__file__).parent.parent / "fixtures" / "convex_self_contact"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_convex_mesh_horizon_and_initial_hull(device):
    tx = pytest.importorskip("tyx")
    if device != "cpu" and not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    from tyx.compat import warp as wp

    import mujoco_tyx
    from mujoco_tyx._src import types
    from phymeo import compile_phymeo_native
    from phymeo._multibody import primitive
    from phymeo.backends._phycore_owners import _tyx_record, bind_tyx_data
    from phymeo.builders.native_assembly import NativeAssetInstance

    asset = NativeAssetInstance("arm", str(FIXTURE / "physics_authoring_self_collision.urdf"),
                                drive_mode="scalar_pd")
    compiled = compile_phymeo_native(timestep=.001, gravity=(0., 0., -9.81), integrator="euler",
                                     assets=(asset,), static_shapes=(), rigid_shapes=(),
                                     cpu=device == "cpu").compilation
    with wp.ScopedDevice(device), wp.use_cpu_mode("cpu_llvm"):
        model = compiled.upload_model(primitive)
        bank = compiled.create_initial_bank(primitive, model, nworld=1, nconmax=64, njmax=128)
        data = bind_tyx_data(model, bank, types)
        solver_model = _tyx_record(model, types)
        for pose in json.loads((FIXTURE / "poses.json").read_text()):
            pos = np.array(pose["geom_pos"], np.float32)
            rot = np.array(pose["geom_rotation"], np.float32)
            data.geom_xmat.assign(rot[None])
            # Both meshes are boxes. Reference depth comes from the 15 SAT axes.
            for shift in (0., -1.e-6, 1.e-6, .02):
                moved = pos.copy()
                moved[1, 2] += shift
                data.geom_xpos.assign(moved[None])
                mujoco_tyx.collision(solver_model, data)
                count = int(data.nacon.numpy()[0])
                if shift == .02:
                    assert count == 0
                    continue
                assert int(data.ncollision.numpy()[0]) == 1
                assert 0 < count <= 4, (pose["step"], shift)
                np.testing.assert_allclose(data.contact.dist.numpy()[:count],
                                           pose["sat_signed_m"], atol=2.e-6)
                normal = data.contact.frame.numpy()[:count, 0]
                np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1., atol=1.e-5)
                assert np.all(normal @ (moved[1] - moved[0]) > 0)


@pytest.mark.cuda
def test_cylinder_box_pairs_share_code_not_counters(monkeypatch):
    """Three disjoint contacts exercise each member of the bounded CUDA specialization."""
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    from tyx.compat import warp as wp

    import mujoco_tyx
    from mujoco_tyx._src import collision_convex as convex
    from mujoco_tyx._src import types
    from phymeo import compile_phymeo_native
    from phymeo._multibody import primitive
    from phymeo.backends._phycore_owners import _tyx_record, bind_tyx_data
    from phymeo.builders.native_assembly import NativeRigidShape

    launches = []
    launch = convex._launch_convex

    def track(kernel, **kwargs):
        launches.append((kernel, *kwargs["inputs"][:3]))
        launch(kernel, **kwargs)

    monkeypatch.setattr(convex, "_launch_convex", track)
    kinds = ("cylinder", "cylinder", "cylinder", "box", "box", "box")
    shapes = tuple(NativeRigidShape(
        f"g{i}", kind, (.1, .1) if kind == "cylinder" else (.1, .1, .1),
        (.18 * (i % 2), float(i // 2), 0.), mass=1.,
    ) for i, kind in enumerate(kinds))
    compiled = compile_phymeo_native(timestep=.001, gravity=(0., 0., 0.), integrator="euler",
                                     assets=(), static_shapes=(), rigid_shapes=shapes).compilation
    with wp.ScopedDevice("cuda:0"):
        model = compiled.upload_model(primitive)
        bank = compiled.create_initial_bank(primitive, model, nworld=1, nconmax=64, njmax=128)
        data = bind_tyx_data(model, bank, types)
        # collision() consumes world transforms directly, without a preceding FK pass.
        data.geom_xpos.assign(np.array([[shape.position for shape in shapes]], dtype=np.float32))
        data.geom_xmat.assign(np.tile(np.eye(3, dtype=np.float32), (1, len(shapes), 1, 1)))
        mujoco_tyx.collision(_tyx_record(model, types), data)
        assert len(launches) == 3
        assert len({id(row[0]) for row in launches}) == 1
        assert len({row[3] for row in launches}) == 3
        count = int(data.nacon.numpy()[0])
        pairs = np.sort(data.contact.geom.numpy()[:count], axis=1)
        assert {tuple(pair) for pair in pairs} == {(0, 1), (2, 3), (4, 5)}
        assert np.count_nonzero(pairs[:, 0] == 4) == 4
        np.testing.assert_allclose(data.contact.dist.numpy()[:count], -.02, atol=2.e-5)
