"""Public multibody batch and query contracts, independent of the consumer ABI."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from phymeo import sim


def test_layout_handles_mimic_missing_columns_and_explicit_override():
    names = ("arm::root", "arm::jaw", "tool::jaw")
    layout = sim.DriveLayout.from_template(SimpleNamespace(
        target_names_by_dof=names, scalar_controls=((names[0],),),
        public_joint_bindings=tuple(((n,), (1, 1)) for n in names),
        target_bindings=((names[0], 0, 1., 0.), (names[1], 0, -2., .01)),
        follower_drives=((names[1], 1, 0, -2., .01),), compilation=SimpleNamespace(),
    ))
    assert layout.resolve("root") == (names[0], 0)
    with pytest.raises(ValueError, match="unique"):
        layout.resolve("jaw")
    assert layout.write_indices == (0, -1, -1)
    assert layout.derived == (1,) and layout.unavailable == (2,)
    assert layout.projection([1]) == ((0,), (-2.,), (.01,))
    assert layout.projection([1], velocity=True) == ((0,), (-2.,), (0.,))
    assert np.isnan(layout.projection([2], velocity=True)[2][0])
    assert layout.write_constraints({0: 3, 1: 1})[-1] == (3, 1, -2., .01)
    with pytest.raises(ValueError, match="root"):
        layout.write_constraints({1: 1})
    with pytest.raises(ValueError, match="managed"):
        layout.write_constraints({2: 0})
    with pytest.raises(ValueError, match="column"):
        layout.projection([-1])
    with pytest.raises(ValueError, match="column"):
        layout.write_constraints({3: 0})
    edits = {names[0]: dict(mode="position", kp=10., kd=4., armature=.1, passive_damping=.3),
             names[1]: dict(kd=2.)}
    expanded = layout.parameter_updates(edits, propagate_mimic_gains=True)
    assert expanded[names[1]] == dict(mode="position", kp=10., kd=2.)
    assert layout.parameter_updates(edits)[names[1]] == edits[names[1]] == dict(kd=2.)
    with pytest.raises(ValueError, match="bool"):
        layout.parameter_updates(edits, propagate_mimic_gains=1)


@pytest.mark.parametrize("device,tyx", [("cpu", True), ("cuda:0", True), ("cuda:0", False)])
def test_batch_accept_discard_reset_and_inverse(tmp_path, device, tyx):
    tx = pytest.importorskip("tyx")
    if device != "cpu" and not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    if not tyx and not os.environ.get("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("requires native CUDA payload")
    path = tmp_path / "slider.urdf"
    path.write_text("""<robot name="slider"><link name="base"/>
<link name="link"><inertial><mass value="2"/>
<inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/></inertial></link>
<joint name="slide" type="prismatic"><parent link="base"/><child link="link"/>
<axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="100" velocity="2"/></joint></robot>""")
    template = sim.ModelBuilder(gravity=(0, 0, -9.81))
    template.add_urdf(path, name="arm", actuated_joints=("slide",))
    builder = sim.ModelBuilder(gravity=template.gravity)
    builder.replicate(template, copy_count=3)
    builder.configure_multibody(timestep=.001, solver_options={"solver": "cg", "jacobian": "dense"})
    model = builder.finalize(device=device)
    with sim.solvers.SolverPhyCore(model, use_mujoco_tyx=tyx) as solver:
        with pytest.raises(ValueError, match="contract"):
            solver.batch_execution(contract_version=2)
        batch = solver.batch_execution()
        assert isinstance(batch, sim.BatchExecution)
        positions = batch.read_field("qpos")
        assert positions.shape == (3, 1)
        positions.fill(9.)
        np.testing.assert_array_equal(batch.read_field("qpos"), 0.)
        assert batch is solver.batch_execution()
        assert ("cuda_graph" in batch.execution_modes) == (device != "cpu")
        assert not batch.synchronize() and not batch.discard_pending()
        with pytest.raises(ValueError, match="positive"):
            batch.enqueue_steps(0)
        assert not batch.has_pending
        edit = batch.begin_edit()
        assert batch.has_pending and edit.bank != batch.active_bank
        edit.enqueue()
        if device != "cpu":
            following = batch.begin_edit(continue_commands=True)
            with pytest.raises(RuntimeError, match="stale"):
                edit.enqueue()
            following.enqueue()
        assert batch.discard_pending()
        with pytest.raises(RuntimeError, match="stale"):
            _ = edit.bank
        with pytest.raises(ValueError, match="DOF"):
            batch.prepare_inverse_dynamics([0, 0])
        with batch.prepare_inverse_dynamics() as query:
            assert list(batch.inverse_coordinates()) == [("arm::slide", range(1), "scalar", "native_joint_axis")]
            if device != "cpu":
                with tx.use_stream(batch.storage_binding().stream):
                    indices = tx.Array(np.array([batch.nworld], np.int32), device=device)
                    x = tx.zeros(1, tx.f32, device=device)
                    y = tx.Array(np.array([17.], np.float32), device=device)
                    error = tx.zeros(1, tx.i32, device=device)
                    with pytest.raises(ValueError, match="device buffers"):
                        query.enqueue_selected_into(indices, x, x, 1, error=error)
                    query.enqueue_selected_into(indices, x, y, 1, error=error)
                    batch.storage_binding().stream.synchronize()
                    assert error.numpy()[0] != 0
                    assert y.numpy()[0] == 17.
            acc = np.array([[1.], [-2.]], np.float32)
            forces = np.empty_like(acc)
            query.evaluate_into(acc, forces, worlds=[2, 0])
            np.testing.assert_allclose(forces, 2. * (acc + 9.81), atol=2.e-5)
            forces.fill(33.)
            with pytest.raises(ValueError, match="duplicates"):
                query.evaluate_into(acc, forces, worlds=[0, 0])
            with pytest.raises(ValueError, match="finite"):
                query.evaluate_into(acc * np.nan, forces, worlds=[0, 1])
            np.testing.assert_array_equal(forces, 33.)
            batch.enqueue_steps(2)
            assert batch.read_scalar_joint("arm::slide", 1)["position"] == 0.
            query.evaluate_into(acc, forces, mask=np.array([True, False, True]))
            np.testing.assert_allclose(forces, 2. * (acc + 9.81), atol=2.e-5)
            assert batch.discard_pending() and not batch.synchronize()
            assert batch.read_scalar_joint("arm::slide", 1)["position"] == 0.
            batch.enqueue_steps(2)
            assert batch.synchronize()
            q = batch.read_scalar_joint("arm::slide", 1)["position"]
            assert q < 0.
            batch.reset(np.array([True, False, False]))
            assert batch.read_scalar_joint("arm::slide", 0)["position"] == 0.
            assert batch.read_scalar_joint("arm::slide", 1)["position"] == q
        with pytest.raises(RuntimeError, match="closed"):
            query.evaluate_into(acc, forces, worlds=[0, 1])
