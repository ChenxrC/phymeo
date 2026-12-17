"""SolverPhyCore publishes joint-frame wrenches with their world's solve-time stamp."""

import os

import numpy as np
import pytest

from phymeo import sim


@pytest.mark.parametrize("native", [False, pytest.param(True, marks=pytest.mark.cuda)])
def test_fixed_joint_load_survives_rejection_and_partial_reset(tmp_path, monkeypatch, native):
    tx = pytest.importorskip("tyx")
    if native and (not os.environ.get("PHYMEO_PHYCORE_SOURCES") or not tx.cuda.is_available()):
        pytest.skip("native observation comparison requires a CUDA payload")
    from tyx.compat import warp as wp

    inertia = '<inertia ixx=".1" ixy="0" ixz="0" iyy=".1" iyz="0" izz=".1"/>'
    path = tmp_path / "arm.urdf"
    path.write_text(
        '<robot name="arm"><link name="base"/><link name="arm"><inertial>'
        f'<mass value="1"/>{inertia}</inertial></link><link name="tip"><inertial>'
        f'<origin xyz=".2 0 0"/><mass value="1"/>{inertia}</inertial></link>'
        '<joint name="yaw" type="revolute"><parent link="base"/><child link="arm"/>'
        '<axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="25" velocity="10"/></joint><joint name="mount" type="fixed"><parent link="arm"/>'
        '<child link="tip"/><origin rpy="1.5707963267948966 0 0"/></joint></robot>'
    )
    builder = sim.ModelBuilder(world_key=10)
    builder.add_world(42)
    mounts = []
    for world in (10, 42):
        arm = builder.add_urdf(path, world=world, name="arm")
        builder.set_initial_state(arm, q=(0.2,), qd=(0.0,))
        mounts.append(builder.lookup(arm, "authored_joint", "mount"))
    model = builder.finalize(device="cuda:0" if native else "cpu")
    with wp.use_cpu_mode("cpu_llvm"), sim.solvers.SolverPhyCore(model, fixed_joint_observations=True) as solver:
        state = solver.reset(worlds=[42])
        np.testing.assert_array_equal(state.joint_q, model.initial_q)
        control = model.control()
        for joint in mounts:
            reading = solver.observe_fixed_joint_load(state, joint)
            assert reading.sample_time == 0
            np.testing.assert_allclose(reading.force_n, (0, 9.81, 0), atol=2e-5)
            np.testing.assert_allclose(reading.torque_nm, (0, 0, 1.962), atol=2e-5)
        first = model.state()
        assert solver.step(state, first, control, dt=.001).status is sim.StepStatus.ACCEPTED
        before = solver.observe_fixed_joint_load(first, mounts[0])
        preview = solver.trial_step(first, state, control)
        assert preview.time == (.002, .002)
        assert solver.observe_fixed_joint_load(first, mounts[0]) == before
        solver.rollback()
        assert solver.observe_fixed_joint_load(first, mounts[0]) == before
        assert solver.step(first, state, control, dt=.002).status is sim.StepStatus.REJECTED
        assert solver.observe_fixed_joint_load(first, mounts[0]) == before
        state = solver.reset(worlds=[42])
        assert solver.observe_fixed_joint_load(state, mounts[0]) == before
        with pytest.raises(ValueError, match="current accepted"):
            solver.observe_fixed_joint_load(first, mounts[0])
        def fail(effort):
            raise RuntimeError("ambiguous execution")
        monkeypatch.setattr(solver._owner, "advance", fail)
        assert solver.step(state, model.state(), control, dt=.001).status is sim.StepStatus.UNKNOWN
        with pytest.raises(ValueError, match="current accepted"):
            solver.observe_fixed_joint_load(state, mounts[0])
        with pytest.raises(RuntimeError, match="full reset"):
            solver.reset(worlds=[42])
        assert solver.observe_fixed_joint_load(solver.reset(), mounts[0]).sample_time == 0
