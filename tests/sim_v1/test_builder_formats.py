from pathlib import Path

import numpy as np
import pytest

from phymeo import sim

ROOT = Path(__file__).resolve().parents[1] / "reference_newton/robot"


def test_three_authored_units_and_formats_use_the_public_host_solver():
    pytest.importorskip("pxr.Usd")
    trajectories = []
    for loader, name in [("add_urdf", "arm.urdf"), ("add_mjcf", "arm.mjcf.xml"),
                         ("add_usd", "arm.usda"), ("add_usd", "arm_cm_y.usda")]:
        b = sim.ModelBuilder(world_key=17)
        arm = getattr(b, loader)(ROOT/name, name="arm", base_position=[0.5, 0, 0])
        b.set_drive(arm, kp=10, kd=1, effort_limit=[12, 8])
        model = b.finalize()
        a, out, u = model.state(), model.state(), model.control()
        u.set_joint_targets(arm, feedforward=[0.1, 0.2])
        path = []
        with sim.solvers.SolverArticulation(model) as solver:
            for _ in range(12):
                assert solver.step(a, out, u, dt=.001).accepted == (True,)
                path.append(np.r_[out.joint_q, out.joint_qd])
                a, out = out, a
        trajectories.append(path)
    for value in trajectories[1:]:
        np.testing.assert_allclose(value, trajectories[0], rtol=2e-6, atol=2e-8)


def test_public_floating_builder_offsets_drive_indices_and_checks_passive_limits():
    builder = sim.ModelBuilder()
    arm = builder.add_floating_urdf(ROOT/"arm.urdf", actuated_joints=["slide"])
    m = builder.finalize()
    assert (m.nq, m.nv, m.nd) == (9, 8, 1)
    assert m.instance(arm).record.drive_q_indices == (8,)
    assert m.instance(arm).record.drive_v_indices == (7,)
    assert m.drive_effort_limit.tolist() == [8]
    assert m.initial_q.tolist() == [0, 0, 0, 0, 0, 0, 1, 0, 0]
    with pytest.raises(ValueError, match="position"):
        builder.set_initial_state(arm, q=[0, 0, 0, 0, 0, 0, 1, 4, 0], qd=np.zeros(8))
