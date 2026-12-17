"""URDF direct motors share the physical transmission and keep external loads independent."""

import numpy as np
import pytest

from phymeo import sim


def slider(tmp_path, motors, *, inputs=()):
    path = tmp_path / "probe.urdf"
    path.write_text("""<robot name="probe"><link name="base"/>
      <link name="tip"><inertial><mass value="1"/>
      <inertia ixx=".25" iyy=".25" izz=".25" ixy="0" ixz="0" iyz="0"/></inertial></link>
      <joint name="slide" type="prismatic"><parent link="base"/><child link="tip"/>
        <axis xyz="1 0 0"/><limit lower="-5" upper="5" effort="3" velocity=".2"/>
      </joint></robot>""")
    builder = sim.ModelBuilder(gravity=(0., 0., 0.))
    arm = builder.add_urdf(path, name="arm", articulation=sim.ArticulationOptions(
        joint_motors=motors, joint_inputs=inputs,
        joint_defaults=(("kp", 500.), ("kd", 50.), ("armature", 0.), ("frictionloss", 0.))))
    return builder.finalize(device="cpu"), arm


@pytest.mark.tyx
def test_urdf_motor_and_external_load(tmp_path):
    from tyx.compat import warp as wp

    model, arm = slider(tmp_path, (sim.JointMotorSpec("motor", "slide", (-3., 3.)),))
    np.testing.assert_array_equal(model.drive_effort_limit, [3.])
    joint = model.lookup(arm, "joint", "slide")
    a, out, control = model.state(), model.state(), model.control()
    control.set_external_joint_effort(joint, .5)
    with wp.use_cpu_mode("cpu_llvm"), sim.solvers.SolverPhyCore(model, use_mujoco_tyx=True) as solver:
        for command, expected in ((80., 3.), (-80., -3.), (.75, .75)):
            control.set_joint_targets(arm, feedforward=[command])
            receipt = solver.step(a, out, control, dt=.001)
            assert receipt.status == sim.StepStatus.ACCEPTED, receipt.reason
            sample = solver.observe_joint_effort(out, joint)
            assert (sample.drive, sample.external) == (expected, .5)
            np.testing.assert_array_equal(solver._owner.read("qfrc_actuator")[0], [expected])
            a, out = out, a


@pytest.mark.parametrize("bounds", [None, (3., -3.), (0., 0.), [1, 2], [0, np.inf], [0, 1.e-50]])
def test_invalid_motor_range(bounds):
    with pytest.raises(ValueError, match="force_range"):
        sim.JointMotorSpec("motor", "slide", bounds)


def test_reject_ambiguous_motor_targets(tmp_path):
    motor = sim.JointMotorSpec("motor", "slide", (-3., 3.))
    with pytest.raises(ValueError, match="independent scalar"):
        slider(tmp_path, (sim.JointMotorSpec("bad", "missing", (-1., 1.)),))
    with pytest.raises(ValueError, match="duplicate motor"):
        slider(tmp_path, (motor, motor))
    with pytest.raises(ValueError, match="active servo"):
        slider(tmp_path, (motor,), inputs=({"name": "slide", "kp": 1.},))
