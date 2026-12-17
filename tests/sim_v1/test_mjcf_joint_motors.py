"""Public effort channels must select authored actuator columns on both PhyCore engines."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from phymeo import sim

REFERENCE = Path(__file__).resolve().parents[1] / "reference_newton/robot/h1_motor_reference.json"


def test_h1_motor_map_and_driven_trajectory(record_property):
    cache = os.environ.get("PHYMEO_NEWTON_ASSET_CACHE")
    if not cache:
        pytest.skip("set PHYMEO_NEWTON_ASSET_CACHE to the original H1 asset pack")
    tx = pytest.importorskip("tyx")
    from tyx.compat import warp as wp

    path, = Path(cache).glob("*unitree_h1*/unitree_h1/mjcf/h1.xml")
    oracle = json.loads(REFERENCE.read_text(encoding="utf-8"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == oracle["sha256"]
    motors = oracle["motors"]
    builder = sim.ModelBuilder()
    arm = builder.add_mjcf(path, name="h1")
    devices = [("cpu", [True])]
    if tx.cuda.is_available():
        devices.append(("cuda:0", [True, False] if os.environ.get("PHYMEO_PHYCORE_SOURCES") else [True]))

    for device, selections in devices:
        model = builder.finalize(device=device)
        desc = model.joint_descriptions()["h1"]
        assert desc.drive_names == tuple(m["motor"] for m in motors)
        assert desc.motor_joints == tuple((m["motor"], m["joint"]) for m in motors)
        np.testing.assert_array_equal(desc.drive_q, [m["q"] for m in motors])
        np.testing.assert_array_equal(desc.drive_v, [m["v"] for m in motors])
        native = model.multibody_template.compilation.imported_actuators
        limits = {name: (lo, hi) for name, lo, hi, _, _ in desc.limits}
        for m, cap in zip(motors, model.drive_effort_limit, strict=True):
            row = native[m["ctrl"]]
            assert (row.name, row.target) == ("h1::" + m["motor"], "h1::" + m["joint"])
            assert row.gear[0] == m["gear"] == 1
            assert row.control_range == tuple(m["bounds"]) == (-cap, cap)
            assert row.force_range is None
            np.testing.assert_allclose(limits[m["joint"]], m["joint_range"], atol=2e-7, rtol=0)
        fk = model.kinematics("h1")
        knee = model.lookup(arm, "joint", "left_knee_joint")
        channel = desc.drive_names.index("left_knee_joint")
        for use_tyx in selections:
            with wp.use_cpu_mode("cpu_llvm"), sim.solvers.SolverPhyCore(model, use_mujoco_tyx=use_tyx) as solver:
                assert solver.backend == ("mujoco_tyx" if use_tyx else "phycore_cuda")
                a, out, control = model.state(), model.state(), model.control()
                for expected in oracle["frames"]:
                    effort = np.zeros(len(motors))
                    effort[channel] = expected["command"]
                    control.set_joint_targets(arm, feedforward=effort)
                    receipt = solver.step(a, out, control, dt=oracle["timestep"])
                    assert receipt.status == sim.StepStatus.ACCEPTED, receipt.reason
                    assert out.time[0] == pytest.approx(expected["time"])
                    sample = solver.observe_joint_effort(out, knee)
                    assert sample.external == 0. and sample.drive == expected["motor_force"]
                    np.testing.assert_array_equal(out.drive_effort, expected["actuator_torque"])
                    np.testing.assert_array_equal(solver._owner.read("qfrc_applied"), 0.)
                    np.testing.assert_allclose(out.joint_q, expected["q"], atol=2e-7, rtol=2e-5)
                    np.testing.assert_allclose(out.joint_qd, expected["v"], atol=2e-6, rtol=2e-5)
                    pose = fk.published_transforms(out, 0)["left_ankle_link"]
                    np.testing.assert_allclose(pose[:3, 3], expected["ankle_xyz"], atol=3e-7, rtol=0)
                    np.testing.assert_allclose(pose[:3, :3], expected["ankle_rotation"], atol=3e-7, rtol=0)
                    record_property(f"{device}-{solver.backend}-{out.time[0]}", json.dumps({
                        "torque": sample.drive, "knee_q": out.joint_q[motors[channel]["q"]],
                        "knee_v": out.joint_qd[motors[channel]["v"]], "ankle_xyz": pose[:3, 3].tolist(),
                        "q_max_error": float(np.max(np.abs(out.joint_q - expected["q"]))),
                        "v_max_error": float(np.max(np.abs(out.joint_qd - expected["v"]))),
                        "rotation_max_error": float(np.max(np.abs(pose[:3, :3] - expected["ankle_rotation"]))),
                        "xyz_max_error": float(np.max(np.abs(pose[:3, 3] - expected["ankle_xyz"]))),
                    }))
                    a, out = out, a

                # Distinct signed commands check every public column at execution independently of the three saturation frames.
                pattern = (np.arange(len(motors)) + .5) * .5 * np.where(np.arange(len(motors)) % 2, -1., 1.)
                control.set_joint_targets(arm, feedforward=pattern)
                assert solver.step(a, out, control, dt=.001).status == sim.StepStatus.ACCEPTED
                actual = solver._owner.read("qfrc_actuator")[0]
                np.testing.assert_array_equal(actual[list(desc.drive_v)], pattern)


def test_named_motor_uses_transmission_and_preserves_external_effort(tmp_path):
    pytest.importorskip("tyx")
    from tyx.compat import warp as wp

    path = tmp_path / "arm.xml"
    path.write_text("""<mujoco><worldbody>
      <body name="root"><freejoint name="floating"/><geom type="sphere" size=".03"/>
        <body name="upper" pos=".15 0 0"><joint name="yaw"/><geom type="sphere" size=".03"/>
          <body name="lower" pos=".15 0 0"><joint name="elbow"/><geom type="sphere" size=".03"/>
          </body></body></body></worldbody>
      <actuator><motor name="tool_motor" joint="elbow" gear="-2" ctrlrange="-1 4" forcerange="-1 3"/>
                <motor name="base_motor" joint="yaw" gear="3" ctrlrange="-4 4"/></actuator>
    </mujoco>""", encoding="utf-8")
    builder = sim.ModelBuilder()
    arm = builder.add_mjcf(path, name="arm", actuated_joints=("elbow",))
    model = builder.finalize(device="cpu")
    np.testing.assert_array_equal(model.drive_effort_limit, [6.])
    elbow = model.lookup(arm, "joint", "elbow")
    a, out, control = model.state(), model.state(), model.control()
    control.set_external_joint_effort(elbow, .5)
    with wp.use_cpu_mode("cpu_llvm"), sim.solvers.SolverPhyCore(model, use_mujoco_tyx=True) as solver:
        for command, expected in ((5., 2.), (-80., -6.)):
            control.set_joint_targets(arm, feedforward=[command])
            receipt = solver.step(a, out, control, dt=.001)
            assert receipt.status == sim.StepStatus.ACCEPTED, receipt.reason
            sample = solver.observe_joint_effort(out, elbow)
            assert (sample.drive, sample.external) == (expected, .5)
            np.testing.assert_array_equal(solver._owner.read("qfrc_actuator")[0, -2:], [0., expected])
            np.testing.assert_array_equal(solver._owner.read("qfrc_applied")[0, -2:], [0., .5])
            a, out = out, a
