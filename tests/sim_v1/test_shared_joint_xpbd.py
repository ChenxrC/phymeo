"""Cross-solver acceptance on a single frozen revolute/prismatic arm."""

import os
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from phymeo import sim

pytestmark = pytest.mark.tyx
DT = 0.001


def require_cuda():
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available():
        pytest.skip("requires a CUDA device")


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def joint_device(request):
    if request.param == "cuda:0":
        require_cuda()
    return request.param


def arm_builder():
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_urdf(
        Path(sim.__file__).with_name("arm.urdf"), name="arm", actuated_joints=("yaw",)
    )
    return builder, arm


def advance(model, solver, control, steps=1):
    a, out = model.state(), model.state()
    for _ in range(steps):
        receipt = solver.step(a, out, control, None, dt=DT)
        assert receipt.status is sim.StepStatus.ACCEPTED, receipt.reason
        a, out = out, a
    state = a.snapshot()
    assert state.model_id == model.model_id
    assert state.stamps == (receipt.progress[0].stamp,)
    assert state.stamps[0].tick == steps and state.time == (steps * DT,)
    if steps == 1:
        np.testing.assert_array_equal(out.joint_q, model.initial_q)
        np.testing.assert_array_equal(out.joint_qd, model.initial_qd)
    return state


def yaw_case(device):
    builder, arm = arm_builder()
    model = builder.finalize(device=device)
    control = model.control()
    control.set_joint_targets(arm, feedforward=(2.0,))
    return model, control, model.lookup(arm, "link", "tool")


def assert_yaw_step(model, solver, control, tool):
    # Arm URDF at rest. The tool COM is (0.5625, 0.125) from the yaw axis,
    # and the slider points along +Y. Its mass couples slide to yaw.
    mass = [[0.1 + 0.25**2 + 0.1 + 0.5 * (0.5625**2 + 0.125**2), 0.5 * 0.5625], [0.5 * 0.5625, 0.5]]
    velocity = DT * np.linalg.solve(mass, [2.0, 0.0])
    q = DT * velocity
    yaw, slide = q
    position = [
        0.25 + 0.5 * np.cos(yaw) - slide * np.sin(yaw),
        -0.5 + 0.5 * np.sin(yaw) + slide * np.cos(yaw),
        0.125,
    ]
    angle = (yaw + np.pi / 2) / 2
    rotation = np.array([0.0, 0.0, np.sin(angle), np.cos(angle)])

    state = advance(model, solver, control)
    xyz, xyzw = sim.link_pose(model, state, tool)
    np.testing.assert_array_equal(state.drive_effort, [2.0, 0.0])
    np.testing.assert_allclose(state.joint_qd, velocity, atol=2e-9, rtol=0)
    np.testing.assert_allclose(state.joint_q, q, atol=2e-12, rtol=0)
    np.testing.assert_allclose(xyz, position, atol=2e-12, rtol=0)
    sign = np.sign(np.dot(xyzw, rotation))
    np.testing.assert_allclose(sign * np.asarray(xyzw), rotation, atol=2e-12, rtol=0)


def test_same_cpu_model_yaw_drive_and_tool_pose():
    pytest.importorskip("tyx")
    from tyx.compat import warp as wp

    model, control, tool = yaw_case("cpu")
    with wp.use_cpu_mode("cpu_llvm"):
        for cls in (
            sim.solvers.SolverArticulation,
            sim.solvers.SolverPhyCore,
            sim.solvers.SolverXPBD,
        ):
            with cls(model) as solver:
                assert_yaw_step(model, solver, control, tool)


def check_cuda_yaw_backends(*, include_native):
    require_cuda()
    model, control, tool = yaw_case("cuda:0")
    backends = [
        ("tyx:cuda", sim.solvers.SolverXPBD),
        ("mujoco_tyx", partial(sim.solvers.SolverPhyCore, use_mujoco_tyx=True)),
    ]
    if include_native:
        backends.append(("phycore_cuda", sim.solvers.SolverPhyCore))
    for expected, create in backends:
        with create(model) as solver:
            actual = (
                solver.capabilities.backend
                if isinstance(solver, sim.solvers.SolverXPBD)
                else solver.backend
            )
            assert actual == expected
            assert_yaw_step(model, solver, control, tool)


@pytest.mark.cuda
def test_cuda_yaw_xpbd_and_mujoco_tyx(monkeypatch):
    monkeypatch.delenv("PHYMEO_PHYCORE_SOURCES", raising=False)
    check_cuda_yaw_backends(include_native=False)


@pytest.mark.cuda
def test_cuda_yaw_with_native_phycore():
    if not os.environ.get("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("native comparison requires PHYMEO_PHYCORE_SOURCES")
    check_cuda_yaw_backends(include_native=True)


@pytest.mark.cuda
def test_joint_xpbd_same_loop_on_cpu_and_cuda():
    require_cuda()
    builder, arm = arm_builder()
    readings = []
    for device in ("cpu", "cuda:0"):
        model = builder.finalize(device=device)
        tool = model.lookup(arm, "link", "tool")
        control = model.control()
        control.set_joint_targets(arm, feedforward=(2.0,))
        with sim.solvers.SolverXPBD(model) as solver:
            assert (
                solver.capabilities.backend == {"cpu": "tyx:cpu_llvm", "cuda:0": "tyx:cuda"}[device]
            )
            frame = advance(model, solver, control)
            xyz, xyzw = sim.link_pose(model, frame, tool)
            readings.append((frame.joint_q, frame.joint_qd, xyz, xyzw))
            np.testing.assert_array_equal(frame.drive_effort, [2.0, 0.0])
    assert readings[0][0][0] > 0 and readings[0][0][1] < 0
    for cpu, cuda in zip(*readings, strict=True):
        np.testing.assert_allclose(cuda, cpu, rtol=0, atol=2e-12)


@pytest.mark.parametrize("bound, direction", [(-0.1, -1.0), (0.25, 1.0)])
@pytest.mark.parametrize("compliance", [0.0, 1e-6])
def test_joint_xpbd_projects_coupled_stops(bound, direction, compliance, joint_device):
    pytest.importorskip("tyx")
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"), actuated_joints=("slide",))
    builder.set_initial_state(arm, q=(0.0, bound), qd=(0.0, 0.0))
    model = builder.finalize(device=joint_device)
    control = model.control()
    control.set_joint_targets(arm, feedforward=(direction * 2.0,))
    with sim.solvers.SolverXPBD(model, joint_limit_compliance=compliance) as solver:
        state = advance(model, solver, control)
    # The stop impulse is opposite the drive. Hard stops cancel all motion;
    # soft stops retain penetration in proportion to the reaction.
    reaction = state.contact_effort[1]
    assert direction * reaction < 0
    np.testing.assert_allclose(state.joint_q[1] - bound, -compliance * reaction, atol=2e-14)
    if not compliance:
        np.testing.assert_allclose(state.joint_qd, 0.0, atol=2e-14)
        np.testing.assert_allclose(reaction, -direction * 2.0, atol=2e-12)
    else:
        assert direction * state.joint_qd[1] > 0 and direction * state.joint_qd[0] < 0


def test_yaw_effort_drives_slide_into_lower_stop(joint_device):
    pytest.importorskip("tyx")
    builder, arm = arm_builder()
    lower = -0.1
    clearance = 1e-6
    builder.set_initial_state(arm, q=(0.0, lower + clearance), qd=(0.0, 0.0))
    model = builder.finalize(device=joint_device)
    control = model.control()
    control.set_joint_targets(arm, feedforward=(2.0,))
    with sim.solvers.SolverXPBD(model) as solver:
        state = advance(model, solver, control)
    np.testing.assert_allclose(state.joint_q[1], lower, atol=2e-14, rtol=0)
    np.testing.assert_allclose(state.joint_qd[1], -clearance / DT, atol=2e-14, rtol=0)
    assert state.joint_q[0] > 0
    # M(q)*qdd = [2, reaction]. The hard stop fixes the slide displacement.
    m00 = 0.1 + 0.25**2 + 0.1 + 0.5 * (0.5625**2 + (0.125 + lower + clearance) ** 2)
    m01 = 0.5 * 0.5625
    slide_acc = -clearance / DT**2
    yaw_acc = (2.0 - m01 * slide_acc) / m00
    expected_reaction = m01 * yaw_acc + 0.5 * slide_acc
    np.testing.assert_allclose(state.contact_effort, [0.0, expected_reaction], rtol=0, atol=2e-12)


def test_joint_stop_iteration_rejection_can_retry_from_same_buffer(joint_device):
    pytest.importorskip("tyx")
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    builder.set_initial_state(arm, q=(2 * np.pi / 3, 0.25), qd=(0.0, 0.0))
    model = builder.finalize(device=joint_device)
    control = model.control()
    control.set_joint_targets(arm, feedforward=(2.0, 2.0))
    a, out = model.state(), model.state()
    with sim.solvers.SolverXPBD(model, iterations=1, tolerance=1e-13) as solver:
        rejected = solver.step(a, out, control, None, dt=DT)
        assert rejected.status is sim.StepStatus.REJECTED, rejected.reason
        np.testing.assert_array_equal(a.joint_q, model.initial_q)
        np.testing.assert_array_equal(a.joint_qd, model.initial_qd)
        np.testing.assert_array_equal(out.joint_q, model.initial_q)
        np.testing.assert_array_equal(out.joint_qd, model.initial_qd)
        assert a.stamps[0].tick == 0 and out.stamps == ()
        control.set_joint_targets(arm, feedforward=(-2.0, -2.0))
        accepted = solver.step(a, out, control, None, dt=DT)
        assert accepted.status is sim.StepStatus.ACCEPTED, accepted.reason
        assert out.stamps[0].tick == 1
        assert np.all(out.joint_q < model.initial_q)
    with sim.solvers.SolverXPBD(model, iterations=1, tolerance=1e-13) as fresh:
        baseline = advance(model, fresh, control)
    np.testing.assert_array_equal(out.joint_q, baseline.joint_q)
    np.testing.assert_array_equal(out.joint_qd, baseline.joint_qd)
