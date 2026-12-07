"""A frozen public model drives the actual floating HOST owner without redeclaration."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from phymeo import sim
from phymeo.builders.scene_compiler import ArticulationWorld, SceneDeclaration, compile_scene
from phymeo.dynamics.floating_robot import FloatingRobotState
from phymeo.runtime._floating_robot_participant import FloatingRobotCommand
from phymeo.runtime.robot_scene import RobotCommand
from phymeo.sim import _floating_host
from phymeo.sim._floating_host import FloatingHost
from phymeo.sim._publication import KnownRejection
from phymeo.training.resident_stepper import PhysicsStepFailure

ARM = Path(__file__).resolve().parents[1] / "reference_newton" / "robot" / "arm.urdf"
GRAVITY = (0.0, 0.0, -9.81)


def _model(*, drives=None, folded=False):
    builder = sim.ModelBuilder(world_key=17, gravity=GRAVITY)
    handle = builder.add_floating_urdf(
        ARM, name="free_arm", actuated_joints=drives,
        options={"collapse_fixed_joints": folded},
        initial_q=[1, 2, 3, 0, 0, 0, 1, 0.1, 0.02],
        initial_qd=[0.1, 0, 0, 0, 0, 0.2, 0.01, -0.02],
    )
    builder.set_drive(handle, kp=1.0, kd=0.1, effort_limit=1.0)
    return builder.finalize(), handle


@pytest.mark.parametrize("folded", [False, True])
def test_public_floating_model_matches_real_legacy_host_and_publishes_full_v_effort(folded):
    model, handle = _model(folded=folded)
    row = model.instance(handle)
    control = model.control()
    control.set_joint_targets(handle, q=[0.1, 0.02], feedforward=[0.2, -0.1])
    command = FloatingRobotCommand(RobotCommand(
        [0.1, 0.02], target_velocity=[0, 0], effort_limit=[1, 1], feedforward=[0.2, -0.1],
    ))
    # The separate declaration is the independent legacy reference, not public API setup.
    declaration = SceneDeclaration((ArticulationWorld(
        17, row.record.asset, FloatingRobotState(row.q, row.qd),
        kp=np.ones(2), kd=np.full(2, 0.1), effort_limit=np.ones(2), initial_control=command,
    ),))
    with compile_scene(declaration, backend="host") as legacy, sim.solvers.SolverArticulation(
        model, adapter="host_floating",
    ) as solver:
        a, out = model.state(), model.state()
        for tick in range(1, 11):
            receipt = solver.step(a, out, control, dt=0.001)
            assert receipt.accepted == (True,) and receipt.reset_required == (False,)
            assert dict(legacy.step(0.001)) == {17: True}
            raw = legacy.snapshot()[17].raw.robots[17, 1]
            assert out.joint_q.shape == (9,) and out.joint_qd.shape == (8,)
            np.testing.assert_allclose(out.joint_q, raw.q, rtol=0, atol=1e-13)
            np.testing.assert_allclose(out.joint_qd, raw.v, rtol=0, atol=1e-13)
            np.testing.assert_array_equal(out.drive_effort[:6], np.zeros(6))
            np.testing.assert_allclose(out.drive_effort[6:], raw.drive_effort, rtol=0, atol=1e-13)
            np.testing.assert_allclose(out.contact_effort, raw.contact_effort_full, rtol=0, atol=1e-13)
            assert (out.stamps[0].world_key, out.stamps[0].tick) == (17, tick)
            observed = solver.observe()
            np.testing.assert_array_equal(observed.joint_q, out.joint_q)
            np.testing.assert_array_equal(observed.drive_effort, out.drive_effort)
            a, out = out, a
        old = a
        reset = solver.reset()
        np.testing.assert_array_equal(reset.joint_q, model.initial_q)
        np.testing.assert_array_equal(reset.joint_qd, model.initial_qd)
        assert reset.stamps[0].generation == 1 and reset.stamps[0].tick == 0
        with pytest.raises(ValueError, match="current authorized"):
            solver.step(old, model.state(), control, dt=0.001)
        assert solver.step(reset, model.state(), control, dt=0.001).accepted == (True,)


@pytest.mark.parametrize("drives", [("slide",), ("slide", "yaw"), ()])
def test_drive_subset_reordering_and_zero_drives_are_mapped_to_physical_child_order(drives):
    model, handle = _model(drives=drives)
    control = model.control()
    targets = {"slide": 0.03, "yaw": 0.2}
    efforts = {"slide": 0.3, "yaw": -0.2}
    control.set_joint_targets(
        handle, q=[targets[name] for name in drives], feedforward=[efforts[name] for name in drives],
    )
    backend = FloatingHost(model)
    try:
        frame = backend.advance(control.freeze(), 0.001)
        raw = backend._scene.snapshot()[17].raw.robots[17, 1]
        requested = raw.requested_command.joints
        expected_q, expected_ff, expected_cap = [0.1, 0.02], [0.0, 0.0], [0.0, 0.0]
        for name in drives:
            index = {"yaw": 0, "slide": 1}[name]
            expected_q[index], expected_ff[index], expected_cap[index] = targets[name], efforts[name], 1
        np.testing.assert_array_equal(requested.target_q, expected_q)
        np.testing.assert_array_equal(requested.feedforward, expected_ff)
        np.testing.assert_array_equal(requested.effort_limit, expected_cap)
        for i, name in enumerate(("yaw", "slide")):
            if name not in drives:
                assert frame.drive_effort[6 + i] == 0
        assert frame.drive_effort.shape == frame.contact_effort.shape == (8,)
    finally:
        backend.close()


def test_root_only_public_host_uses_physical_gravity_and_no_motor_wrench(tmp_path):
    path = tmp_path / "free.urdf"
    path.write_text(
        '<robot name="free"><link name="base"><inertial><mass value="2"/>'
        '<inertia ixx="0.25" iyy="0.5" izz="0.75" ixy="0" ixz="0" iyz="0"/>'
        '</inertial></link></robot>', encoding="utf-8",
    )
    builder = sim.ModelBuilder(world_key=17, gravity=GRAVITY)
    builder.add_floating_urdf(path, name="free")
    model = builder.finalize()
    with sim.solvers.SolverArticulation(model, adapter="host_floating") as solver:
        a, out = model.state(), model.state()
        assert solver.step(a, out, model.control(), dt=0.001).accepted == (True,)
        np.testing.assert_allclose(out.joint_q, [0, 0, -9.81e-6, 0, 0, 0, 1], rtol=0, atol=1e-14)
        np.testing.assert_allclose(out.joint_qd, [0, 0, -9.81e-3, 0, 0, 0], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(out.drive_effort, np.zeros(6))
        np.testing.assert_array_equal(out.contact_effort, np.zeros(6))


def test_backend_calls_actual_step_once_and_returns_detached_arrays(monkeypatch):
    model, _ = _model()
    backend = FloatingHost(model)
    calls, original = [], backend._scene.step

    def counted(dt):
        calls.append(dt)
        return original(dt)

    monkeypatch.setattr(backend._scene, "step", counted)
    try:
        frame = backend.advance(model.control().freeze(), 0.001)
        expected = backend.read_frame()
        assert calls == [0.001] and frame.tick == 1
        for field in ("q", "qd", "drive_effort", "contact_effort"):
            getattr(frame, field)[:] = 999
        actual = backend.read_frame()
        assert FloatingHost._unchanged(expected, actual)
    finally:
        backend.close()
        backend.close()
    with pytest.raises(RuntimeError, match="closed"):
        backend.read_frame()


def test_real_floating_joint_limit_rejects_without_publication_and_allows_retry(tmp_path):
    path = tmp_path / "limited.urdf"
    inertia = (
        '<inertial><mass value="1"/><inertia ixx="0.25" iyy="0.25" izz="0.25" '
        'ixy="0" ixz="0" iyz="0"/></inertial>'
    )
    path.write_text(
        '<robot name="limited"><link name="base">' + inertia + '</link>'
        '<link name="tool">' + inertia + '</link>'
        '<joint name="slide" type="prismatic"><parent link="base"/><child link="tool"/>'
        '<axis xyz="1 0 0"/><limit lower="-0.1" upper="0.1" effort="1" velocity="2"/>'
        '</joint></robot>', encoding="utf-8",
    )
    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, 0))
    handle = builder.add_floating_urdf(
        path, initial_q=[0, 0, 0, 0, 0, 0, 1, 0.099], initial_qd=[0, 0, 0, 0, 0, 0, 1],
    )
    builder.set_drive(handle, kp=0, kd=0, effort_limit=0)
    model = builder.finalize()
    with sim.solvers.SolverArticulation(model, adapter="host_floating") as solver:
        a, out, control = model.state(), model.state(), model.control()
        receipt = solver.step(a, out, control, dt=0.1)
        assert receipt.status is sim.StepStatus.REJECTED and receipt.reset_required == (False,)
        np.testing.assert_array_equal(solver.observe().joint_q, model.initial_q)
        assert solver.observe().stamps[0].tick == 0
        assert solver.step(a, out, control, dt=0.0001).accepted == (True,)
        assert out.joint_q[-1] == pytest.approx(0.0991, abs=1e-13)


def test_dynamic_cap_change_is_a_known_pre_step_rejection_and_retry_is_valid(monkeypatch):
    model, handle = _model()
    control = model.control()
    control.set_joint_targets(handle, effort_limit=[0.5, 0.5])
    with sim.solvers.SolverArticulation(model, adapter="host_floating") as solver:
        before = solver.observe()
        original = solver._backend._scene.step

        def forbidden(*args, **kwargs):
            pytest.fail("a changed cap entered the physical step")

        monkeypatch.setattr(solver._backend._scene, "step", forbidden)
        a, out = model.state(), model.state()
        receipt = solver.step(a, out, control, dt=0.001)
        assert receipt.status is sim.StepStatus.REJECTED and receipt.reset_required == (False,)
        assert "E_EFFORT_CAP" in receipt.reason
        np.testing.assert_array_equal(solver.observe().joint_q, before.joint_q)
        control.set_joint_targets(handle, effort_limit=[1, 1])
        monkeypatch.setattr(solver._backend._scene, "step", original)
        assert solver.step(a, out, control, dt=0.001).accepted == (True,)


@pytest.mark.parametrize("kind", ["placement", "cross_map", "fixed"])
def test_unsupported_model_semantics_fail_before_backend_allocation(monkeypatch, kind):
    model, _ = _model()
    row = model.instances[0]
    if kind == "placement":
        row = replace(row, base_position=[1, 0, 0])
        model = sim.Model(model.builder_id, model.world_keys, (row,), gravity=GRAVITY)
    elif kind == "cross_map":
        record = replace(row.record, drive_v_indices=(7, 6))
        model = sim.Model(model.builder_id, model.world_keys, (replace(row, record=record),), gravity=GRAVITY)
    else:
        builder = sim.ModelBuilder(world_key=17, gravity=GRAVITY)
        builder.add_urdf(ARM)
        model = builder.finalize()

    def forbidden(*args, **kwargs):
        pytest.fail("unsupported model reached compile_scene")

    monkeypatch.setattr(_floating_host, "compile_scene", forbidden)
    with pytest.raises(ValueError, match="E_PLACEMENT|E_LAYOUT|E_ASSET"):
        FloatingHost(model)


@pytest.mark.parametrize("fault", ["known", "unknown", "advanced", "unreadable"])
def test_only_complete_unchanged_known_failure_is_reported_as_rejected(monkeypatch, fault):
    model, _ = _model()
    backend = FloatingHost(model)
    original = backend._scene.step
    original_snapshot = backend._scene.snapshot
    error = PhysicsStepFailure("injected failure", accepted_worlds={17: False}, acceptance_known=fault != "unknown")

    def fail(dt):
        if fault == "advanced":
            original(dt)
        if fault == "unreadable":
            def unreadable(*args, **kwargs):
                raise RuntimeError("lost readback")
            monkeypatch.setattr(backend._scene, "snapshot", unreadable)
        raise error

    monkeypatch.setattr(backend._scene, "step", fail)
    try:
        if fault == "known":
            with pytest.raises(KnownRejection) as caught:
                backend.advance(model.control().freeze(), 0.001)
            assert caught.value.__cause__ is error
        else:
            with pytest.raises(PhysicsStepFailure) as caught:
                backend.advance(model.control().freeze(), 0.001)
            assert caught.value is error
    finally:
        monkeypatch.setattr(backend._scene, "snapshot", original_snapshot)
        backend.close()
