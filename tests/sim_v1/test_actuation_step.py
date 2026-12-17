"""Public motor declaration, command coordinates and explicit step ownership."""

from pathlib import Path

import numpy as np
import pytest

from phymeo import actuation as ac
from phymeo import sim
from phymeo.sim._publication import KnownRejection

DT = 0.001


def arm():
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    robot = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    return b, b.lookup(robot, "joint", "yaw")


def servo():
    b, joint = arm()
    drive = b.add_actuator(joint=joint, controller=ac.PD(2, 1), transmission=ac.FixedGear(ratio=-3))
    return b.finalize(), drive


def test_independent_pid_retries_or_continues_only_from_supplied_history(monkeypatch):
    b, joint = arm()
    motor = b.add_actuator(
        ac.Actuator(controller=ac.PID(kp=0, ki=100), backend=ac.Host()), joint=joint
    )
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_position(motor, 0.5)
    start, mid, end = motor.state(a), motor.state(), motor.state()
    predicted = a.snapshot()
    predicted.joint_q[0] = 0.1
    motor.step(predicted, u, start, mid, dt=DT)
    assert mid.time == DT
    assert mid.effort == pytest.approx(0.04)
    first = mid.actuator(motor)
    assert a.joint_q[0] == out.joint_q[0] == 0
    assert a.actuator(motor).time == out.actuator(motor).time == start.time == 0

    # Retrying with the original input must not accumulate the integral twice.
    predicted.joint_q[0] = 0.2
    motor.step(predicted, u, start, mid, dt=DT)
    assert first.effort == pytest.approx(0.04)
    assert mid.effort == pytest.approx(0.03)
    assert u.joint_f[0] == pytest.approx(0.03)
    predicted.joint_q[0] = 0.3
    predicted.joint_qd[0] = 1.5
    motor.step(predicted, u, mid, end, dt=DT / 2)
    assert end.position == 0.3 and end.velocity == 1.5
    assert end.time == 1.5 * DT
    assert end.effort == pytest.approx(0.04)
    assert mid.time == DT
    assert u.joint_f[0] == end.effort
    predicted.joint_q[0] = 0.4

    def reject(*args):
        raise KnownRejection("retry this frame")

    with sim.solvers.SolverArticulation(m) as solver:
        with monkeypatch.context() as mock:
            mock.setattr(solver._backend, "advance", reject)
            assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.REJECTED
        assert a.actuator(motor).time == out.actuator(motor).time == 0
        assert end.time == 1.5 * DT
        assert start.controller_memory == (0.0,)
        # Start again from the retained input without replaying rejected history.
        predicted.joint_q[:] = a.joint_q
        predicted.joint_qd[:] = a.joint_qd
        motor.step(mechanical_state=predicted, control=u, state_in=start, state_out=mid, dt=DT)
        assert mid.effort == pytest.approx(0.05)
        u.joint_f[0] = 0.02
        assert solver.step(a, out, u, dt=2 * DT).status is sim.StepStatus.ACCEPTED
        assert out.drive_effort[0] == pytest.approx(0.02)
        assert out.actuator(motor) == mid.actuator(motor)
        assert out.time == (2 * DT,)
        # Mechanical state may advance while the independent buffer is retained.
        motor.step(out, u, mid, end, dt=DT)
        assert end.time == 2 * DT
        assert end.position == out.joint_q[0]
        assert solver.step(out, a, u, dt=DT).status is sim.StepStatus.ACCEPTED
        assert a.actuator(motor) == end.actuator(motor)


def test_independent_predictions_validation_and_mixed_loads():
    b, joint = arm()
    first = b.add_actuator(ac.IdealMotor(), joint=joint)
    second = b.add_actuator(ac.IdealMotor(), joint=joint)
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(first, effort=2)
    u.set_actuator(second, effort=3)
    initial, result = first.state(m), first.state()
    predicted = a.snapshot()
    first.step(predicted, u, initial, result, dt=DT)
    second.step(a, out, u, dt=DT)
    assert u.joint_f[0] == 5
    assert out.actuator(first) == result.actuator(first)
    u.joint_f[0] = 4.5
    with pytest.raises(ValueError, match="distinct"):
        first.step(a, u, initial, initial, dt=DT)
    with pytest.raises(ValueError, match="different actuator"):
        first.step(a, u, second.state(m), result, dt=DT)
    with pytest.raises(ValueError, match="same model"):
        first.step(servo()[0].state().snapshot(), u, initial, result, dt=DT)
    predicted.joint_q[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        first.step(predicted, u, result, initial, dt=DT)
    assert initial.time == 0 and result.time == DT
    assert u.joint_f[0] == 4.5
    with sim.solvers.SolverArticulation(m) as solver:
        assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        assert out.drive_effort[0] == 4.5
        old = a.snapshot()
        first.step(old, u, result, initial, dt=DT)
        with pytest.raises(ValueError, match="same input frame"):
            solver.step(out, a, u, dt=DT)
        u.clear_actuation()
        assert initial.time == 2 * DT
        assert out.actuator(first).time == DT
        with pytest.raises(RuntimeError, match="call actuator.step"):
            _ = u.joint_f


def test_independent_empty_buffers_and_legacy_keywords():
    m, motor = servo()
    a, out, u = m.state(), m.state(), m.control()
    u.set_position(motor, 0.1)
    x, y = motor.state(), motor.state()
    motor.step(a, u, x, state_out=y, dt=DT)
    assert x.time == 0 and y.time == DT
    sample = y.actuator(motor)
    u.clear_actuation()
    motor.step(state_in=a, state_out=out, control=u, dt=DT)
    assert out.actuator(motor) == sample
    u.clear_actuation()
    motor.step(a, out, control=u, dt=DT)
    assert out.actuator(motor) == sample
    u.clear_actuation()


def test_joint_commands_and_mechanical_hold_without_reevaluation(monkeypatch):
    m, motor = servo()
    a, out, u = m.state(), m.state(), m.control()
    u.set_position(motor, 0.1, velocity=0.2, feedforward=0.05)
    held = u.freeze()
    (command,) = held.actuator_commands
    assert (command.q, command.qd, command.feedforward) == pytest.approx((-0.3, -0.6, 0.05))
    dof = m.joint_dof(motor.transmission.joints[0])
    with sim.solvers.SolverArticulation(m) as solver:
        assert solver.step(a, out, u, dt=DT).accepted == (True,)
        assert out.actuator(motor).time == out.drive_effort[dof] == 0
        a, out = out, a
        motor.step(a, out, u, dt=DT / 2)
        motor.step(a, out, u, dt=DT / 2)
        sample = out.actuator(motor)
        assert sample.effort == pytest.approx(-1.15)
        assert a.actuator(motor).effort == 0
        assert out.snapshot().actuation == m.actuation.initial
        assert u.joint_f[dof] == pytest.approx(3.45)
        assert sample.time == DT
        loads = u.joint_f
        loads[dof] = 1.25
        with monkeypatch.context() as mock:

            def forbidden(*args):
                pytest.fail("explicit actuation was recomputed")

            mock.setattr(ac.PD, "compute", forbidden)
            result = solver.step(a, out, u, dt=DT)
        assert result.status is sim.StepStatus.ACCEPTED
        assert out.actuator(motor) == sample
        assert out.drive_effort[dof] == pytest.approx(1.25)
        assert u.freeze() is held
        with monkeypatch.context() as mock:
            mock.setattr(ac.PD, "compute", forbidden)
            assert solver.step(out, a, u, dt=DT).accepted == (True,)
        assert a.actuator(motor) == sample
        assert a.drive_effort[dof] == pytest.approx(3.45)
        a, out = out, a
        motor.step(out, a, u, dt=DT)
        loads[dof] = 123
        assert u.joint_f[dof] == pytest.approx(-3 * a.actuator(motor).effort)
        assert solver.step(out, a, u, dt=DT).accepted == (True,)


def test_ten_pid_substeps_keep_feedback_and_commit_once():
    b, joint = arm()
    motor = b.add_actuator(ac.Actuator(controller=ac.PID(0, 100), backend=ac.Host()), joint=joint)
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_position(motor, 0.5)
    with sim.solvers.SolverArticulation(m) as solver:
        for i in range(1, 11):
            motor.step(a, out, u, dt=DT / 10)
            trial = out.actuator(motor)
            assert trial.time == pytest.approx(i * DT / 10)
            assert trial.position == trial.velocity == 0
            assert trial.controller_memory == pytest.approx((0.5 * i * DT / 10,))
            assert u.joint_f[0] == pytest.approx(0.005 * i)
            assert a.actuator(motor).time == 0
        assert solver.step(a, out, u, dt=DT).accepted == (True,)
        assert out.time == pytest.approx((DT,))
        assert out.drive_effort[0] == pytest.approx(0.05)
        assert out.actuator(motor) == trial
        motor.step(out, a, u, dt=DT / 4)
        assert a.actuator(motor).position == out.joint_q[0]
        assert a.actuator(motor).time == pytest.approx(1.25 * DT)
        u.clear_actuation()
        assert solver.step(out, a, u, dt=DT).accepted == (True,)
        assert a.actuator(motor) == trial
        assert solver.reset().actuator(motor).time == 0


def test_invalid_substep_preserves_the_last_valid_trial_and_load_edits():
    m, motor = servo()
    a, out, u = m.state(), m.state(), m.control()
    motor.step(a, out, u, dt=DT)
    trial = out.actuator(motor)
    u.joint_f[0] = 0.4
    for dt in (0, -DT, np.nan, np.inf, 1e-30):
        with pytest.raises(ValueError):
            motor.step(a, out, u, dt=dt)
        assert out.actuator(motor) == trial
        assert u.joint_f[0] == 0.4
    u.clear_actuation()


def test_partial_preview_keeps_edits_and_adds_held_world_on_mechanical_step():
    b = sim.ModelBuilder(world_keys=(9, 2), gravity=(0, 0, 0))
    drives = []
    for key in (9, 2):
        robot = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"), world=key)
        drives.append(b.add_actuator(ac.IdealMotor(), joint=b.lookup(robot, "joint", "yaw")))
    first, second = drives
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(first, effort=1)
    u.set_actuator(second, effort=2)
    with sim.SolverHostWorlds(m) as solver:
        second.step(a, out, u, dt=2 * DT, worlds=(2,))
        solver.step_worlds(a, out, u, DT, worlds=(2,))
        first.step(out, a, u, dt=DT / 2, worlds=(9,))
        np.testing.assert_allclose(u.joint_f, [1, 0, 0, 0])
        u.joint_f[0] = 0.75
        assert solver.step(out, a, u, DT).accepted == (True, True)
        np.testing.assert_allclose(a.drive_effort, [0.75, 0, 2, 0])
        assert a.actuator(first).time == DT / 2
        assert a.actuator(second).time == 2 * DT


def test_prepared_packet_cannot_be_replayed_with_other_inputs():
    m, motor = servo()
    a, out, u = m.state(), m.state(), m.control()
    motor.step(a, out, u, dt=DT)
    with sim.solvers.SolverArticulation(m) as solver:
        with pytest.raises(ValueError, match="same input"):
            solver.step(m.state(), out, u, dt=DT)
        with pytest.raises(ValueError, match="same output"):
            solver.step(a, m.state(), u, dt=DT)
        with pytest.raises(ValueError, match="same control"):
            solver.step(a, out, m.control(), dt=DT)
        u.set_position(motor, 0.25)
        with pytest.raises(ValueError, match="control changed"):
            solver.step(a, out, u, dt=DT)
        u.clear_actuation()
        assert out.actuation == m.actuation.initial
        motor.step(a, out, u, dt=DT)
        assert solver.step(a, out, u, dt=2 * DT).accepted == (True,)
        assert out.actuator(motor).time == DT


def test_two_drives_sum_before_feedforward_and_joint_limit():
    b, joint = arm()
    first = b.add_actuator(ac.IdealMotor(), joint=joint)
    second = b.add_actuator(ac.IdealMotor(), joint=joint)
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(first, effort=2)
    u.set_actuator(second, effort=3)
    u.set_joint_targets(joint.asset, feedforward=[1, 0], effort_limit=[7, 8])
    with sim.solvers.SolverArticulation(m) as solver:
        first.step(a, out, u, dt=DT / 3)
        np.testing.assert_allclose(u.joint_f, [2, 0])
        second.step(a, out, u, dt=2 * DT)
        u.set_actuator(first, effort=1)
        first.step(a, out, u, dt=DT / 4)
        np.testing.assert_allclose(u.joint_f, [4, 0])
        u.set_actuator(first, effort=2)
        first.step(a, out, u, dt=DT / 4)
        assert out.actuator(first).time == pytest.approx(DT * 5 / 6)
        assert out.actuator(second).time == 2 * DT
        np.testing.assert_allclose(u.joint_f, [5, 0])
        u.joint_f[0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            solver.step(a, out, u, dt=DT)
        u.joint_f[0] = 5
        assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        np.testing.assert_allclose(out.drive_effort, [6, 0])
        u.set_actuator(first, effort=1)
        first.step(out, a, u, dt=DT)
        assert a.actuator(second) == out.actuator(second)
        np.testing.assert_allclose(u.joint_f, [4, 0])
        u.joint_f[0] = 20
        assert solver.step(out, a, u, dt=DT).status is sim.StepStatus.ACCEPTED
        np.testing.assert_allclose(a.drive_effort, [7, 0])


@pytest.mark.parametrize("failure", [KnownRejection, OSError])
def test_rejection_releases_explicit_step_without_commit(monkeypatch, failure):
    m, motor = servo()
    a, out, u = m.state(), m.state(), m.control()
    u.set_position(motor, 0.1)
    with sim.solvers.SolverArticulation(m) as solver:
        motor.step(a, out, u, dt=DT)

        def fail(*args):
            raise failure("synthetic failure")

        with monkeypatch.context() as mock:
            mock.setattr(solver._backend, "advance", fail)
            result = solver.step(a, out, u, dt=DT)
        assert result.accepted == (False,)
        assert out.actuation == m.actuation.initial
        if failure is OSError:
            assert result.status is sim.StepStatus.UNKNOWN
            a = solver.reset()
        else:
            assert result.status is sim.StepStatus.REJECTED
        motor.step(a, out, u, dt=DT)
        assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        assert out.drive_effort[0] == pytest.approx(1.8)


def test_invalid_or_ambiguous_command_is_rejected():
    b, joint = arm()
    with pytest.raises(ValueError, match="only once"):
        b.add_actuator(ac.PD(1), joint=joint, controller=ac.PD(2))
    with pytest.raises(ValueError, match="limits"):
        b.add_actuator(joint=joint, motor=ac.IdealMotor(), limits=ac.EffortLimit(1), effort_limit=2)
    direct = b.add_actuator(joint=joint, motor=ac.IdealMotor())
    u = b.finalize().control()
    with pytest.raises(ValueError, match="position controller"):
        u.set_position(direct, 0.1)
    b, joint = arm()
    b.add_actuator(
        joint=joint, controller=ac.PID(1, 1, output_space="effort"), motor=ac.DCMotor(0.2, 2, 24)
    )
    with pytest.raises(TypeError, match="controller output"):
        b.finalize()


@pytest.mark.tyx
def test_open_loop_dc_motor_accepts_duty_without_controller_or_backend():
    pytest.importorskip("tyx")
    b, joint = arm()
    drive = b.add_actuator(joint=joint, motor=ac.DCMotor(kt=0.2, resistance=2, supply_voltage=24))
    m = b.finalize()
    u = m.control()
    with pytest.raises(ValueError, match="position controller"):
        u.set_position(drive, 0.2)
    u.set_actuator(drive, duty=0.4)
    out = m.state()
    drive.step(m.state(), out, u, dt=DT)
    sample = out.actuator(drive)
    assert sample.electrical.motor_current == pytest.approx(4.8)
    assert sample.effort == pytest.approx(0.96)
    u.clear_actuation()


@pytest.mark.tyx
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_phycore_dc_motor_explicit_rejection_and_load_override(device):
    tx = pytest.importorskip("tyx")
    if device == "cuda:0" and not tx.cuda.is_available():
        pytest.skip("CUDA hardware required")
    b, j = arm()
    drive = b.add_actuator(
        joint=j,
        motor=ac.DCMotor(kt=0.2, resistance=2, supply_voltage=24),
        controller=ac.PID(kp=1, ki=0.4, kd=0.08, integral_max=0.035),
        transmission=ac.FixedGear(ratio=8),
        limits=ac.CurrentDutyLimit(4, 0.85),
    )
    m = b.finalize(device=device)
    assert drive.controller.output_type is ac.DutyCommand
    assert drive.execution_backend(device) == ac.NativeTYX(device)
    u = m.control()
    u.set_position(drive, 0.08)
    assert u.freeze().actuator_commands[0].q == pytest.approx(0.64)
    a, out = m.state(), m.state()
    with sim.solvers.SolverPhyCore(m, timestep=DT, use_mujoco_tyx=True) as solver:
        drive.step(a, out, u, dt=DT / 2)
        drive.step(a, out, u, dt=DT / 2)
        assert solver.step(a, out, u, dt=2 * DT).status is sim.StepStatus.REJECTED
        assert a.actuator(drive).time == out.actuator(drive).time == 0
        for _ in range(2):
            drive.step(a, out, u, dt=DT / 2)
        assert out.actuator(drive).time == DT
        assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        sample = out.actuator(drive)
        assert sample.controller_memory == pytest.approx((0.64 * DT,))
        assert sample.electrical.motor_current == pytest.approx(4.0)
        assert out.drive_effort[0] == pytest.approx(6.4)
        assert solver.observe_joint_effort(out, j).drive == pytest.approx(6.4)
        fresh = solver.reset()
        other = m.state()
        drive.step(fresh, other, u, dt=DT)
        assert u.joint_f[m.joint_dof(j)] == pytest.approx(6.4)
        u.joint_f[m.joint_dof(j)] = 2.0
        assert solver.step(fresh, other, u, dt=DT).status is sim.StepStatus.ACCEPTED
        assert other.actuation == out.actuation
        assert solver.observe_joint_effort(other, j).drive == pytest.approx(2.0)
        assert other.joint_qd[0] < out.joint_qd[0]
