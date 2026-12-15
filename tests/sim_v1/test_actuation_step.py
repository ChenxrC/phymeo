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


def test_joint_commands_and_single_evaluation(monkeypatch):
    m, motor = servo()
    a, out, u = m.state(), m.state(), m.control()
    system = ac.ActuationSystem(m)
    u.set_position(motor, 0.1, velocity=0.2, feedforward=0.05)
    held = u.freeze()
    (command,) = held.actuator_commands
    assert (command.q, command.qd, command.feedforward) == pytest.approx((-0.3, -0.6, 0.05))
    samples = system.step(a, u, dt=DT)
    assert samples[0].effort == pytest.approx(-1.15)
    with pytest.raises(RuntimeError):
        system.commit()
    with pytest.raises(RuntimeError):
        system.step(a, u, dt=DT)
    with sim.solvers.SolverArticulation(m) as solver:
        with monkeypatch.context() as mock:

            def forbidden(*args):
                pytest.fail("explicit actuation was recomputed")

            mock.setattr(ac.PD, "compute", forbidden)
            result = solver.step(a, out, u, dt=DT)
        assert result.status is sim.StepStatus.ACCEPTED
        assert out.actuation == samples
        assert out.drive_effort[0] == pytest.approx(3.45)
        assert u.freeze() is held
        with pytest.raises(RuntimeError, match="commit"):
            solver.step(out, a, m.control(), dt=DT)
        with pytest.raises(RuntimeError):
            system.discard()
        system.commit()
        with pytest.raises(RuntimeError):
            system.commit()
        # Automatic operation still works on the following frame.
        assert solver.step(out, a, u, dt=DT).accepted == (True,)


def test_prepared_packet_cannot_be_replayed_with_other_inputs():
    m, motor = servo()
    a, out, u = m.state(), m.state(), m.control()
    system = ac.ActuationSystem(m)
    system.step(a, u, dt=DT)
    with sim.solvers.SolverArticulation(m) as solver:
        with pytest.raises(ValueError, match="same input"):
            solver.step(m.state(), out, u, dt=DT)
        with pytest.raises(ValueError, match="same input"):
            solver.step(a, out, u, dt=2 * DT)
        u.set_position(motor, 0.25)
        with pytest.raises(ValueError, match="control changed"):
            solver.step(a, out, u, dt=DT)
        system.discard()
        system.step(a, u, dt=DT)
        assert solver.step(a, out, u, dt=DT).accepted == (True,)
        system.commit()


@pytest.mark.parametrize("failure", [KnownRejection, OSError])
def test_rejection_releases_explicit_step_without_commit(monkeypatch, failure):
    m, motor = servo()
    a, out, u = m.state(), m.state(), m.control()
    system = ac.ActuationSystem(m)
    u.set_position(motor, 0.1)
    with sim.solvers.SolverArticulation(m) as solver:
        system.step(a, u, dt=DT)

        def fail(*args):
            raise failure("synthetic failure")

        with monkeypatch.context() as mock:
            mock.setattr(solver._backend, "advance", fail)
            result = solver.step(a, out, u, dt=DT)
        assert result.accepted == (False,)
        assert out.actuation == m.actuation.initial
        with pytest.raises(RuntimeError):
            system.commit()
        if failure is OSError:
            assert result.status is sim.StepStatus.UNKNOWN
            a = solver.reset()
        else:
            assert result.status is sim.StepStatus.REJECTED
        system.step(a, u, dt=DT)
        assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        system.commit()
        assert out.drive_effort[0] == pytest.approx(1.8)


def test_invalid_or_ambiguous_command_is_rejected():
    b, joint = arm()
    with pytest.raises(ValueError, match="only once"):
        b.add_actuator(ac.PD(1), joint=joint, controller=ac.PD(2))
    with pytest.raises(ValueError, match="limits"):
        b.add_actuator(
            joint=joint, motor=ac.IdealMotor(), limits=ac.EffortLimit(1), effort_limit=2
        )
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
    system = ac.ActuationSystem(m)
    (sample,) = system.step(m.state(), u, dt=DT)
    assert sample.electrical.motor_current == pytest.approx(4.8)
    assert sample.effort == pytest.approx(0.96)
    system.discard()


@pytest.mark.tyx
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_phycore_dc_motor_explicit_and_automatic_are_equivalent(device):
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
    assert drive.definition.controller.output_type is ac.DutyCommand
    assert drive.definition.execution_backend(device) == ac.NativeTYX(device)
    u = m.control()
    u.set_position(drive, 0.08)
    assert u.freeze().actuator_commands[0].q == pytest.approx(0.64)
    system = ac.ActuationSystem(m)
    a, out = m.state(), m.state()
    with sim.solvers.SolverPhyCore(m, timestep=DT, use_mujoco_tyx=True) as solver:
        system.step(a, u, dt=2 * DT)
        assert solver.step(a, out, u, dt=2 * DT).status is sim.StepStatus.REJECTED
        with pytest.raises(RuntimeError):
            system.commit()
        system.step(a, u, dt=DT)
        assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        system.commit()
        sample = out.actuator(drive)
        assert sample.controller_memory == pytest.approx((0.64 * DT,))
        assert sample.electrical.motor_current == pytest.approx(4.0)
        assert out.drive_effort[0] == pytest.approx(6.4)
        assert solver.observe_joint_effort(out, j).drive == pytest.approx(6.4)
        fresh = solver.reset()
        auto = m.state()
        assert solver.step(fresh, auto, u, dt=DT).status is sim.StepStatus.ACCEPTED
        assert auto.actuation == out.actuation
        np.testing.assert_allclose(auto.joint_q, out.joint_q, atol=1e-10)
