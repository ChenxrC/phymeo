"""Actuator-to-mechanics communication, prediction and trial ownership."""

from pathlib import Path

import numpy as np
import pytest

from phymeo import actuation as ac
from phymeo import coupling as cp
from phymeo import sim
from phymeo.sim._publication import KnownRejection
from phymeo.sim.solvers import SolverArticulation, SolverCoupled
from phymeo.solvers import SolverCoupled as PublicSolverCoupled

DT = 0.001


def build(*, speed=0, second=False):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    robot = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    b.set_initial_state(robot, q=(0, 0), qd=(speed, 0))
    yaw = b.lookup(robot, "joint", "yaw")
    motor = b.add_actuator(
        ac.Actuator(controller=ac.PID(kp=100, ki=2, kd=2), backend=ac.Host()), joint=yaw
    )
    other = b.add_actuator(ac.IdealMotor(), joint=yaw) if second else None
    model = b.finalize()
    control = model.control()
    control.set_position(motor, 0.1)
    if other is not None:
        control.set_actuator(other, effort=1)
    return model, motor, other, model.state(), model.state(), control


def test_explicit_matches_manual_and_does_not_double_step():
    m, motor, _, a, out, u = build()
    assert PublicSolverCoupled is SolverCoupled
    x, y, v = m.state(), m.state(), m.control()
    v.set_position(motor, 0.1)
    with SolverArticulation(m) as mechanics, SolverArticulation(m) as manual:
        coupled = SolverCoupled(mechanics, actuator_dt={motor: DT / 10})
        for _ in range(50):
            result = coupled.step(a, out, u, dt=DT)
            assert result.status is sim.StepStatus.ACCEPTED
            assert result.diagnostics["coupling"]["substeps"] == (10,)
            for _ in range(10):
                motor.step(x, y, v, dt=DT / 10)
            assert manual.step(x, y, v, dt=DT).status is sim.StepStatus.ACCEPTED
            np.testing.assert_array_equal(out.joint_q, y.joint_q)
            assert out.actuator(motor) == y.actuator(motor)
            a, out, x, y = out, a, y, x
        assert a.actuator(motor).time == pytest.approx(50 * DT)
        motor.step(a, out, u, dt=DT)
        with pytest.raises(ValueError, match="pending"):
            coupled.step(a, out, u, dt=DT)
        assert u.joint_f[0] == out.actuator(motor).effort
        u.clear_actuation()


def test_noninteger_periods_and_slow_drive_hold():
    m, motor, other, a, out, u = build(second=True)
    with SolverArticulation(m) as mechanics:
        coupled = SolverCoupled(mechanics, actuator_dt={motor: 0.0004, other: 0.0025})
        counts = []
        for _ in range(5):
            result = coupled.step(a, out, u, dt=DT)
            counts.append(result.diagnostics["coupling"]["substeps"])
            assert out.drive_effort[0] == pytest.approx(
                out.actuator(motor).effort + out.actuator(other).effort
            )
            a, out = out, a
        assert counts == [(2, 0), (3, 0), (2, 1), (3, 0), (2, 1)]
        assert a.actuator(motor).time == pytest.approx(0.0048)
        assert a.actuator(other).time == pytest.approx(0.005)


def test_predicted_substeps_and_user_exchange():
    m, motor, _, a, out, u = build(speed=1)
    seen = []

    def exchange(samples, control):
        seen.append(samples[motor])
        assert samples[motor].effort == control.joint_f[0]
        control.joint_f[0] = 0.25

    method = cp.Explicit(predictor=cp.Linear(), interpolation=cp.Hermite(), exchange=exchange)
    with SolverArticulation(m) as mechanics:
        coupled = SolverCoupled(mechanics, actuator_dt={motor: DT / 2}, method=method)
        assert coupled.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        assert a.joint_q[0] == a.actuator(motor).time == 0.0
        assert seen == [out.actuator(motor)]
        assert seen[0].position == pytest.approx(DT)
        assert seen[0].velocity == pytest.approx(1)
        assert seen[0].controller_memory == pytest.approx(((0.2 - 1.5 * DT) * DT / 2,))
        assert out.drive_effort[0] == 0.25


def test_predictor_learns_only_accepted_transitions_and_clears_on_reset(monkeypatch):
    m, motor, _, a, out, u = build()
    predictor = cp.DMDc(window=5, min_samples=3)
    method = cp.Explicit(predictor=predictor)
    with SolverArticulation(m) as mechanics:
        coupled = SolverCoupled(mechanics, [motor], method=method)
        for _ in range(7):
            assert coupled.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
            a, out = out, a
        assert predictor.sample_count == 5
        prediction = predictor.predict(a, dt=DT)
        assert np.all(np.isfinite(prediction.joint_q))
        assert not np.array_equal(prediction.joint_qd, a.joint_qd)

        def fail(*args):
            raise KnownRejection("retry")

        with monkeypatch.context() as mock:
            mock.setattr(mechanics._backend, "advance", fail)
            assert coupled.step(a, out, u, dt=DT).status is sim.StepStatus.REJECTED
        np.testing.assert_array_equal(predictor.predict(a, dt=DT).joint_qd, prediction.joint_qd)
        assert coupled.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        assert out.actuator(motor).time == pytest.approx(8 * DT)
        assert coupled.reset().time == (0.0,)
        assert predictor.sample_count == 0


def test_read_only_trial_preserves_staged_loads_and_both_frames():
    m, motor, _, a, out, u = build()
    with SolverArticulation(m) as mechanics:
        motor.step(a, out, u, dt=DT)
        u.joint_f[0] = 1.25
        assert mechanics.capabilities.trial_step
        first = mechanics.trial_step(a, out, u, dt=DT)
        second = mechanics.trial_step(a, out, u, dt=DT)
        np.testing.assert_array_equal(first.joint_q, second.joint_q)
        assert first.drive_effort[0] == u.joint_f[0] == 1.25
        assert a.time == out.time == mechanics.observe().time == (0.0,)
        assert mechanics.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        np.testing.assert_array_equal(out.joint_q, first.joint_q)
        assert out.stamps[0].tick == 1


def test_nonconvergence_is_retryable_and_iterations_never_advance_clocks_twice():
    m, motor, _, a, out, u = build()
    with SolverArticulation(m) as mechanics:
        fail = SolverCoupled(mechanics, [motor], method=cp.FixedPoint(max_iterations=1))
        result = fail.step(a, out, u, dt=DT)
        assert result.status is sim.StepStatus.REJECTED
        assert result.advanced_dt == (0.0,)
        assert not result.diagnostics["coupling"]["converged"]
        assert mechanics.observe().time == a.time == out.time == (0.0,)
        assert a.actuator(motor).time == out.actuator(motor).time == 0
        attempts = []
        method = cp.FixedPoint(
            relaxation=cp.Aitken(),
            predictor=cp.Linear(),
            tolerance=1e-9,
            exchange=lambda samples, _: attempts.append(samples[motor].time),
        )
        coupled = SolverCoupled(mechanics, actuator_dt={motor: DT / 4}, method=method)
        for tick in range(1, 4):
            attempts.clear()
            result = coupled.step(a, out, u, dt=DT)
            assert result.status is sim.StepStatus.ACCEPTED
            stats = result.diagnostics["coupling"]
            assert len(attempts) == stats["iterations"] > 1
            assert stats["converged"] and stats["residual"] <= 1
            assert attempts == pytest.approx([tick * DT] * len(attempts))
            assert out.stamps[0].tick == tick
            assert out.time[0] == pytest.approx(tick * DT)
            a, out = out, a


def test_unsupported_iteration_and_invalid_configuration_fail_before_advancing():
    m, motor, _, a, out, u = build()
    with sim.SolverHostWorlds(m) as mechanics:
        with pytest.raises(ValueError, match="trial_step"):
            SolverCoupled(mechanics, [motor], method=cp.FixedPoint())
        with pytest.raises(ValueError, match="only be scheduled once"):
            SolverCoupled(mechanics, [motor, motor])
        with pytest.raises(ValueError, match="positive"):
            SolverCoupled(mechanics, actuator_dt={motor: 0})
        with pytest.raises(ValueError, match="belong"):
            SolverCoupled(mechanics, [build()[1]])
        assert a.actuator(motor).time == 0
        assert SolverCoupled(mechanics, [motor]).step(a, out, u, dt=DT).accepted == (True,)


def test_slow_drive_has_no_feedback_equation_until_its_next_tick():
    m, motor, _, a, out, u = build(speed=1.0)
    with SolverArticulation(m) as mechanics:
        coupled = SolverCoupled(
            mechanics, actuator_dt={motor: 2 * DT}, method=cp.FixedPoint(max_iterations=1)
        )
        result = coupled.step(a, out, u, dt=DT)
        assert result.status is sim.StepStatus.ACCEPTED
        assert result.diagnostics["coupling"]["iterations"] == 0
        assert out.actuator(motor).time == 0 and out.time == (DT,)


def test_failed_exchange_leaves_no_pending_loads_and_user_method_can_take_over():
    m, motor, _, a, out, u = build()

    def fail(samples, control):
        raise ValueError("user exchange failed")

    class Manual(cp.CouplingAlgorithm):
        def step(self, solver, actuators, state_in, state_out, control, *, dt, contacts=None):
            for drive in actuators:
                drive.step(state_in, state_out, control, dt=dt / 3)
            return solver.step(state_in, state_out, control, dt=dt)

    with SolverArticulation(m) as mechanics:
        coupled = SolverCoupled(mechanics, [motor], method=cp.Explicit(exchange=fail))
        with pytest.raises(ValueError, match="exchange failed"):
            coupled.step(a, out, u, dt=DT)
        with pytest.raises(RuntimeError, match="call actuator.step"):
            _ = u.joint_f
        assert mechanics.observe().time == (0.0,)
        coupled = SolverCoupled(mechanics, [motor], method=Manual())
        assert coupled.step(a, out, u, dt=DT).accepted == (True,)
        assert out.actuator(motor).time == DT / 3


def test_pending_trial_adapter_commits_once_and_rolls_back_failed_iterations():
    m, motor, _, a, out, u = build()

    class Pending:
        capabilities = ac.Capabilities(trial_step=True, rollback=True)

        def __init__(self, mechanics):
            self.mechanics = mechanics
            self.pending = None
            self.events = []

        def trial_step(self, x, y, control, *, dt):
            assert self.pending is None
            self.events.append("trial")
            self.pending = (x, y, control, dt)
            return self.mechanics.trial_step(x, y, control, dt=dt)

        def commit(self):
            self.events.append("commit")
            x, y, control, dt = self.pending
            self.pending = None
            return self.mechanics.step(x, y, control, dt=dt)

        def rollback(self):
            assert self.pending is not None
            self.events.append("rollback")
            self.pending = None

        def step(self, *args, **kwargs):
            pytest.fail("a pending adapter should commit the selected trial")

    with SolverArticulation(m) as mechanics:
        engine = Pending(mechanics)
        coupled = SolverCoupled(engine, [motor], method=cp.FixedPoint())
        receipt = coupled.step(a, out, u, dt=DT)
        count = receipt.diagnostics["coupling"]["iterations"]
        assert count > 1 and receipt.status is sim.StepStatus.ACCEPTED
        assert engine.events == ["trial", "rollback"] * (count - 1) + ["trial", "commit"]
        assert out.time == (DT,)


def test_recovery_and_predictor_failure_preserve_actual_mechanical_progress(monkeypatch):
    m, motor, _, a, out, u = build()

    class Fault(cp.Constant):
        def update(self, state_in, state_out, *, dt):
            raise ValueError("prediction history failed")

    with SolverArticulation(m) as mechanics:
        coupled = SolverCoupled(mechanics, [motor], method=cp.Explicit(predictor=Fault()))
        result = coupled.step(a, out, u, dt=DT)
        assert result.status is sim.StepStatus.ACCEPTED
        assert "history failed" in result.diagnostics["coupling_history_error"]
        assert out.time == (DT,)
        with pytest.raises(RuntimeError, match="reset"):
            coupled.step(out, a, u, dt=DT)
        a = coupled.reset()
        out = m.state()

        def fail(*args):
            raise OSError("uncertain progress")

        monkeypatch.setattr(mechanics._backend, "advance", fail)
        assert coupled.step(a, out, u, dt=DT).status is sim.StepStatus.UNKNOWN
        with pytest.raises(RuntimeError, match="reset"):
            coupled.step(a, out, u, dt=DT)


@pytest.mark.tyx
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_dc_motor_phycore_and_predictor(device):
    tx = pytest.importorskip("tyx")
    if device == "cuda:0" and not tx.cuda.is_available():
        pytest.skip("CUDA hardware required")
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    robot = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    motor = b.add_actuator(
        model=ac.DCMotor(kt=0.2, resistance=2.0, supply_voltage=24.0),
        joint=b.lookup(robot, "joint", "yaw"),
        transmission=ac.FixedGear(ratio=8),
        timestep=DT / 5,
    )
    m = b.finalize(device=device)
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(motor, duty=0.4)
    with sim.solvers.SolverPhyCore(m, timestep=DT, use_mujoco_tyx=True) as mechanics:
        implicit = SolverCoupled(mechanics, [motor], method=cp.FixedPoint())
        coupled = SolverCoupled(
            mechanics, [motor], method=cp.GaussSeidel(motion_predictor=cp.Linear())
        )
        first = coupled.step(a, out, u)
        assert first.status is sim.StepStatus.ACCEPTED
        assert first.diagnostics["coupling"]["substeps"] == (5,)
        assert out.actuator(motor).time == pytest.approx(DT)
        assert out.actuator(motor).effort == pytest.approx(0.96)
        assert out.drive_effort[0] == pytest.approx(7.68)
        assert coupled.step(out, a, u, dt=DT).status is sim.StepStatus.ACCEPTED
        assert a.actuator(motor).position == pytest.approx(
            8 * (out.joint_q[0] + DT * out.joint_qd[0])
        )
        coupled = SolverCoupled(mechanics, [motor], method=cp.Jacobi())
        u.set_actuator(motor, duty=-0.1)
        with pytest.raises(ValueError, match="multiple"):
            coupled.step(a, out, u, dt=1.5 * DT)
        result = coupled.step(a, out, u, dt=2 * DT)
        assert result.status is sim.StepStatus.ACCEPTED
        assert result.progress[0].completed_substeps == 2
        assert result.diagnostics["coupling"]["substeps"] == (10,)
        assert out.stamps[0].tick == 3
        assert out.time == (4 * DT,)
        assert out.actuator(motor).effort < 0
        assert out.drive_effort[0] == pytest.approx(8 * a.actuator(motor).effort)
        # Start iteration at the common boundary. The final manual call below
        # intentionally advances the motor by only one of its five substeps.
        result = implicit.step(out, a, u)
        assert result.status is sim.StepStatus.ACCEPTED
        assert result.diagnostics["coupling"]["iterations"] > 1
        assert a.stamps[0].tick == 4
        assert a.actuator(motor).time == pytest.approx(a.time[0])
        motor.step(a, out, u)
        assert mechanics.step(a, out, u).status is sim.StepStatus.ACCEPTED
        assert out.stamps[0].tick == 5
        assert out.actuator(motor).time == pytest.approx(a.actuator(motor).time + DT / 5)
        with pytest.raises(ValueError, match="precedes"):
            implicit.step(out, a, u)
