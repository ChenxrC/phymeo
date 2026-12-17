"""Participant clocks, exchange order and one publication per interval."""

from pathlib import Path

import numpy as np
import pytest

from phymeo import actuation as ac
from phymeo import coupling as cp
from phymeo import sim
from phymeo.sim._publication import KnownRejection, advance_fixed
from phymeo.sim.solvers import SolverArticulation, SolverCoupled


class Ramp(ac.ExternalBackend):
    capabilities = ac.Capabilities(
        variable_dt=True, substepping=True, trial_step=True, rollback=True
    )

    def initial_memory(self):
        return (0.0,)

    def evaluate(self, inputs, memory, dt):
        value = memory[0] + 1
        return ac.ExternalResult({"T": value / 10}, (value,))


def arm():
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    robot = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    return b, b.lookup(robot, "joint", "yaw")


def ramp(period):
    return ac.ExternalModel(
        type_id="test.ramp",
        mechanical_port=ac.RotationalPort(),
        backend=Ramp(),
        fixed_dt=period,
        inputs={"velocity": ac.InputPort("V")},
        outputs={"effort": ac.OutputPort("T")},
    )


def test_direct_and_coupled_calls_use_configured_periods():
    b, yaw = arm()
    config = ac.Actuator(controller=ac.PID(kp=10, ki=1, kd=1), backend=ac.Host())
    motor = b.add_actuator(config, joint=yaw, timestep=0.0002)
    m = b.finalize()
    assert config.timestep is None
    x, y, a, out = (m.state() for _ in range(4))
    v, u = m.control(), m.control()
    for control in (u, v):
        control.set_position(motor, 0.1)
    with (
        SolverArticulation(m, timestep=0.001) as host,
        SolverArticulation(m, timestep=0.001) as manual,
    ):
        coupled = SolverCoupled(host, [motor])
        assert coupled.timestep == host.timestep == 0.001
        for _ in range(3):
            result = coupled.step(a, out, u)
            assert result.diagnostics["coupling"]["substeps"] == (5,)
            for _ in range(5):
                motor.step(x, y, v)
            assert manual.step(x, y, v).status is sim.StepStatus.ACCEPTED
            np.testing.assert_array_equal(out.joint_q, y.joint_q)
            assert out.actuator(motor) == y.actuator(motor)
            a, out, x, y = out, a, y, x
        before, after = motor.state(a), motor.state()
        motor.step(a, u, before, after)
        assert after.time == pytest.approx(before.time + motor.timestep)
        u.clear_actuation()
        motor.step(a, u, before, after, dt=0.0001)
        assert after.time == pytest.approx(before.time + 0.0001)
        assert motor.timestep == 0.0002


@pytest.mark.parametrize("invalid", [0, -1, float("nan"), float("inf"), True])
def test_invalid_timestep(invalid):
    with pytest.raises(ValueError):
        ac.Actuator(timestep=invalid)
    b, _ = arm()
    with pytest.raises(ValueError):
        SolverArticulation(b.finalize(), timestep=invalid)


def test_fixed_dt_and_unconfigured_clocks():
    b, yaw = arm()
    with pytest.raises(ValueError, match="fixed_dt"):
        b.add_actuator(ramp(0.0004), joint=yaw, timestep=0.001)
    with pytest.raises(ValueError, match="conflicting"):
        b.add_actuator(ac.Actuator(timestep=0.001), joint=yaw, timestep=0.0005)
    h = b.add_actuator(ramp(0.0004), joint=yaw)
    other = b.add_actuator(ac.IdealMotor(), joint=yaw)
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    assert h.timestep == 0.0004
    with SolverArticulation(m) as host:
        with pytest.raises(ValueError, match="conflicts"):
            SolverCoupled(host, actuator_dt={h: 0.001})
        with pytest.raises(ValueError, match="timestep"):
            other.step(a, out, u)
        with pytest.raises(ValueError, match="timestep"):
            SolverCoupled(host, [h]).step(a, out, u)
        assert a.time == out.time == (0.0,)
        h.step(a, out, u)
        assert out.actuator(h).time == h.timestep


@pytest.mark.tyx
def test_native_groups_split_by_registered_period():
    pytest.importorskip("tyx")
    b, yaw = arm()
    motors = [
        b.add_actuator(ac.DCMotor(0.2, 2, 24), joint=yaw, timestep=dt)
        for dt in (0.0002, 0.0005, 0.0002)
    ]
    m = b.finalize()
    fast, slow = m.actuators
    assert fast.members == (motors[0], motors[2])
    assert fast.timestep == 0.0002 and slow is motors[1]
    a, out, u = m.state(), m.state(), m.control()
    for motor in motors:
        u.set_actuator(motor, duty=0.1)
    with SolverArticulation(m, timestep=0.001) as host:
        result = SolverCoupled(host, m.actuators).step(a, out, u)
        assert result.status is sim.StepStatus.ACCEPTED
        assert result.diagnostics["coupling"]["substeps"] == (5, 2)
        assert [out.actuator(d).time for d in motors] == pytest.approx([0.001] * 3)


def test_endpoint_only_skips_interpolation_and_host_accepts_last_short_step():
    def unexpected(*args, **kwargs):
        pytest.fail("no interior drive sample")

    b, yaw = arm()
    h = b.add_actuator(ac.IdealMotor(), joint=yaw)
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(h, effort=0.25)
    with SolverArticulation(m, timestep=0.001) as host:
        method = cp.GaussSeidel(motion_predictor=cp.Linear(), interpolation=unexpected)
        solver = SolverCoupled(host, [h], method=method)
        result = solver.step(a, out, u, dt=0.0025)
        assert result.diagnostics["coupling"]["mechanical_substeps"] == (3,)
        assert out.time == (0.0025,) and out.actuator(h).time == 0.0025
        assert host.timestep == 0.001


@pytest.mark.parametrize(
    "method,expected",
    [
        (cp.GaussSeidel(), [0.2, 0.5, 0.7]),
        (cp.GaussSeidel(average_effort=True), [0.16, 0.42, 0.66]),
        (cp.FixedPoint(average_effort=True), [0.16, 0.42, 0.66]),
        (cp.Jacobi(), [0.0, 0.2, 0.5]),
        (cp.Jacobi(effort_predictor=cp.Linear()), [0.0, 0.2, 0.68]),
    ],
)
def test_noninteger_periods_and_shared_joint(method, expected):
    b, yaw = arm()
    h = b.add_actuator(ramp(0.0004), joint=yaw, transmission=ac.FixedGear(ratio=-2))
    extra = b.add_actuator(ac.IdealMotor(), joint=yaw, timestep=0.001)
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(extra, effort=0.1)
    with SolverArticulation(m, timestep=0.001) as host:
        coupled = SolverCoupled(host, [h, extra], method=method)
        for k, load in enumerate(expected):
            result = coupled.step(a, out, u)
            assert result.status is sim.StepStatus.ACCEPTED
            assert result.diagnostics["coupling"]["substeps"] == ((2, 3, 2)[k], 1)
            other = 0.0 if k == 0 and isinstance(method, cp.Jacobi) else 0.1
            assert out.drive_effort[0] == pytest.approx(-2 * load + other)
            assert out.actuator(h).effort == pytest.approx([0.2, 0.5, 0.7][k])
            a, out = out, a


def test_jacobi_freezes_before_drive_and_learns_only_after_acceptance(monkeypatch):
    b, yaw = arm()
    h = b.add_actuator(ramp(0.0005), joint=yaw)
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    events, views = [], []
    evaluate = Ramp.evaluate

    def drive(self, inputs, memory, dt):
        events.append("drive")
        views[-1][0] = 99
        return evaluate(self, inputs, memory, dt)

    def exchange(samples, control):
        events.append("exchange")
        assert samples[h].time == 0
        assert control.joint_f[0] == 0
        control.joint_f[0] = 0.125
        views.append(control.joint_f)

    monkeypatch.setattr(Ramp, "evaluate", drive)
    motion, effort = cp.DMDc(), cp.DMDc()
    method = cp.Jacobi(motion_predictor=motion, effort_predictor=effort, exchange=exchange)
    with SolverArticulation(m, timestep=0.001) as host:
        coupled = SolverCoupled(host, [h], method=method)

        def reject(*args):
            raise KnownRejection("retry")

        with monkeypatch.context() as patch:
            patch.setattr(host._backend, "advance", reject)
            assert coupled.step(a, out, u).status is sim.StepStatus.REJECTED
        assert motion.sample_count == effort.sample_count == 0
        assert a.time == out.time == (0.0,)
        result = coupled.step(a, out, u)
        assert result.status is sim.StepStatus.ACCEPTED
        assert events == ["exchange", "drive", "drive"] * 2
        assert out.drive_effort[0] == 0.125
        assert out.actuator(h).effort == 0.2
        assert result.diagnostics["coupling"]["mean_effort"] == pytest.approx((0.15,))
        assert motion.sample_count == 1
        assert effort._mean == pytest.approx((0.15,))
        coupled.reset()
        assert motion.sample_count == effort.sample_count == 0


@pytest.mark.parametrize("method", [cp.GaussSeidel, cp.FixedPoint])
def test_multiple_mechanical_steps_under_one_exchange(method):
    b, yaw = arm()
    h = b.add_actuator(ramp(0.0002), joint=yaw)
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    x, y, v = m.state(), m.state(), m.control()
    calls = []
    with (
        SolverArticulation(m, timestep=0.001) as host,
        SolverArticulation(m, timestep=0.001) as manual,
    ):
        algorithm = method(exchange=lambda samples, control: calls.append(samples[h].time))
        solver = SolverCoupled(host, [h], method=algorithm)
        result = solver.step(a, out, u, dt=0.002)
        assert result.status is sim.StepStatus.ACCEPTED
        stats = result.diagnostics["coupling"]
        assert calls == pytest.approx([0.002] * stats.get("iterations", 1))
        assert stats["substeps"] == (10,) and stats["mechanical_substeps"] == (2,)
        assert out.stamps[0].tick == 1 and out.time == (0.002,)
        assert out.actuator(h).memory == (10.0,)
        v.set_joint_targets(yaw.asset, feedforward=[1.0, 0.0])
        for _ in range(2):
            assert manual.step(x, y, v).status is sim.StepStatus.ACCEPTED
            x, y = y, x
        np.testing.assert_array_equal(x.joint_qd, out.joint_qd)
        assert solver.step(out, a, u).status is sim.StepStatus.ACCEPTED
        assert a.time == (0.003,) and a.stamps[0].tick == 2


def test_partial_native_interval_cannot_be_retried_as_zero_progress():
    b, _ = arm()
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    calls = []

    def native(packet, h):
        if calls:
            raise KnownRejection("limit")
        calls.append(h)

    with SolverArticulation(m) as host:
        receipt = host._publisher.apply(
            a, out, u, 0.002, lambda packet, dt: advance_fixed(native, packet, dt / 2, 2)
        )
        assert receipt.status is sim.StepStatus.PARTIAL
        assert receipt.advanced_dt == (0.001,) and receipt.reset_required == (True,)
        assert out.stamps == ()
        with pytest.raises(RuntimeError):
            host.step(a, out, u, dt=0.001)
