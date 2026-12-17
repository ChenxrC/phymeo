"""Import-only Newton source contract, motor physics and transactional TYX batches."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from phymeo import actuation as ac
from phymeo import sim
from phymeo.sim._publication import KnownRejection


def test_upstream_algorithms_and_launches_are_unchanged():
    root = Path(ac.__file__).parent / "backends" / "_newton"
    manifest = json.loads((root / "SOURCE.json").read_text())
    assert manifest["version"] == "1.9.0"
    for rel, expected in manifest["upstream_lf_sha256"].items():
        actual = (root / rel).read_text(encoding="utf-8")
        assert "import warp as wp" not in actual
        source = actual.replace(
            "from phymeo.backends._actuation_tyx import wp", "import warp as wp"
        )
        assert hashlib.sha256(source.encode()).hexdigest() == expected, rel


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def device(request):
    tyx = pytest.importorskip("tyx")
    if request.param == "cuda:0" and not tyx.cuda.is_available():
        pytest.skip("requires actual CUDA")
    return request.param


def register(builder, spec, *, v=0, world=None):
    arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"), world=world)
    builder.set_initial_state(arm, q=(0, 0), qd=(v, 0))
    return builder.add_actuator(actuator=spec, joint=builder.lookup(arm, "joint", "yaw"))


def test_motor_configuration_rejects_mixed_spaces_without_driver_or_fallback():
    for options, reason in [
        (dict(controller=ac.PD(1), backend=ac.NativeTYX()), "output type"),
        (dict(backend=ac.NativeTYX(), limits=ac.EffortLimit(1)), "only duty"),
        (dict(backend=ac.NativeTYX(), limits=ac.EffortSpeedLimit(2, 10, 1)), "only duty"),
        (dict(backend=ac.Host()), "requires NativeTYX"),
    ]:
        b = sim.ModelBuilder()
        register(b, ac.Actuator(model=ac.DCMotor(0.2, 2, 24), **options))
        with pytest.raises(ValueError if "output" not in reason else TypeError, match=reason):
            b.finalize()


@pytest.mark.tyx
def test_dc_batch_distinct_parameters_reversal_regeneration_and_duty_saturation(
    device, monkeypatch
):
    worlds = (11, 5, 23, 18)
    b = sim.ModelBuilder(world_keys=worlds, gravity=(0, 0, 0))
    speeds = np.array([0, 1, -1, 2.0])
    constants = np.array([0.2, 0.3, 0.4, 0.5])
    ratios = np.array([3.0, 2.0, -3.0, 2.0])
    handles = []
    for key, v, kt, ratio in zip(worlds, speeds, constants, ratios, strict=True):
        spec = ac.Actuator(
            model=ac.DCMotor(kt, 2, 24),
            transmission=ac.FixedGear(ratio=ratio),
            backend=ac.NativeTYX(device),
        )
        handles.append(register(b, spec, v=v, world=key))
    m = b.finalize()
    (group,) = m.actuators
    assert group.members == tuple(handles)
    ((_, runner),) = m.actuation._batches
    calls = []
    run = runner.evaluate

    def record(rows, dt):
        calls.append(len(rows))
        return run(rows, dt)

    monkeypatch.setattr(runner, "evaluate", record)
    x, y, u = m.state(), m.state(), m.control()
    for duties in ([1.3, -0.7, 0, 0.04], [-2.0, 0.1, 0.3, 0.2]):
        for h, value in zip(handles, duties, strict=True):
            u.set_actuator(h, duty=value)
        group.step(x, y, u, dt=0.001)
        samples = y.actuation
        # Independent circuit and virtual-work checks, including a negative gear.
        volts = 24 * np.clip(duties, -1, 1)
        amps = (volts - constants * speeds * ratios) / 2
        np.testing.assert_allclose(u.joint_f[::2], ratios * constants * amps, atol=2e-6)
        np.testing.assert_allclose(
            [s.electrical.supply_current for s in samples], volts * amps / 24, atol=2e-6
        )
        np.testing.assert_allclose(
            [s.electrical.supply_conductance for s in samples], (volts / 24) ** 2 / 2, atol=2e-6
        )
        if duties[3] == 0.04:
            assert samples[3].electrical.supply_current < 0
        u.clear_actuation()
    assert calls == [4, 4]
    handles[2].step(x, y, u, dt=0.001)
    assert calls[-1] == 1 and y.actuator(handles[0]) == x.actuator(handles[0])
    u.clear_actuation()
    # Caller-owned history keeps a vectorized launch and honors world selection.
    predicted = x.snapshot()
    predicted.joint_qd[::2] = -speeds
    start, end = group.state(x), group.state()
    group.step(predicted, u, start, end, dt=0.001, worlds=(11, 23))
    assert calls[-1] == 2
    for i, motor in enumerate(handles):
        sample = end.actuator(motor)
        assert start.actuator(motor) == x.actuator(motor)
        if i in (0, 2):
            assert sample.time == 0.001
            assert sample.velocity == pytest.approx(-speeds[i] * ratios[i])
            assert u.joint_f[2 * i] == pytest.approx(sample.effort * ratios[i])
        else:
            assert sample == x.actuator(motor)
    u.clear_actuation()


@pytest.mark.tyx
def test_pid_retry_and_partial_world_commit_reload_accepted_integral(device, monkeypatch):
    spec = ac.Actuator(
        model=ac.DCMotor(0.2, 2, 24),
        backend=ac.NativeTYX(device),
        controller=ac.PID(1, 0.4, 0.02, integral_max=0.0015, output_space="duty"),
        limits=ac.CurrentDutyLimit(4, 0.85),
        transmission=ac.FixedGear(ratio=3),
    )
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    motor = register(b, spec)
    m = b.finalize()
    x, y, u = m.state(), m.state(), m.control()
    u.set_actuator(motor, q=1)

    def reject(*args):
        raise KnownRejection("mechanics rejected")

    with sim.solvers.SolverArticulation(m) as solver:
        with monkeypatch.context() as mock:
            mock.setattr(solver._backend, "advance", reject)
            motor.step(x, y, u, dt=0.001)
            assert solver.step(x, y, u, dt=0.001).status is sim.StepStatus.REJECTED
        assert x.actuator(motor).controller_memory == y.actuator(motor).controller_memory == (0.0,)
        motor.step(x, y, u, dt=0.001)
        assert solver.step(x, y, u, dt=0.001).accepted == (True,)
        assert y.actuator(motor).controller_memory == pytest.approx((0.001,))
        e = y.actuator(motor).electrical
        assert e.terminal_voltage == pytest.approx(8.0)
        assert e.motor_current == pytest.approx(4.0)
        np.testing.assert_allclose(y.drive_effort, [2.4, 0], atol=1e-6)
        motor.step(y, x, u, dt=0.001)
        assert solver.step(y, x, u, dt=0.001).accepted == (True,)
        assert x.actuator(motor).controller_memory == pytest.approx((0.0015,))
        assert solver.reset().actuation == m.actuation.initial

    b = sim.ModelBuilder(world_keys=(8, 2), gravity=(0, 0, 0))
    first, second = (register(b, spec, world=key) for key in (8, 2))
    m = b.finalize()
    x, y, u = m.state(), m.state(), m.control()
    u.set_actuator(first, q=1.0)
    u.set_actuator(second, q=-1.0)
    with sim.SolverHostWorlds(m) as solver:
        (group,) = m.actuators
        assert group.members == (first, second)
        group.step(x, y, u, dt=0.00025, worlds=(2,))
        second.step(x, y, u, dt=0.00075)
        assert y.actuator(second).time == pytest.approx(0.001)
        with pytest.raises(ValueError, match="outside the solver selection"):
            solver.step_worlds(x, y, u, 0.002, worlds=(8,))
        solver.step_worlds(x, y, u, 0.002, worlds=(2,))
        assert y.actuator(first) == x.actuator(first)
        assert y.actuator(second).controller_memory == pytest.approx((-0.001,))
        group.step(y, x, u, dt=0.0005)
        first.step(y, x, u, dt=0.0005)
        assert x.actuator(first).time == pytest.approx(0.001)
        assert x.actuator(second).time == pytest.approx(0.0015)
        solver.step_worlds(y, x, u, 0.001, worlds=(8, 2))
        assert x.actuator(first).controller_memory == pytest.approx((0.001,))
        # World 2 moved during the previous mechanical step. Integrate its new error.
        sample = x.actuator(second)
        previous = y.actuator(second).controller_memory[0]
        expected = max(-0.0015, previous + (-1.0 - sample.position) * 0.0005)
        assert sample.controller_memory == pytest.approx((expected,), rel=1e-6)


@pytest.mark.tyx
def test_overspeed_brakes_even_with_positive_command(device):
    spec = ac.Actuator(
        model=ac.IdealMotor(),
        backend=ac.NativeTYX(device),
        limits=(ac.EffortSpeedLimit(2, 10, 1), ac.EffortLimit(0.6)),
    )
    # Use the motor coordinate for the overspeed check.
    b = sim.ModelBuilder()
    drive = register(
        b,
        ac.Actuator(
            model=spec.model,
            backend=spec.backend,
            limits=spec.limits,
            transmission=ac.FixedGear(ratio=8),
        ),
        v=2,
    )
    m = b.finalize()
    u = m.control()
    u.set_actuator(drive, effort=7.0)
    packet, (sample,) = m.actuation.evaluate(m.state(), u.freeze(), 0.001)
    assert sample.requested_effort == 7.0
    assert sample.effort == pytest.approx(-0.6)
    assert packet.feedforward[0] == pytest.approx(-4.8)
