"""Composition, clock ownership and state isolation of actuator-local controllers."""

from dataclasses import replace
from math import tau
from pathlib import Path

import pytest

from phymeo import actuation as ac
from phymeo import coupling, sim


def arm():
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    asset = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    return builder, builder.lookup(asset, "joint", "yaw"), builder.lookup(asset, "joint", "slide")


class Servo(ac.ExternalBackend):
    capabilities = ac.Host.capabilities

    def evaluate(self, inputs, memory, dt):
        return ac.ExternalResult({"T": inputs["volts"] * inputs["run"] - inputs["omega"]})


def servo(named=False):
    return ac.ExternalModel(
        type_id="lab.servo",
        backend=Servo(),
        mechanical_ports={"shaft": ac.RotationalPort()} if named else None,
        mechanical_port=None if named else ac.RotationalPort(),
        inputs={
            "voltage": ac.InputPort("volts", source="controller.voltage"),
            "enable": ac.InputPort("run", unit="1", source="command"),
            "shaft.velocity" if named else "velocity": ac.InputPort(
                "omega", source="motion.velocity"
            ),
        },
        outputs={"shaft.torque" if named else "torque": ac.OutputPort("T")},
    )


@pytest.mark.parametrize("named", [False, True])
def test_pid_holds_voltage_and_allows_independent_enable(named):
    b, yaw, _ = arm()
    binding = {"transmissions": {"shaft": ac.Direct(yaw)}} if named else {"joint": yaw}
    h = b.add_actuator(model=servo(named), controller=ac.PID(2, 1, timestep=0.001), **binding)
    m = b.finalize()
    state, u = m.state(), m.control()
    u.set_position(h, 1)
    u.set_actuator(h, enable=1)
    with pytest.raises(ValueError, match="voltage"):
        u.set_actuator(h, voltage=4)
    current, output = h.state(state), h.state()
    for i in range(9):
        if i == 1:
            u.set_position(h, 3)
            u.set_actuator(h, enable=0)
        if i == 2:
            u.set_actuator(h, enable=1)
        h.step(state, u, current, output, dt=0.000125)
        current, output = output, current
        expected = 2.001 if i < 8 else 6.004
        assert current.outputs["controller.voltage"] == pytest.approx(expected)
        assert current.controller_time == pytest.approx(0 if i < 8 else 0.001)
        assert u.joint_f[0] == pytest.approx(0 if i == 1 else expected)
    assert state.actuator(h).controller_memory == (0,)
    assert current.controller_memory == pytest.approx((0.004,))


class Observations(ac.Encoder):
    def signals(self, state):
        return {"axes": state.joint_q[:2] + 1}


class PairControl(ac.ExternalBackend):
    capabilities = ac.Host.capabilities

    def initial_memory(self):
        return (0,)

    def evaluate(self, inputs, memory, dt):
        assert dt == 0.001
        assert inputs["axes[1]"] >= 1
        count = memory[0] + 1
        return ac.ExternalResult(
            {
                "d[1]": count * inputs["scale"],
                "d[2]": inputs["bus"] / 100,
                "diagnostic": inputs["axes[2]"],
            },
            (count,),
        )


class PairModel(ac.ExternalBackend):
    capabilities = ac.Host.capabilities

    def initial_memory(self):
        return (0,)

    def evaluate(self, inputs, memory, dt):
        assert dt == 0.000125
        return ac.ExternalResult(
            {
                "T": inputs["D[1]"],
                "F": inputs["D[2]"],
                "V": 24_000,
            },
            (memory[0] + 1,),
        )


def pair_controller():
    return ac.ExternalController(
        timestep=0.001,
        backend=PairControl(),
        inputs={
            "axes": ac.InputPort("axes", source="sensor.axes", shape=(2,)),
            "bus_voltage": ac.InputPort("bus", source="model.bus_voltage", default=12),
            "scale": ac.InputPort("scale", unit="1", source="command"),
        },
        outputs={
            "duty": ac.OutputPort("d", shape=(2,)),
            "diagnostic": ac.OutputPort("diagnostic", unit="1"),
        },
    )


def pair_model():
    return ac.ExternalModel(
        backend=PairModel(),
        type_id="example.shared",
        fixed_dt=0.000125,
        mechanical_ports={"turn": ac.RotationalPort(), "lift": ac.TranslationalPort()},
        inputs={"duty": ac.InputPort("D", source="controller.duty", shape=(2,))},
        outputs={
            "turn.torque": ac.OutputPort("T"),
            "lift.force": ac.OutputPort("F"),
            "bus_voltage": ac.OutputPort("V", unit="mV"),
        },
    )


def attach_pair(b, yaw, slide, controller, **kwargs):
    return b.add_actuator(
        model=pair_model(),
        controller=controller,
        transmissions={"turn": ac.Direct(yaw), "lift": ac.Direct(slide)},
        **kwargs,
    )


def test_separate_controller_and_motor_clocks_observations_and_rollback():
    b, yaw, slide = arm()
    h = attach_pair(b, yaw, slide, pair_controller(), sensor=Observations())
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(h, scale=0.25)
    with pytest.raises(ValueError, match="duty"):
        u.set_actuator(h, duty=1)
    h.step(a, out, u)
    assert out.actuator(h).outputs["controller.duty"] == (0.25, 0.12)
    u.clear_actuation()
    assert a.actuator(h).controller_time is None
    with sim.solvers.SolverArticulation(m, timestep=0.001) as mech:
        solver = sim.solvers.SolverCoupled(mech, [h], method=coupling.Jacobi())
        for step, duty in enumerate(((0.25, 0.12), (0.5, 0.24)), 1):
            assert solver.step(a, out, u).status is sim.StepStatus.ACCEPTED
            a, out = out, a
            sample = a.actuator(h)
            assert sample.controller_memory == (step,)
            assert sample.memory == (8 * step,)
            assert sample.outputs["controller.duty"] == pytest.approx(duty)
            assert sample.outputs["bus_voltage"] == 24
            assert sample.ports["turn"].effort == pytest.approx(duty[0])
            assert sample.ports["lift"].effort == pytest.approx(duty[1])


def test_configuration_fails_before_any_backend_advances():
    with pytest.raises(ValueError, match="timestep"):
        ac.PD(1, timestep=0)
    with pytest.raises(ValueError, match="timestep"):
        ac.PID(1, 0, timestep=-1)
    b, yaw, slide = arm()
    attach_pair(b, yaw, slide, pair_controller())
    with pytest.raises(ValueError, match="sensor.axes"):
        b.finalize()
    b, yaw, slide = arm()
    bad = replace(pair_controller(), outputs={"duty": ac.OutputPort("d", shape=(3,))})
    attach_pair(b, yaw, slide, bad, sensor=Observations())
    with pytest.raises(TypeError, match="controller output"):
        b.finalize()
    b, yaw, _ = arm()
    b.add_actuator(joint=yaw, model=servo())
    with pytest.raises(ValueError, match="controller output"):
        b.finalize()


@pytest.mark.parametrize("method", [coupling.Explicit, coupling.Jacobi, coupling.FixedPoint])
def test_controller_can_tick_without_a_completed_motor_step(method):
    b, yaw, _ = arm()
    handle = b.add_actuator(
        joint=yaw,
        controller=ac.PID(1, 1, timestep=0.001),
        model=servo(),
        timestep=0.002,
    )
    model = b.finalize()
    a, out, u = model.state(), model.state(), model.control()
    u.set_position(handle, 1)
    u.set_actuator(handle, enable=1)
    with sim.solvers.SolverArticulation(model, timestep=0.001) as mech:
        solver = sim.solvers.SolverCoupled(mech, [handle], method=method())
        assert solver.step(a, out, u).status is sim.StepStatus.ACCEPTED
        s = out.actuator(handle)
        assert s.time == 0 and s.effort == 0
        assert s.controller_time == 0
        assert s.controller_memory == pytest.approx((0.001,))
        assert s.outputs["controller.voltage"] == pytest.approx(1.001)
        assert a.actuator(handle).controller_time is None
        u.set_position(handle, 2)
        assert solver.step(out, a, u).status is sim.StepStatus.ACCEPTED
        s = a.actuator(handle)
        assert s.time == 0.002 and s.controller_time == 0.001
        error = 2 - s.measured_position
        assert s.controller_memory == pytest.approx((0.001 + error * 0.001,))
        assert s.outputs["controller.voltage"] == pytest.approx(error + s.controller_memory[0])
        # The motor's 2 ms interval uses the value latched at t=0.
        assert s.effort == pytest.approx(1.001 - s.velocity)


def test_non_divisible_clocks_replay_from_the_same_input():
    b, yaw, _ = arm()
    h = b.add_actuator(
        joint=yaw, controller=ac.PID(1, 1, timestep=0.0003), model=servo(), timestep=0.0005
    )
    m = b.finalize()
    a, u = m.state(), m.control()
    u.set_position(h, 1)
    u.set_actuator(h, enable=1)
    current, nxt = h.state(a), h.state()
    for i, count in enumerate((2, 4, 5, 7, 9, 10)):
        h.step(a, u, current, nxt)
        h.step(a, u, current, nxt)
        assert nxt.controller_time == pytest.approx((count - 1) * 0.0003)
        assert nxt.controller_memory == pytest.approx((count * 0.0003,))
        assert nxt.effort == pytest.approx(1 + 0.0003 * (1 + (i * 5) // 3))
        current, nxt = nxt, current


@pytest.mark.tyx
def test_shared_controller_config_resets_per_world():
    pytest.importorskip("tyx")
    b = sim.ModelBuilder(gravity=(0, 0, 0), world_keys=(4, 9))
    controller = ac.PID(1, 1, timestep=0.001)
    drives = []
    for w in (4, 9):
        asset = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"), world=w)
        drives.append(
            b.add_actuator(
                joint=b.lookup(asset, "joint", "yaw"),
                model=servo(),
                controller=controller,
                timestep=0.0005,
            )
        )
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    with sim.solvers.SolverPhyCore(m, timestep=0.0005, use_mujoco_tyx=True) as solver:
        for i, h in enumerate(drives, 1):
            u.set_position(h, i)
            h.step(a, out, u)
        assert solver.step(a, out, u, dt=0.0005).status is sim.StepStatus.ACCEPTED
        left, right = drives
        assert out.actuator(left).controller_memory == pytest.approx((0.001,))
        assert out.actuator(right).controller_memory == pytest.approx((0.002,))
        state = solver.reset(worlds=[9])
        assert state.actuator(left) == out.actuator(left)
        assert state.actuator(right).controller_time is None
        assert state.actuator(right).controller_memory == (0.0,)
        assert "controller.voltage" not in state.actuator(right).outputs


def test_exchange_can_read_and_reject_a_controller_only_update():
    b, yaw, _ = arm()
    h = b.add_actuator(
        joint=yaw, model=servo(), timestep=0.002, controller=ac.PID(1, 1, timestep=0.0005)
    )
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_position(h, 1)
    attempts = []

    def exchange(samples, control):
        attempts.append(samples[h])
        assert control.joint_f[0] == 0
        if len(attempts) == 1:
            raise RuntimeError("retry exchange")

    with sim.solvers.SolverArticulation(m, timestep=0.001) as mech:
        solver = sim.solvers.SolverCoupled(mech, [h], method=coupling.Explicit(exchange=exchange))
        with pytest.raises(RuntimeError, match="retry exchange"):
            solver.step(a, out, u)
        assert a.actuator(h).controller_memory == (0.0,)
        assert solver.step(a, out, u).status is sim.StepStatus.ACCEPTED
        assert attempts[0] == attempts[1] == out.actuator(h)
        assert attempts[1].controller_time == 0.0005
        assert attempts[1].controller_memory == pytest.approx((0.001,))


class AxisControl(ac.ExternalBackend):
    capabilities = ac.Host.capabilities

    def evaluate(self, inputs, memory, dt):
        return ac.ExternalResult({"u[1]": inputs["speed"] / 100, "u[2]": inputs["last"]})


def test_controller_motion_units_and_last_named_effort_feedback():
    controller = ac.ExternalController(
        backend=AxisControl(),
        inputs={
            "speed": ac.InputPort("speed", unit="rpm", source="motion.turn.velocity"),
            "turn.torque": ac.InputPort("last", source="model.turn.torque", default=0.25),
        },
        outputs={"duty": ac.OutputPort("u", shape=(2,))},
    )
    b, yaw, slide = arm()
    h = attach_pair(b, yaw, slide, controller)
    m = b.finalize()
    a, u = m.state(), m.control()
    predicted = a.snapshot()
    predicted.joint_qd[0] = tau
    current, nxt = h.state(a), h.state()
    h.step(predicted, u, current, nxt)
    assert nxt.outputs["controller.duty"] == pytest.approx((0.6, 0.25))
    h.step(predicted, u, nxt, current)
    assert current.outputs["controller.duty"] == pytest.approx((0.6, 0.6))
    b, yaw, slide = arm()
    bad = replace(
        controller,
        inputs={"speed": ac.InputPort("speed", unit="rpm", source="motion.lift.velocity")},
    )
    attach_pair(b, yaw, slide, bad)
    with pytest.raises(ValueError, match="motion unit"):
        b.finalize()


class DutyControl(ac.ExternalBackend):
    capabilities = ac.Host.capabilities

    def evaluate(self, inputs, memory, dt):
        return ac.ExternalResult({"u": inputs["setpoint"] / 2})


@pytest.mark.tyx
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_external_controller_drives_builtin_tyx_motor(device):
    tyx = pytest.importorskip("tyx")
    if device != "cpu" and not tyx.cuda.is_available():
        pytest.skip("CUDA hardware required")
    b, yaw, _ = arm()
    controller = ac.ExternalController(
        backend=DutyControl(),
        timestep=0.001,
        inputs={"target": ac.InputPort("setpoint", source="command")},
        outputs={"duty": ac.OutputPort("u")},
    )
    h = b.add_actuator(
        joint=yaw, controller=controller, model=ac.DCMotor(0.2, 2, 24), timestep=0.0005
    )
    m = b.finalize(device=device)
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(h, target=0.5)
    h.step(a, out, u)
    u.set_actuator(h, target=0.1)
    h.step(a, out, u)
    assert out.actuator(h).outputs["controller.duty"] == 0.25
    assert out.actuator(h).effort == pytest.approx(0.6)


class SampleFile(ac.FileAdapter):
    def validate(self, resource, descriptor):
        assert resource == "control.mrdf"
        assert descriptor.outputs["duty"].shape == (10,)

    def evaluate(self, resource, inputs, memory, dt):
        assert dt == 0.001
        return ac.ExternalResult({f"d[{i}]": inputs["ref"] * i / 10 for i in range(1, 11)})


class MotorFile(ac.FileAdapter):
    capabilities = ac.Host.capabilities

    def validate(self, resource, descriptor):
        assert resource == "motor.mrdf"
        assert descriptor.inputs["duty"].shape == (10,)

    def evaluate(self, resource, inputs, memory, dt):
        assert tuple(inputs) == tuple(f"D[{i}]" for i in range(1, 11))
        return ac.ExternalResult({"T": inputs["D[10]"] - inputs["D[1]"]})


def test_two_file_adapters_share_numeric_channel_order_and_respect_distinct_capabilities():
    controller = ac.ExternalController(
        backend=ac.MRDF("control.mrdf", adapter=SampleFile()),
        timestep=0.001,
        inputs={"target_position": ac.InputPort("ref", source="command")},
        outputs={"duty": ac.OutputPort("d", shape=(10,))},
    )
    motor = ac.ExternalModel(
        type_id="tests.shared",
        backend=ac.MRDF("motor.mrdf", adapter=MotorFile()),
        mechanical_port=ac.RotationalPort(),
        fixed_dt=0.000125,
        inputs={"duty": ac.InputPort("D", shape=(10,), source="controller.duty")},
        outputs={"torque": ac.OutputPort("T")},
    )
    b, yaw, _ = arm()
    h = b.add_actuator(joint=yaw, controller=controller, model=motor)
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_position(h, 0.5)
    with sim.solvers.SolverArticulation(m, timestep=0.001) as mech:
        solver = sim.solvers.SolverCoupled(mech, [h], method=coupling.Explicit())
        assert solver.step(a, out, u).status is sim.StepStatus.ACCEPTED
        assert out.actuator(h).effort == pytest.approx(0.45)
        assert out.actuator(h).outputs["controller.duty"] == pytest.approx(
            [i / 20 for i in range(1, 11)]
        )


@pytest.mark.tyx
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("controller", [ac.PD(1, timestep=0.001), ac.PID(1, 1, timestep=0.001)])
def test_native_motor_updates_velocity_with_held_controller_duty(controller, device):
    tyx = pytest.importorskip("tyx")
    if device != "cpu" and not tyx.cuda.is_available():
        pytest.skip("CUDA hardware required")
    b, yaw, _ = arm()
    h = b.add_actuator(
        joint=yaw, model=ac.DCMotor(0.2, 2, 24), controller=controller, timestep=0.0005
    )
    m = b.finalize(device=device)
    a, u = m.state(), m.control()
    u.set_position(h, 0.2)
    current, nxt = h.state(a), h.state()
    h.step(a, u, current, nxt)
    duty = nxt.outputs["controller.duty"]
    assert duty == pytest.approx(0.2002 if isinstance(controller, ac.PID) else 0.2)
    u.set_position(h, 0.5)
    predicted = a.snapshot()
    predicted.joint_qd[0] = 1.0
    h.step(predicted, u, nxt, current)
    assert current.effort == pytest.approx(nxt.effort - 0.02, abs=1e-6)
    assert current.controller_memory == nxt.controller_memory
    h.step(a, u, current, nxt)
    assert nxt.controller_time == pytest.approx(0.001)
    assert nxt.outputs["controller.duty"] == pytest.approx(
        0.5007 if isinstance(controller, ac.PID) else 0.5
    )
