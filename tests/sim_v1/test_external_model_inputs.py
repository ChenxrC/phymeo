"""A closed-loop device can read observations separately from its power ports."""

import runpy
from contextlib import contextmanager
from math import pi
from pathlib import Path

import pytest

from phymeo import actuation as ac
from phymeo import coupling, sim


def scene():
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    return builder, builder.lookup(arm, "joint", "yaw"), builder.lookup(arm, "joint", "slide")


class Measurements(ac.Encoder):
    def signals(self, state):
        return {
            "flange_angle": (state.joint_q[0], 0.5),
            "flange_speed": state.joint_qd[:2],
            "flange_acceleration": (2.5, 3.0),
        }


class TwoAxis(ac.ExternalBackend):
    capabilities = ac.Host.capabilities

    def evaluate(self, inputs, memory, dt):
        # The flanges are sensed on the real frame and the rotors can be predicted.
        assert inputs["theta[1]"] == pytest.approx(0)
        assert inputs["theta[2]"] == pytest.approx(0.5)
        assert inputs["velocity[1]"] == 0
        assert inputs["accel[2]"] == -3
        return ac.ExternalResult({"T1": inputs["q1"] + inputs["accel[1]"], "T2": inputs["w2"]})


def closed_loop(b, yaw, *, sensor):
    arm = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"), name="second")
    other = b.lookup(arm, "joint", "yaw")
    device = ac.ExternalModel(
        type_id="test.closed_loop",
        backend=TwoAxis(),
        fixed_dt=0.001,
        mechanical_ports={"first": ac.RotationalPort(), "second": ac.RotationalPort()},
        inputs={
            "flange_angle": ac.InputPort("theta", "rad", source="sensor.flange_angle", shape=(2,)),
            "flange_speed": ac.InputPort(
                "velocity", "rad/s", source="sensor.flange_speed", shape=(2,)
            ),
            "flange_acceleration": ac.InputPort(
                "accel", "rad/s^2", source="sensor.flange_acceleration", shape=(2,), sign=-1
            ),
            "first.position": ac.InputPort("q1"),
            "first.velocity": ac.InputPort("w1"),
            "second.position": ac.InputPort("q2"),
            "second.velocity": ac.InputPort("w2"),
        },
        outputs={"first.torque": ac.OutputPort("T1"), "second.torque": ac.OutputPort("T2")},
    )
    return b.add_actuator(
        model=device,
        sensor=sensor,
        transmissions={"first": ac.Direct(yaw), "second": ac.Direct(other)},
    )


def test_closed_loop_model_receives_measurements_without_an_outer_controller():
    b, yaw, _ = scene()
    h = closed_loop(b, yaw, sensor=Measurements())
    m = b.finalize()
    state, control = m.state(), m.control()
    with pytest.raises(ValueError, match="flange_angle"):
        control.set_actuator(h, flange_angle=(1.0, 2.0))
    prediction = state.snapshot()
    prediction.joint_q[0] = 0.75
    prediction.joint_qd[2] = 1.5
    current, nxt = h.state(state), h.state()
    h.step(prediction, control, current, nxt)
    assert nxt.ports["first"].effort == pytest.approx(-1.75)
    assert nxt.ports["second"].effort == pytest.approx(1.5)
    assert nxt.controller_time is None


def test_missing_observation_is_not_silently_filled():
    b, yaw, _ = scene()
    closed_loop(b, yaw, sensor=ac.Encoder())
    with pytest.raises(ValueError, match="sensor.flange"):
        b.finalize()

    class Incomplete(Measurements):
        def signals(self, state):
            return {"flange_acceleration": (1.0,)}

    b, yaw, _ = scene()
    h = closed_loop(b, yaw, sensor=Incomplete())
    m = b.finalize()
    state, out, control = m.state(), m.state(), m.control()
    with pytest.raises(ValueError, match="sensor.flange_acceleration"):
        h.step(state, out, control)
    assert state.actuator(h).time == 0
    with pytest.raises(RuntimeError, match="actuator.step"):
        _ = control.joint_f


def test_controller_and_model_share_one_measurement_per_substep():
    calls = []

    class ShaftSensor(ac.Encoder):
        def signals(self, state):
            calls.append(1)
            return {"angle": pi / 2}

    class Gain(ac.ExternalBackend):
        def evaluate(self, inputs, memory, dt):
            return ac.ExternalResult({"duty": inputs["theta"] / 180})

    class Shaft(ac.ExternalBackend):
        def evaluate(self, inputs, memory, dt):
            return ac.ExternalResult({"T": inputs["d"] * inputs["theta"]})

    c = ac.ExternalController(
        backend=Gain(),
        timestep=0.001,
        inputs={"position": ac.InputPort("theta", "deg", source="sensor.angle")},
        outputs={"duty": ac.OutputPort("duty")},
    )
    device = ac.ExternalModel(
        backend=Shaft(),
        type_id="tests.shaft",
        mechanical_port=ac.RotationalPort(),
        inputs={
            "position": ac.InputPort("theta", "rad", source="sensor.angle"),
            "duty": ac.InputPort("d", source="controller.duty"),
        },
        outputs={"torque": ac.OutputPort("T")},
    )
    b, yaw, _ = scene()
    h = b.add_actuator(joint=yaw, model=device, sensor=ShaftSensor(), controller=c, timestep=0.0005)
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    for _ in range(2):
        h.step(a, out, u)
        assert out.actuator(h).effort == pytest.approx(pi / 4)
    assert len(calls) == 2


class Curve:
    def predict(self, state, *, dt):
        forecast = state.snapshot()
        forecast.joint_q[1] = 0.02
        forecast.joint_qd[1] = 0.5
        forecast.joint_q[0] = 0.03
        forecast.joint_qd[0] = 0.25
        return forecast


EXAMPLE = Path(__file__).resolve().parents[2] / "examples/newton_style/interval_hydraulics.py"


def cylinders(backend, tmp_path):
    cylinder_model = runpy.run_path(str(EXAMPLE))["cylinder_model"]
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    # Provide two prismatic ports in one articulation.
    path = tmp_path / "two_slides.urdf"
    arm = Path(sim.__file__).with_name("arm.urdf").read_text(encoding="utf-8")
    path.write_text(
        arm.replace('name="yaw" type="revolute"', 'name="lift" type="prismatic"'), encoding="utf-8"
    )
    robot = b.add_urdf(path)
    pitch = b.lookup(robot, "joint", "slide")
    lift = b.lookup(robot, "joint", "lift")
    h = b.add_actuator(
        model=cylinder_model(backend),
        transmissions={"pitch": ac.Direct(pitch), "lift": ac.Direct(lift)},
    )
    return b.finalize(), h


def test_interval_inputs_use_each_hydraulic_step_clock_and_interpolated_motion(tmp_path):
    packets = []
    pack = runpy.run_path(str(EXAMPLE))["pack_interval"]

    class Trace(ac.ExternalBackend):
        capabilities = ac.Host.capabilities

        def evaluate(self, inputs, memory, dt):
            packets.append(pack(inputs, dt))
            return ac.ExternalResult({"pitchHyd_force_Output": 1, "liftHyd_force_Output": 2})

    m, h = cylinders(Trace(), tmp_path)
    state, out, u = m.state(), m.state(), m.control()
    u.set_actuator(h, lift_valve=0.4, pitch_valve=0.1)
    with pytest.raises(ValueError, match="start"):
        u.set_actuator(h, start=2)
    dt = 0.0004
    predicted = Curve().predict(state, dt=dt)
    interpolation = coupling.Hermite()
    with sim.solvers.SolverArticulation(m, timestep=dt) as mechanics:
        method = coupling.Jacobi(motion_predictor=Curve(), interpolation=interpolation)
        solver = sim.solvers.SolverCoupled(mechanics, [h], method=method)
        assert solver.step(state, out, u).status is sim.StepStatus.ACCEPTED
    assert len(packets) == 8
    for k, packet in enumerate(packets):
        assert tuple(packet) == (
            "segmentStart",
            "inverseDuration",
            "pitchPosMid",
            "pitchVMid",
            "liftPosMid",
            "liftVMid",
            "pitchPosEnd",
            "pitchVEnd",
            "liftPosEnd",
            "liftVEnd",
            "liftLeverStart",
            "pitchLeverStart",
            "liftLeverEnd",
            "pitchLeverEnd",
        )
        assert packet["segmentStart"] == pytest.approx(k * h.timestep)
        assert packet["inverseDuration"] == pytest.approx(20000)
        assert packet["liftLeverStart"] == packet["liftLeverEnd"] == 0.4
        assert packet["pitchLeverStart"] == packet["pitchLeverEnd"] == 0.1
        for label, fraction in (("Mid", 0.5), ("End", 1.0)):
            expected = interpolation(state, predicted, time=(k + fraction) * h.timestep, dt=dt)
            for i, key in ((1, "pitch"), (0, "lift")):
                assert packet[key + "Pos" + label] == pytest.approx(expected.joint_q[i])
                assert packet[key + "V" + label] == pytest.approx(expected.joint_qd[i])
    assert out.actuator(h).ports["pitch"].position == pytest.approx(0.02)
    assert out.actuator(h).ports["lift"].position == pytest.approx(0.03)


def test_manual_interval_sampling_is_replayable_and_never_changes_load_geometry(tmp_path):
    class Hydraulic(ac.ExternalBackend):
        def evaluate(self, inputs, memory, dt):
            return ac.ExternalResult(
                {
                    "pitchHyd_force_Output": inputs["pitchPosMid"],
                    "liftHyd_force_Output": inputs["liftPosEnd"],
                }
            )

    m, h = cylinders(Hydraulic(), tmp_path)
    a, u = m.state(), m.control()
    previous, nxt = h.state(a), h.state()
    end = Curve().predict(a, dt=h.timestep)
    calls = []

    def at(fraction):
        calls.append(fraction)
        result = a.snapshot()
        result.joint_q[1] = 0.006
        return result

    h.step(end, u, previous, nxt, motion_at=at)
    assert calls == [0.5]
    assert nxt.ports["pitch"].position == pytest.approx(0.02)
    assert nxt.ports["pitch"].effort == pytest.approx(0.006)
    assert nxt.ports["lift"].effort == pytest.approx(0.03)
    wrong_model = scene()[0].finalize()
    with pytest.raises(ValueError, match="same model"):
        h.step(end, u, previous, nxt, motion_at=lambda _: wrong_model.state())
    assert nxt.ports["pitch"].effort == pytest.approx(0.006)
    h.step(end, u, previous, nxt)
    assert nxt.ports["pitch"].effort == pytest.approx(0.02)


@pytest.mark.parametrize("at", [-0.2, 1.2, float("inf")])
def test_invalid_motion_fraction_fails_during_model_declaration(at):
    with pytest.raises(ValueError, match="at"):
        ac.ModelDescriptor(
            type_id="bad.interval",
            mechanical_port=ac.RotationalPort(),
            inputs={"position": ac.InputPort("q", at=at)},
            outputs={"torque": ac.OutputPort("T")},
        )


def test_checkpoint_sessions_replay_model_and_controller_and_recover_from_failure():
    class Engine:
        def __init__(self, output):
            self.output = output
            self.count = 0
            self.borrowed = {}
            self.fail = False
            self.active = False

        def checkpoint(self):
            return (self.count,)

        def restore(self, memory):
            (self.count,) = memory
            self.borrowed.clear()

        def step(self, inputs, dt):
            assert self.active
            assert inputs["clock"] == pytest.approx(self.count * dt)
            self.count += 1
            if self.fail:
                raise RuntimeError("device rejected after mutation")
            self.borrowed[self.output] = self.count * inputs.get("u", 0.1)
            return self.borrowed

    sessions = {"controller": Engine("d"), "drive": Engine("T")}

    class Adapter(ac.CheckpointAdapter):
        capabilities = ac.Capabilities(
            checkpoint=True,
            restore=True,
            trial_step=True,
            rollback=True,
            substepping=True,
            reset=True,
        )

        def validate(self, resource, descriptor):
            assert resource in sessions

        @contextmanager
        def session(self, resource, *, initialize):
            engine = sessions[resource]
            assert not engine.active
            if initialize:
                engine.restore((0,))
            engine.active = True
            try:
                yield engine
            finally:
                engine.active = False

    adapter = Adapter()
    clock = ac.InputPort("clock", "s", source="time")
    c = ac.ExternalController(
        backend=ac.MRDF("controller", adapter=adapter),
        timestep=0.001,
        inputs={"t": clock},
        outputs={"duty": ac.OutputPort("d")},
    )
    model = ac.ExternalModel(
        type_id="tests.clocked",
        backend=ac.MRDF("drive", adapter=adapter),
        fixed_dt=0.0005,
        mechanical_port=ac.RotationalPort(),
        inputs={"t": clock, "duty": ac.InputPort("u", source="controller.duty")},
        outputs={"torque": ac.OutputPort("T")},
    )
    b, yaw, _ = scene()
    h = b.add_actuator(joint=yaw, model=model, controller=c)
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    with sim.solvers.SolverArticulation(m, timestep=0.001) as mechanics:
        solver = sim.solvers.SolverCoupled(mechanics, [h], method=coupling.Explicit())
        sessions["drive"].fail = True
        with pytest.raises(RuntimeError, match="after mutation"):
            solver.step(a, out, u)
        assert a.actuator(h).time == 0
        assert all(not s.active and s.count == 0 for s in sessions.values())
        sessions["drive"].fail = False
        for i in (1, 2):
            assert solver.step(a, out, u).status is sim.StepStatus.ACCEPTED
            a, out = out, a
            assert a.actuator(h).controller_memory == (i,)
            assert a.actuator(h).memory == (2 * i,)
            assert a.actuator(h).effort == pytest.approx(0.2 * i**2)
            assert all(not s.active for s in sessions.values())
        reset = solver.reset()
        assert reset.actuator(h).memory == reset.actuator(h).controller_memory == (0.0,)
        out = m.state()
        assert solver.step(reset, out, u).status is sim.StepStatus.ACCEPTED
        assert out.actuator(h).effort == pytest.approx(0.2)
