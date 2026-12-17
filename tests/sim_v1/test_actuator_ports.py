"""Unified actuator ports, validation, rollback and user-owned black-box models."""

from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from phymeo import actuation as ac
from phymeo import sim
from phymeo.sim._publication import KnownRejection

DT = 0.001


def arm(**options):
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    link = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"), **options)
    return builder, builder.lookup(link, "joint", "yaw"), builder.lookup(link, "joint", "slide")


@dataclass(frozen=True, slots=True)
class Winding(ac.ExternalBackend):
    """One recoverable time integral, real speed feedback and named telemetry."""

    resistance: float = 2.0

    def initial_memory(self):
        return (0.0,)

    def evaluate(self, inputs, memory, dt):
        current = (inputs["V"] - 0.2 * inputs["omega"]) / self.resistance
        charge = memory[0] + current * dt
        return ac.ExternalResult({"T": current * 0.2, "I": current, "Q": charge}, (charge,))


def motor(**overrides):
    options = dict(
        type_id="electrical.dc_motor",
        backend=Winding(),
        mechanical_port=ac.RotationalPort(),
        inputs={
            "voltage": ac.InputPort("V", "V"),
            "velocity": ac.InputPort("omega", "rad/s", source="motion"),
        },
        outputs={
            "effort": ac.OutputPort("T", "N*m"),
            "motor_current": ac.OutputPort("I", "A"),
            "charge": ac.OutputPort("Q", "C"),
        },
    )
    return ac.ExternalModel(**(options | overrides))


def test_external_motor_named_inputs_feedback_and_telemetry():
    b, yaw, _ = arm()
    drive = b.add_actuator(model=motor(name="left"), joint=yaw, transmission=ac.FixedGear(ratio=8))
    assert drive.name == "left"
    m = b.finalize()
    assert m.actuation.descriptor(drive).input_signal is ac.Signal.VOLTAGE
    assert m.joint_target_mode(yaw) is sim.JointTargetMode.EFFORT
    a, out, u = m.state(), m.state(), m.control()
    with pytest.raises(ValueError, match="unsupported"):
        u.set_actuator(drive, velocity=5.0)
    u.set_actuator(drive, voltage=9.6)
    with sim.solvers.SolverArticulation(m) as solver:
        drive.step(a, out, u, dt=DT)
        assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        sample = out.actuator(drive)
        assert sample.outputs == pytest.approx(
            {"motor_current": 4.8, "effort": 0.96, "charge": 0.0048}
        )
        with pytest.raises(TypeError):
            sample.outputs["motor_current"] = 0
        assert out.drive_effort[0] == pytest.approx(7.68)
        drive.step(out, a, u, dt=DT)
        assert solver.step(out, a, u, dt=DT).status is sim.StepStatus.ACCEPTED
        current = (9.6 - 0.2 * 8 * out.joint_qd[0]) / 2
        assert current < 4.8
        assert a.actuator(drive).outputs["motor_current"] == pytest.approx(current)
        assert solver.reset().actuator(drive).memory == (0.0,)


@pytest.mark.parametrize(
    "controller",
    [
        ac.PD(15),
        ac.PID(15, 0, output=ac.Signal.VOLTAGE),
        ac.PD(15, output="voltage"),
    ],
)
def test_explicit_or_inferred_controller_signal(controller):
    b, yaw, _ = arm()
    h = b.add_actuator(
        joint=yaw, model=motor(), controller=controller, transmission=ac.FixedGear(ratio=8)
    )
    m = b.finalize()
    assert h.controller.output is ac.Signal.VOLTAGE
    u = m.control()
    u.set_position(h, 0.08)
    packet, (sample,) = m.actuation.evaluate(m.state(), u.freeze(), DT)
    assert packet.feedforward[0] == pytest.approx(7.68)
    assert sample.outputs["motor_current"] == pytest.approx(4.8)


def test_controller_output_space_compatibility():
    assert ac.PID(1, 0, output=ac.Signal.DUTY).output_type is ac.DutyCommand
    assert ac.PD(1, output_space="duty").output is ac.Signal.DUTY
    with pytest.raises(ValueError, match="disagree"):
        ac.PD(1, output_space="effort", output=ac.Signal.VOLTAGE)
    for model, signal in [(motor(), ac.Signal.DUTY), (ac.DCMotor(0.2, 2, 24), ac.Signal.PRESSURE)]:
        b, yaw, _ = arm()
        b.add_actuator(joint=yaw, controller=ac.PID(1, 0, output=signal), model=model)
        with pytest.raises(TypeError, match="controller output"):
            b.finalize()


def test_registry_versioning_immutable_config_and_fingerprint():
    ports = {"voltage": ac.InputPort("V"), "velocity": ac.Signal.VELOCITY}
    desc = motor(inputs=ports).descriptor
    ports.clear()
    assert len(desc.inputs) == 2
    registry = ac.ModelRegistry()
    registry.register(desc)
    registry.register(desc)
    registry.register(replace(desc, version="2"))
    assert registry.lookup(desc.type_id, "2").version == "2"
    with pytest.raises(ValueError, match="conflicting"):
        registry.register(motor().descriptor)
    with pytest.raises(KeyError):
        ac.ModelRegistry().lookup(desc.type_id)

    def fingerprint(version, r):
        b, yaw, _ = arm()
        b.add_actuator(
            joint=yaw, model=registry.create(desc.type_id, backend=Winding(r), version=version)
        )
        return b.finalize().fingerprint

    assert fingerprint("1", 2) == fingerprint("1", 2)
    assert len({fingerprint("1", 2), fingerprint("1", 3), fingerprint("2", 2)}) == 3


def test_delay_and_external_state_advance_only_on_acceptance(monkeypatch):
    b, yaw, _ = arm()
    h = b.add_actuator(
        joint=yaw,
        model=motor(),
        controller=ac.PID(1, 1),
        command_interface=ac.Delay(1),
    )
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_position(h, 0.2)

    def reject(*args):
        raise KnownRejection("no mechanical progress")

    with sim.solvers.SolverArticulation(m) as solver:
        h.step(a, out, u, dt=DT)
        u.clear_actuation()
        h.step(a, out, u, dt=DT)
        assert solver.step(a, out, u, dt=DT).accepted == (True,)
        assert out.actuator(h).effort == 0.0
        u.set_position(h, 0.5)
        h.step(out, a, u, dt=DT)
        attempted = a.actuation
        with monkeypatch.context() as mock:
            mock.setattr(solver._backend, "advance", reject)
            assert solver.step(out, a, u, dt=DT).status is sim.StepStatus.REJECTED
        assert out.actuator(h).memory == (0.0,)
        h.step(out, a, u, dt=DT)
        assert a.actuation == attempted
        assert solver.step(out, a, u, dt=DT).status is sim.StepStatus.ACCEPTED
        sample = a.actuator(h)
        assert sample.controller_memory == pytest.approx((0.2 * DT,))
        assert sample.command_memory[0].q == 0.5
        assert sample.memory == pytest.approx(((0.2 + 0.2 * DT) / 2 * DT,))
        assert solver.reset().actuator(h).command_memory[0].q == 0.0


@dataclass(frozen=True, slots=True)
class Cylinder(ac.ExternalBackend):
    def evaluate(self, inputs, memory, dt):
        assert inputs == pytest.approx({"mm": -10, "valve": 0.25, "P": 2.0})
        return ac.ExternalResult({"pull": -2.0, "reading": inputs["P"]})


def test_user_type_multiple_commands_conversion_and_sign():
    b, _, slide = arm()
    b.set_initial_state(slide.asset, q=(0.0, 0.01), qd=(0.0, 0.0))
    h = b.add_actuator(
        joint=slide,
        model=ac.ExternalModel(
            type_id="lab.custom_cylinder",
            mechanical_port=ac.TranslationalPort(),
            backend=Cylinder(),
            inputs={
                "position": ac.InputPort("mm", "mm", source="motion", sign=-1),
                "valve_opening": ac.InputPort("valve", "1"),
                "pressure": ac.InputPort("P", "bar"),
            },
            outputs={
                "effort": ac.OutputPort("pull", "N", sign=-1),
                "pressure_a": ac.OutputPort("reading", "bar", signal=ac.Signal.PRESSURE),
            },
        ),
    )
    m = b.finalize()
    u = m.control()
    u.set_actuator(h, valve_opening=0.25, pressure=200000.0)
    packet, (sample,) = m.actuation.evaluate(m.state(), u.freeze(), DT)
    assert packet.feedforward[1] == 2.0
    assert sample.outputs["pressure_a"] == 200000.0


def test_multi_world_reuse_never_shares_memory():
    b = sim.ModelBuilder(world_keys=(4, 9), gravity=(0, 0, 0))
    spec = motor()
    handles = []
    for world in (4, 9):
        asset = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"), world=world)
        handles.append(b.add_actuator(joint=b.lookup(asset, "joint", "yaw"), model=spec))
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(handles[0], voltage=4.0)
    u.set_actuator(handles[1], voltage=8.0)
    with sim.solvers.SolverHostWorlds(m) as solver:
        handles[0].step(a, out, u, dt=DT)
        solver.step_worlds(a, out, u, dt=DT, worlds=(4,))
        assert out.actuator(handles[0]).memory == (0.002,)
        assert out.actuator(handles[1]).memory == (0.0,)


def test_port_and_execution_errors_are_explicit():
    with pytest.raises(ValueError, match="voltage"):
        motor(inputs={"voltage": ac.InputPort("x", "A")})
    with pytest.raises(TypeError, match="InputPort"):
        motor(inputs={"voltage": ac.OutputPort("x", "V")})
    with pytest.raises(ValueError, match="effort output"):
        motor(outputs={"velocity": ac.Signal.VELOCITY})
    with pytest.raises(ValueError, match="duplicate"):
        motor(inputs={"current": ac.InputPort("x"), "voltage": ac.InputPort("x")})
    b, _, slide = arm()
    b.add_actuator(joint=slide, model=motor())
    with pytest.raises(ValueError, match="requires revolute"):
        b.finalize()
    b, yaw, _ = arm()
    b.add_actuator(joint=yaw, model=motor(fixed_dt=DT))
    m = b.finalize()
    with pytest.raises(ValueError, match="requires dt"):
        m.actuation.evaluate(m.state(), m.control().freeze(), DT * 2)
    b, yaw, _ = arm()
    b.add_actuator(joint=yaw, model=motor(), effort_mode=ac.EffortMode.IMPLICIT)
    with pytest.raises(NotImplementedError, match="explicit effort"):
        b.finalize()


@pytest.mark.parametrize("backend", [ac.FMI("m.fmu"), ac.MRDF("m.dll"), ac.CustomDLL("m.dll")])
def test_no_silent_file_backend_fallback(backend):
    b, yaw, _ = arm()
    b.add_actuator(joint=yaw, model=motor(backend=backend))
    with pytest.raises(NotImplementedError, match="adapter"):
        b.finalize()


def test_joint_target_modes_are_separate_from_motor_signals():
    b, yaw, slide = arm(actuated_joints=("yaw",))
    b.set_drive(yaw.asset, kp=2, kd=1, effort_limit=3)
    m = b.finalize()
    assert m.joint_target_mode(slide) is sim.JointTargetMode.NONE
    assert m.joint_target_mode(yaw) is sim.JointTargetMode.POSITION_VELOCITY


@dataclass(frozen=True, slots=True)
class FixtureAdapter(ac.FileAdapter):
    def validate(self, resource, descriptor):
        assert resource == "fixture.model"
        assert descriptor.inputs["voltage"].variable == "V"

    def initial_memory(self, resource):
        return (0.0,)

    def evaluate(self, resource, inputs, memory, dt):
        assert resource == "fixture.model"
        return Winding().evaluate(inputs, memory, dt)


def test_file_resource_is_passed_to_adapter_and_reused_by_handle():
    b, yaw, _ = arm()
    drive = b.add_actuator(
        joint=yaw,
        model=motor(backend=ac.CustomDLL("fixture.model", adapter=FixtureAdapter())),
    )
    m = b.finalize()
    u = m.control()
    u.set_actuator(drive, voltage=10.0)
    packet, (sample,) = m.actuation.evaluate(m.state(), u.freeze(), DT)
    assert sample.memory == pytest.approx((0.005,))
    assert packet.feedforward[0] == pytest.approx(1.0)


def test_invalid_adapter_output_leaves_no_pending_packet():
    b, yaw, _ = arm()
    external = motor(outputs={"effort": ac.OutputPort("wrong_name")})
    drive = b.add_actuator(joint=yaw, model=external)
    m = b.finalize()
    a, u = m.state(), m.control()
    for _ in range(2):
        with pytest.raises(ValueError, match="missing output"):
            drive.step(a, m.state(), u, dt=DT)
    assert a.actuation == m.actuation.initial


@pytest.mark.tyx
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_tyx_and_black_box_share_the_step_and_accepted_delay(device):
    tx = pytest.importorskip("tyx")
    if device == "cuda:0" and not tx.cuda.is_available():
        pytest.skip("CUDA hardware required")
    b, yaw, _ = arm()
    dc = b.add_actuator(
        joint=yaw,
        model=ac.DCMotor(kt=0.2, resistance=2, supply_voltage=24),
        controller=ac.PID(1, 0, output=ac.Signal.DUTY),
        command_interface=ac.Delay(1),
    )
    black_box = b.add_actuator(
        joint=yaw,
        model=motor(),
        controller=ac.PID(24, 0, output=ac.Signal.VOLTAGE),
        command_interface=ac.Delay(1),
    )
    m = b.finalize(device=device)
    assert m.actuation.descriptor(dc).input_signal == ac.Signal.DUTY
    assert m.actuation.descriptor(black_box).input_signal == ac.Signal.VOLTAGE
    u = m.control()
    for h in (dc, black_box):
        u.set_position(h, 0.4)
    # Use a common held mechanical boundary to compare the two actuator paths.
    a = m.state()
    packet, samples = m.actuation.evaluate(a, u.freeze(), DT)
    assert packet.feedforward[0] == 0.0
    assert samples[0].command_memory == samples[1].command_memory
    assert samples[0].command_memory[0].q == 0.4
    held = replace(a.snapshot(), actuation=samples)
    packet, (builtin, external) = m.actuation.evaluate(held, u.freeze(), DT)
    assert builtin.outputs["motor_current"] == pytest.approx(external.outputs["motor_current"])
    assert builtin.effort == pytest.approx(external.effort)
    assert packet.feedforward[0] == pytest.approx(1.92)


@dataclass(frozen=True, slots=True)
class PositionServo(ac.ExternalBackend):
    def evaluate(self, inputs, memory, dt):
        return ac.ExternalResult({"torque": inputs["ref"] - inputs["actual"]})


def test_embedded_servo_takes_joint_target_without_duplicate_pid():
    b, yaw, _ = arm()
    b.set_initial_state(yaw.asset, q=(0.1, 0), qd=(0, 0))
    drive = b.add_actuator(
        joint=yaw,
        model=ac.ExternalModel(
            type_id="composite.servo",
            backend=PositionServo(),
            mechanical_port=ac.RotationalPort(boundary="output_shaft"),
            inputs={
                "target_position": ac.InputPort("ref", unit="deg"),
                "position": ac.InputPort("actual", unit="deg"),
            },
            outputs={"torque": ac.Signal.EFFORT},
        ),
    )
    m = b.finalize()
    u = m.control()
    with pytest.raises(ValueError, match="velocity"):
        u.set_position(drive, 0.15, velocity=1.0)
    u.set_position(drive, 0.15)
    packet, (sample,) = m.actuation.evaluate(m.state(), u.freeze(), DT)
    assert packet.feedforward[0] == pytest.approx(2.86478897565)
    assert sample.outputs["torque"] == sample.effort
