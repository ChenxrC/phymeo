"""End-to-end actuator, transmission and accepted-state contracts."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from phymeo import actuation as ac
from phymeo import sim
from phymeo.sim._publication import KnownRejection

ARM = Path(sim.__file__).with_name("arm.urdf")
DT = 0.001


@dataclass(frozen=True, slots=True)
class TestSignal(ac.ActuatorCommand):
    __test__ = False
    value: float = 0.0


@dataclass(frozen=True, slots=True)
class Accumulator(ac.ActuatorModel):
    """A test-only state transition with a custom input and one state variable."""

    def initial_command(self, position, velocity):
        return TestSignal()

    def initial_memory(self):
        return (0.0,)

    def compute(self, command, position, velocity, memory, dt):
        value = memory[0] + command.value * dt
        return ac.ActuatorOutput(value, (value,))


@dataclass(frozen=True, slots=True)
class Quadratic(ac.Transmission):
    def position_jacobian(self, q):
        return q[0] ** 2, (2 * q[0],)


@dataclass(frozen=True, slots=True)
class OffsetSensor(ac.Sensor):
    bias: float

    def initial_memory(self):
        return (0.0,)

    def sample(self, position, velocity, memory, dt):
        return ac.Measurement(position + self.bias, velocity, (memory[0] + dt,))


@dataclass(frozen=True, slots=True)
class TrackingController(ac.Controller):
    output_type = TestSignal

    def initial_command(self, position, velocity):
        return ac.PDCommand(q=position)

    def initial_memory(self):
        return (0.0,)

    def compute(self, command, position, velocity, memory, dt):
        error = command.q - position
        return ac.CommandOutput(TestSignal(error), (memory[0] + error * dt,))


@dataclass(frozen=True, slots=True)
class TestSupply(ac.PowerSupply):
    __test__ = False
    factor: float

    def initial_memory(self):
        return (0.0,)

    def apply(self, command, position, velocity, memory, dt):
        signal = TestSignal(self.factor * command.value)
        return ac.CommandOutput(signal, (memory[0] + signal.value * dt,))


@dataclass(frozen=True, slots=True)
class PositionModel(ac.ActuatorModel):
    def initial_command(self, position, velocity):
        return TestSignal()

    def initial_memory(self):
        return (0.0,)

    def compute(self, command, position, velocity, memory, dt):
        return ac.ActuatorOutput(command.value + position, (memory[0] + position * dt,))


@dataclass(frozen=True, slots=True)
class ReferenceBackend(ac.Backend):
    def validate(self, model):
        if not isinstance(model, PositionModel):
            raise ValueError("unsupported model for test backend")

    def evaluate(self, model, command, position, velocity, memory, dt):
        # Independent evaluation of the same physical model.
        return ac.ActuatorOutput(position + command.value, (memory[0] + dt * position,))


def build(*, joints=None, q=(0.1, 0), qd=(0, 0)):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    h = b.add_urdf(ARM, actuated_joints=joints)
    b.set_initial_state(h, q=q, qd=qd)
    return b, h, b.lookup(h, "joint", "yaw"), b.lookup(h, "joint", "slide")


def composite():
    return ac.Actuator(
        sensor=OffsetSensor(0.5),
        controller=TrackingController(),
        model=PositionModel(),
        transmission=ac.FixedGear(ratio=2),
        limits=ac.EffortLimit(1.5),
        power_supply=TestSupply(0.5),
        backend=ReferenceBackend(),
    )


def test_actuator_registration_returns_distinct_actuators_with_frame_owned_state():
    b, _, yaw, _ = build()
    servo = ac.Actuator(model=Accumulator())
    first = b.add_actuator(servo, joint=yaw, name="first")
    second = b.add_actuator(servo, joint=yaw, name="second")
    direct = b.add_actuator(model=Accumulator(), joint=yaw, name="third")
    model = b.finalize()
    assert all(type(a) is ac.Actuator for a in (servo, first, second, direct))
    assert model.actuators == (first, second, direct)
    assert first is not second and first.model is second.model is servo.model
    assert servo.name is None and servo.world is None and servo.transmission.joints == ()
    assert (first.name, second.name, direct.name) == ("first", "second", "third")

    state, out, control = model.state(), model.state(), model.control()
    with pytest.raises(ValueError, match="does not belong"):
        control.set_actuator(servo, value=99)
    with pytest.raises(ValueError, match="does not belong"):
        state.actuator(servo.bind("first", yaw))
    control.set_actuator(first, value=2)
    control.set_actuator(second, value=-1)
    with sim.solvers.SolverArticulation(model) as solver:
        for actuator in model.actuators:
            actuator.step(state, out, control, dt=DT)
        assert solver.step(state, out, control, dt=DT).status is sim.StepStatus.ACCEPTED
    assert type(out.actuator(first)) is ac.Actuator.State
    assert state.actuator(first).memory == (0.0,)
    assert out.actuator(first).memory == (2 * DT,)
    assert out.actuator(second).memory == (-DT,)
    assert out.actuator(direct).memory == (0.0,)
    assert out.drive_effort[0] == pytest.approx(DT)


def test_reusable_configuration_feedback_path_and_transactional_component_memory(monkeypatch):
    b, _, yaw, slide = build()
    definition = composite()
    first = b.add_actuator(actuator=definition, joint=yaw)
    second = b.add_actuator(actuator=definition, joint=slide)
    assert not definition.transmission.joints
    assert first.transmission.joints == (yaw,) and second.transmission.joints == (slide,)
    model = b.finalize()
    x, y, u = model.state(), model.state(), model.control()
    assert u.freeze().actuator_commands == (ac.PDCommand(0.7), ac.PDCommand(0.5))
    u.set_actuator(first, q=4.7)

    def reject(*args):
        raise KnownRejection("no mechanical step")

    def forbidden(*args):
        pytest.fail("host model called despite custom backend")

    monkeypatch.setattr(PositionModel, "compute", forbidden)
    with sim.solvers.SolverArticulation(model) as solver:
        with monkeypatch.context() as m:
            m.setattr(solver._backend, "advance", reject)
            for actuator in model.actuators:
                actuator.step(x, y, u, dt=DT)
            assert solver.step(x, y, u, dt=DT).status is sim.StepStatus.REJECTED
        assert x.actuation == y.actuation == model.actuation.initial
        for actuator in model.actuators:
            actuator.step(x, y, u, dt=DT)
        assert solver.step(x, y, u, dt=DT).accepted == (True,)
        state = y.actuator(first)
        assert (state.position, state.measured_position) == pytest.approx((0.2, 0.7))
        assert (state.requested_effort, state.effort) == pytest.approx((2.2, 1.5))
        assert state.sensor_memory == (DT,)
        assert state.controller_memory == pytest.approx((4 * DT,))
        assert state.power_memory == pytest.approx((2 * DT,))
        assert state.memory == pytest.approx((0.2 * DT,))
        assert y.actuator(second).controller_memory == (0,)
        assert y.actuator(second).memory == (0,)
        np.testing.assert_allclose(y.drive_effort, (3, 0))
        assert solver.reset().actuation == model.actuation.initial


def test_pd_is_a_controller_and_shorthand_matches_explicit_binding():
    assert isinstance(ac.PD(10), ac.Controller)
    assert not isinstance(ac.PD(10), ac.ActuatorModel)
    b, _, yaw, _ = build()
    motor = b.add_actuator(
        joint=yaw,
        name="servo",
        actuator=ac.Actuator(
            controller=ac.PD(kp=10),
            model=ac.IdealMotor(),
            sensor=ac.Encoder(),
            transmission=ac.FixedGear(ratio=3),
            limits=ac.EffortLimit(max_effort=2),
            power_supply=ac.IdealPowerSupply(),
            backend=ac.Host(),
        ),
    )
    model = b.finalize()
    assert model.fingerprint == geared()[0].fingerprint
    u = model.control()
    u.set_actuator(motor, q=0.6)
    command, _ = model.actuation.evaluate(model.state(), u.freeze(), DT)
    np.testing.assert_allclose(command.feedforward, (6, 0))


def test_composition_validates_interfaces_and_fingerprints_before_stepping():
    def compile_with(spec):
        b, _, yaw, _ = build()
        b.add_actuator(actuator=spec, joint=yaw)
        return b.finalize()

    spec = composite()
    baseline = compile_with(spec)
    assert compile_with(composite()).fingerprint == baseline.fingerprint
    for change in (
        dict(sensor=OffsetSensor(1)),
        dict(power_supply=TestSupply(1)),
        dict(backend=ac.Host()),
        dict(limits=()),
        dict(controller=None),
    ):
        assert compile_with(replace(spec, **change)).fingerprint != baseline.fingerprint
    with pytest.raises(TypeError, match="controller output type"):
        compile_with(replace(spec, controller=ac.PD(1)))
    with pytest.raises(ValueError, match="unsupported model"):
        compile_with(replace(spec, model=ac.IdealMotor()))
    with pytest.raises(TypeError, match="model"):
        ac.Actuator(model=ac.PD(1))
    b, _, yaw, _ = build()
    with pytest.raises(ValueError, match="unbound"):
        b.add_actuator(actuator=spec)
    with pytest.raises(ValueError, match="already specifies"):
        b.add_actuator(actuator=replace(spec, transmission=ac.Direct(yaw)), joint=yaw)


def geared(ratio=3.0, *, position=0.1):
    b, h, yaw, _ = build(q=(position, 0))
    a = b.add_actuator(
        ac.PD(10), transmission=ac.FixedGear(yaw, ratio), effort_limit=2, name="servo"
    )
    return b.finalize(), h, a


def test_gear_applies_actuator_limit_before_projection_and_keeps_user_packet():
    model, _, motor = geared()
    x, y, u = model.state(), model.state(), model.control()
    assert u.freeze().actuator_commands[0].q == pytest.approx(0.3)
    u.set_actuator(motor, q=0.6)
    held = u.freeze()
    with sim.solvers.SolverArticulation(model) as solver:
        for _ in range(2):
            for actuator in model.actuators:
                actuator.step(x, y, u, dt=DT)
            assert solver.step(x, y, u, dt=DT).status is sim.StepStatus.ACCEPTED
            assert y.actuator(motor).position == pytest.approx(3 * x.joint_q[0])
            assert y.actuator(motor).requested_effort == pytest.approx(
                10 * (0.6 - 3 * x.joint_q[0])
            )
            assert y.actuator(motor).effort == 2
            assert solver.observe().actuation == y.snapshot().actuation
            np.testing.assert_allclose(y.drive_effort, (6, 0))
            assert u.freeze() == held
            x, y = y, x
    np.testing.assert_array_equal(held.feedforward, (0, 0))


def test_signed_multijoint_transmission_power_reordered_drives_and_joint_sum_cap():
    b, h, yaw, slide = build(joints=("slide", "yaw"), qd=(0.2, -0.3))
    a = b.add_actuator(ac.Effort(), transmission=ac.FixedTransmission((yaw, slide), (3, -2)))
    other = b.add_actuator(ac.Effort(), joint=yaw)
    b.set_drive(h, kp=0, kd=0, effort_limit=(7, 7))
    model = b.finalize()
    x, y, u = model.state(), model.state(), model.control()
    u.set_actuator(a, effort=2)
    projected, samples = model.actuation.evaluate(x, u.freeze(), DT)
    np.testing.assert_allclose(projected.feedforward, (-4, 6))
    assert samples[0].effort * samples[0].velocity == pytest.approx(
        np.dot(projected.feedforward[::-1], x.joint_qd)
    )
    u.set_actuator(other, effort=4)
    u.set_joint_targets(h, feedforward=(1, 1))
    with sim.solvers.SolverArticulation(model) as solver:
        for actuator in model.actuators:
            actuator.step(x, y, u, dt=DT)
        np.testing.assert_allclose(u.joint_f, (10, -4))
        assert u.joint_f[model.joint_dof(yaw)] == 10
        assert solver.step(x, y, u, dt=DT).accepted == (True,)
    np.testing.assert_allclose(y.drive_effort, (7, -3))
    assert y.actuator(a).effort == 2 and y.actuator(other).effort == 4


def test_rejection_retry_and_reset_are_transactional(monkeypatch):
    b, _, yaw, _ = build()
    drive = b.add_actuator(Accumulator(), joint=yaw)
    model = b.finalize()
    x, y, u = model.state(), model.state(), model.control()
    u.set_actuator(drive, value=2)

    def reject(*args):
        raise KnownRejection("no step")

    with sim.solvers.SolverArticulation(model) as solver:
        with monkeypatch.context() as m:
            m.setattr(solver._backend, "advance", reject)
            for actuator in model.actuators:
                actuator.step(x, y, u, dt=DT)
            assert solver.step(x, y, u, dt=DT).status is sim.StepStatus.REJECTED
        assert x.actuation == y.actuation == solver.observe().actuation == model.actuation.initial
        for actuator in model.actuators:
            actuator.step(x, y, u, dt=DT)
        assert solver.step(x, y, u, dt=DT).accepted == (True,)
        assert y.actuator(drive).memory == (2 * DT,)
        np.testing.assert_allclose(y.drive_effort, (2 * DT, 0))
        history = y.snapshot()
        for actuator in model.actuators:
            actuator.step(y, x, u, dt=DT)
        assert solver.step(y, x, u, dt=DT).accepted == (True,)
        assert x.actuator(drive).memory == (4 * DT,)
        assert history.actuation == y.actuation
        assert solver.reset().actuation == model.actuation.initial


def test_custom_transmission_recomputes_its_jacobian_from_the_input_frame():
    b, _, yaw, _ = build(qd=(0.2, 0))
    drive = b.add_actuator(ac.Effort(), transmission=Quadratic((yaw,)))
    model = b.finalize()
    x, y, u = model.state(), model.state(), model.control()
    u.set_actuator(drive, effort=3)
    with sim.solvers.SolverArticulation(model) as solver:
        for _ in range(2):
            for actuator in model.actuators:
                actuator.step(x, y, u, dt=DT)
            assert solver.step(x, y, u, dt=DT).accepted == (True,)
            sample = y.actuator(drive)
            assert sample.position == pytest.approx(x.joint_q[0] ** 2)
            assert sample.velocity == pytest.approx(2 * x.joint_q[0] * x.joint_qd[0])
            assert y.drive_effort[0] == pytest.approx(6 * x.joint_q[0])
            x, y = y, x
        # The motor is idle for this frame. Hold its port effort of 3 but
        # use the new derivative 2*q to project it to the joint.
        assert solver.step(x, y, u, dt=DT).accepted == (True,)
        assert y.actuator(drive) == x.actuator(drive)
        assert y.drive_effort[0] == pytest.approx(6 * x.joint_q[0])
        assert y.drive_effort[0] != pytest.approx(x.drive_effort[0])


def test_selected_worlds_isolate_memory_controls_and_readback():
    b = sim.ModelBuilder(world_keys=(9, 2), gravity=(0, 0, 0))
    actuators = {}
    for key in (9, 2):
        arm = b.add_urdf(ARM, name="robot", world=key)
        actuators[key] = b.add_actuator(
            Accumulator(), joint=b.lookup(arm, "joint", "yaw"), name="m"
        )
    a, c = actuators.values()
    with pytest.raises(ValueError, match="cross worlds"):
        ac.FixedTransmission((a.transmission.joints[0], c.transmission.joints[0]), (1, -1))
    model = b.finalize()
    x, y, u = model.state(), model.state(), model.control()
    u.set_actuator(a, value=1)
    u.set_actuator(c, value=2)
    with sim.SolverHostWorlds(model) as solver:
        c.step(x, y, u, dt=DT)
        solver.step_worlds(x, y, u, DT, worlds=(2,))
        assert y.actuator(a).memory[0] == 0
        assert y.actuator(c).memory[0] == 2 * DT
        assert y.read(fields=("actuation",), worlds=(2,)).actuation == (y.actuator(c),)
        assert y.read(fields=("actuation",)).fields == ("actuation",)
        assert y.read(fields=("joint_q",)).actuation is None
        u.clear(worlds=(2,))
        assert tuple(v.value for v in u.freeze().actuator_commands) == (1, 0)
        a.step(y, x, u, dt=DT)
        solver.step_worlds(y, x, u, DT, worlds=(9,))
        assert x.actuator(a).memory[0] == DT and x.actuator(c) == y.actuator(c)
        assert solver.reset().actuation == model.actuation.initial


def test_projected_multibody_preserves_actuation_and_scene_fingerprints():
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_urdf(ARM)
    builder.configure_multibody(timestep=DT)
    passive = builder.finalize()
    motor = builder.add_actuator(Accumulator(), joint=builder.lookup(arm, "joint", "yaw"))
    model = builder.finalize()
    assert model.actuators == (motor,)
    assert model.fingerprint != passive.fingerprint
    assert model.fingerprint == builder.finalize().fingerprint
    builder.configure_multibody(timestep=2 * DT)
    assert model.fingerprint != builder.finalize().fingerprint


@pytest.mark.tyx
def test_replicated_actuation_commit_and_partial_reset_with_array_clock():
    pytest.importorskip("tyx")
    prototype = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = prototype.add_urdf(ARM)
    prototype.configure_multibody(timestep=DT)
    prototype.add_actuator(Accumulator(), joint=prototype.lookup(arm, "joint", "yaw"))
    builder = sim.ModelBuilder(gravity=prototype.gravity)
    worlds = builder.replicate(prototype, copy_count=32)
    model = builder.finalize()
    assert tuple(m.world for m in model.actuators) == worlds
    first, last = model.actuators[0], model.actuators[-1]
    control = model.control()
    control.set_actuator(first, value=1)
    control.set_actuator(last, value=2)
    a, out = model.state(), model.state()
    with sim.solvers.SolverPhyCore(model) as solver:
        for drive in model.actuators:
            drive.step(a, out, control, dt=DT)
        samples = out.actuation
        assert solver.step(a, out, control, dt=DT).status is sim.StepStatus.ACCEPTED
        assert out.actuation == samples
        for drive in model.actuators:
            drive.step(out, a, control, dt=DT)
        assert solver.step(out, a, control, dt=DT).status is sim.StepStatus.ACCEPTED
        assert a.actuator(first).memory == (2 * DT,)
        assert a.actuator(last).memory == (4 * DT,)
        reset = solver.reset(worlds=[first.world])
        assert reset.actuator(first).memory == (0.0,)
        assert reset.actuator(last) == a.actuator(last)
        result = model.state()
        for drive in model.actuators:
            drive.step(reset, result, control, dt=DT)
        assert solver.step(reset, result, control, dt=DT).status is sim.StepStatus.ACCEPTED
        assert (result.stamps[0].tick, result.stamps[-1].tick) == (1, 3)
        assert result.actuator(first).memory == (DT,)
        assert result.actuator(last).memory == (6 * DT,)


def test_binding_validation_fingerprints_and_command_ownership():
    m, _, motor = geared()
    same, _, foreign = geared()
    assert m.fingerprint == same.fingerprint != geared(2)[0].fingerprint
    u = m.control()
    initial = u.freeze()
    for a, inputs in [(foreign, {"q": 1}), (motor, {"voltage": 1}), (motor, {"q": np.nan})]:
        with pytest.raises(ValueError):
            u.set_actuator(a, **inputs)
    assert u.freeze() == initial
    with pytest.raises(ValueError):
        m.state().actuator(foreign)
    with pytest.raises(ValueError):
        m.actuation.evaluate(same.state(), initial, DT)
    b, h, yaw, slide = build(joints=("yaw",))
    with pytest.raises(ValueError):
        ac.FixedGear(yaw, 0)
    with pytest.raises(ValueError):
        ac.FixedTransmission((yaw, yaw), (1, -1))
    b.add_actuator(ac.Effort(), joint=slide)
    with pytest.raises(ValueError, match="drive channel"):
        b.finalize()
    b, h, yaw, _ = build()
    b.set_drive(h, kp=10, kd=0, effort_limit=7)
    b.add_actuator(ac.Effort(), joint=yaw, name="m")
    with pytest.raises(ValueError, match="duplicate actuator"):
        b.add_actuator(ac.Effort(), joint=yaw, name="m")
    with pytest.raises(ValueError, match="legacy"):
        b.finalize()


def test_cloth_checkpoint_restores_actuator_memory_and_replays():
    from phymeo.experiments.convex_tool_transfer import LIMITS, H, build_tool_transfer

    case = build_tool_transfer()
    binding = sim.ClothCoupling(
        case.program,
        case.initial,
        effort_limits={"arm": LIMITS},
        actuators={("arm", 1): Accumulator()},
    )
    model = binding.model
    (motor,) = model.actuators
    x, y, u = model.state(), model.state(), model.control()
    u.set_actuator(motor, value=0.25)
    with sim.CoupledClothSolver(binding) as solver:
        for actuator in model.actuators:
            actuator.step(x, y, u, dt=H)
        assert solver.step(x, y, u, H).accepted == (True,)
        assert y.actuator(motor).memory[0] == pytest.approx(0.25 * H)
        saved = solver.checkpoint()
        for actuator in model.actuators:
            actuator.step(y, x, u, dt=H)
        assert solver.step(y, x, u, H).accepted == (True,)
        restored = solver.restore(saved)
        assert restored.actuation == y.actuation
        y = model.state()
        for actuator in model.actuators:
            actuator.step(restored, y, u, dt=H)
        assert solver.step(restored, y, u, H).accepted == (True,)
        assert y.actuation == x.actuation
        np.testing.assert_array_equal(y.joint_q, x.joint_q)


def test_resident_execution_rejects_unlowered_actuators_before_dispatch():
    from phymeo.sim._device_tyx import DeviceTyx

    model, _, _ = geared()
    with pytest.raises(ValueError, match="E_ACTUATION"):
        DeviceTyx(model, mode="interpret", joint_limits="metadata_only")


def test_floating_root_uses_distinct_position_velocity_and_drive_offsets():
    b = sim.ModelBuilder()
    h = b.add_floating_urdf(
        Path(__file__).resolve().parents[1] / "reference_newton" / "robot" / "arm.urdf",
        actuated_joints=("slide",),
        initial_q=[1, 2, 3, 0, 0, 0, 1, 0.1, 0.02],
        initial_qd=[0.1, 0, 0, 0, 0, 0.2, 0.01, -0.02],
    )
    drive = b.add_actuator(ac.Effort(), joint=b.lookup(h, "joint", "slide"))
    model = b.finalize()
    x, y, u = model.state(), model.state(), model.control()
    u.set_actuator(drive, effort=0.5)
    with sim.solvers.SolverArticulation(model, adapter="host_floating") as solver:
        for actuator in model.actuators:
            actuator.step(x, y, u, dt=DT)
        assert model.joint_dof(drive.transmission.joints[0]) == 7
        np.testing.assert_array_equal(u.joint_f, [0] * 7 + [0.5])
        assert solver.step(x, y, u, dt=DT).accepted == (True,)
    assert y.actuator(drive).position == 0.02
    assert y.actuator(drive).velocity == -0.02
    np.testing.assert_array_equal(y.drive_effort, [0] * 7 + [0.5])


@pytest.mark.tyx
@pytest.mark.parametrize("backend", [
    "SolverPhyCore", "SolverXPBD", pytest.param("SolverMuJoCo", marks=pytest.mark.mujoco_reference),
])
def test_synchronous_solvers_receive_the_same_drive_command(backend, tmp_path):
    pytest.importorskip("tyx")
    from tyx.compat import warp as wp

    options = {}
    if backend == "SolverMuJoCo":
        pytest.importorskip("mujoco")
        options = dict(mode="interpret", timestep=DT, cache_root=tmp_path)
    else:
        pytest.importorskip("llvmlite")
    model, _, motor = geared(position=0.125)
    x, y, u = model.state(), model.state(), model.control()
    u.set_actuator(motor, q=0.6)
    with wp.use_cpu_mode("cpu_llvm"):
        with getattr(sim.solvers, backend)(model, **options) as solver:
            for actuator in model.actuators:
                actuator.step(x, y, u, dt=DT)
            receipt = solver.step(x, y, u, dt=DT)
            assert receipt.status is sim.StepStatus.ACCEPTED, receipt.reason
            np.testing.assert_allclose(y.drive_effort, (6, 0))
            assert y.actuator(motor).effort == 2
