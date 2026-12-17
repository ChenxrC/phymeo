"""A multiport registration is one transaction, even with mixed load paths."""

import runpy
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from phymeo import actuation as ac
from phymeo import sim
from phymeo.sim._publication import KnownRejection

DT = 0.001
ARM = Path(sim.__file__).with_name("arm.urdf")


def arm():
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    asset = b.add_urdf(ARM)
    return b, b.lookup(asset, "joint", "yaw"), b.lookup(asset, "joint", "slide")


def ram(b, asset):
    a = b.add_site(body=b.lookup(asset, "link", "base"), name="a", position=(0.25, -0.80, 0.125))
    c = b.add_site(body=b.lookup(asset, "link", "boom"), name="b", position=(0.40, 0, 0))
    return ac.PointToPoint(a, c, zero_length=0.5)


@dataclass(frozen=True, slots=True)
class SharedSupply(ac.ExternalBackend):
    def initial_memory(self):
        return (1.0,)

    def evaluate(self, inputs, memory, dt):
        level = memory[0] + dt * (inputs["valve"] + inputs["rpm"])
        return ac.ExternalResult(
            {"F": -5 * memory[0], "T": inputs["turn"] * memory[0], "p": level}, (level,)
        )


def drive(**options):
    return ac.ExternalModel(
        **(
            dict(
                type_id="machine.shared_supply",
                backend=SharedSupply(),
                mechanical_ports={"lift": ac.TranslationalPort(), "swing": ac.RotationalPort()},
                inputs={
                    "lift_valve": ac.InputPort("valve", "1", default=0.5),
                    "turn_valve": ac.InputPort("turn", "1"),
                    "lift.position": ac.InputPort("cylinder.x", "mm", sign=-1),
                    "lift.velocity": ac.InputPort("cylinder.v"),
                    "swing.position": ac.InputPort("shaft.angle", "deg"),
                    "swing.velocity": ac.InputPort("rpm", "rpm"),
                },
                outputs={
                    "lift.force": ac.OutputPort("F", "N", sign=-1),
                    "swing.torque": ac.OutputPort("T"),
                    "supply": ac.OutputPort("p", "bar", signal=ac.Signal.PRESSURE),
                },
            )
            | options
        )
    )


def test_replicate_rebinds_named_joints_and_sites_per_world():
    template, yaw, _ = arm()
    template.add_actuator(
        model=drive(), timestep=DT, name="pump",
        transmissions={"swing": ac.FixedGear(yaw, ratio=2), "lift": ram(template, yaw.asset)},
    )
    builder = sim.ModelBuilder(gravity=template.gravity)
    worlds = builder.replicate(template, copy_count=2)
    worlds += builder.replicate(template, copy_count=1)
    model = builder.finalize()
    assert len(model.sites) == 6
    assert [site.index for site in model.sites] == list(range(6))
    a, out, control = model.state(), model.state(), model.control()
    for i, (motor, world) in enumerate(zip(model.actuators, worlds, strict=True)):
        assert motor.timestep == DT and motor.world == world
        assert motor.transmissions["swing"].joints[0].world_key == world
        assert motor.transmissions["lift"].sites == model.sites[2*i:2*i+2]
        assert all(site.body.world_key == world for site in motor.transmissions["lift"].sites)
        control.set_actuator(motor, turn_valve=0.1*(i+1))
    for motor in model.actuators:
        motor.step(a, out, control, dt=DT)
    np.testing.assert_allclose(
        [out.actuator(motor).ports["swing"].effort for motor in model.actuators],
        [0.1, 0.2, 0.3],
    )


@pytest.mark.parametrize("internal_steps", [1, 8])
def test_shared_engine_owns_internal_integration_and_jacobi_freezes_both_ports(internal_steps):
    from phymeo import coupling

    calls = []
    microstep = 0.00005

    class Pump(SharedSupply):
        capabilities = ac.Capabilities(substepping=True)

        def evaluate(self, inputs, memory, dt):
            calls.append(dt)
            assert dt == internal_steps * microstep
            for _ in range(internal_steps):
                result = super().evaluate(inputs, memory, microstep)
                memory = result.memory
            return result

    b, yaw, _ = arm()
    binding = {"swing": ac.FixedGear(yaw, ratio=2), "lift": ram(b, yaw.asset)}
    h = b.add_actuator(
        model=drive(backend=Pump(), fixed_dt=microstep * internal_steps), transmissions=binding
    )
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(h, turn_valve=0.25)
    seen = []

    def exchange(samples, control):
        seen.append((samples[h], control.joint_f.copy(), control.site_f.copy()))

    with sim.solvers.SolverArticulation(m, timestep=0.0004) as mechanics:
        solver = sim.solvers.SolverCoupled(
            mechanics, [h], method=coupling.Jacobi(exchange=exchange)
        )
        result = solver.step(a, out, u)
        assert result.status is sim.StepStatus.ACCEPTED
        assert result.diagnostics["coupling"]["substeps"] == (8 // internal_steps,)
        assert len(calls) == 8 // internal_steps
        assert sum(calls) == pytest.approx(0.0004)
        assert seen[0][0] == a.actuator(h)
        assert not seen[0][1].any() and not seen[0][2].any()
        assert out.actuator(h).time == pytest.approx(0.0004)
        assert out.actuator(h).memory == pytest.approx((1.0002,))
        assert not out.joint_qd.any()
        assert solver.step(out, a, u).status is sim.StepStatus.ACCEPTED
        sample, joint, site = seen[1]
        assert sample == out.actuator(h)
        assert joint[0] == pytest.approx(2 * sample.ports["swing"].effort)
        assert site[0] == pytest.approx(0.24 * sample.ports["lift"].effort)
        assert a.drive_effort[0] == pytest.approx(joint[0])


def test_mixed_site_and_joint_port_step_together(monkeypatch):
    b, yaw, _ = arm()
    b.set_initial_state(yaw.asset, q=(0, 0), qd=(1, 0))
    binding = {"swing": ac.FixedGear(yaw, ratio=-2), "lift": ram(b, yaw.asset)}
    model = drive()
    calls = []

    def observe(self, inputs, memory, dt):
        calls.append(dict(inputs))
        return evaluate(self, inputs, memory, dt)

    evaluate = SharedSupply.evaluate
    monkeypatch.setattr(SharedSupply, "evaluate", observe)
    h = b.add_actuator(model=model, transmissions=binding)
    binding.clear()
    assert h.transmission is None and len(h.transmissions) == 2
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    assert m.actuators == (h,)
    with pytest.raises(ValueError, match="set_actuator"):
        u.set_position(h, 0)
    with pytest.raises(ValueError, match="unsupported"):
        u.set_actuator(h, **{"lift.position": 3})
    u.set_actuator(h, turn_valve=0.75)
    with sim.solvers.SolverArticulation(m) as solver:
        h.step(a, out, u, dt=DT)
        assert len(calls) == 1
        assert calls[0] == pytest.approx(
            {
                "valve": 0.5,
                "turn": 0.75,
                "cylinder.x": 0.0,
                "cylinder.v": 0.24,
                "shaft.angle": 0.0,
                "rpm": -60 / np.pi,
            }
        )
        sample = out.actuator(h)
        assert a.actuator(h).memory == (1.0,)
        assert sample.memory == pytest.approx((1 + DT * (0.5 - 60 / np.pi),))
        assert sample.outputs == pytest.approx({"supply": sample.memory[0] * 1e5})
        assert sample.effort is None and sample.position is None
        assert sample.ports["swing"].effort == 0.75
        assert sample.ports["swing"].velocity == -2
        assert sample.ports["lift"].effort == 5
        np.testing.assert_allclose(sample.ports["lift"].line.forces, [[-4, -3, 0], [4, 3, 0]])
        with pytest.raises(TypeError):
            sample.ports["lift"] = None
        np.testing.assert_allclose(u.joint_f, [-1.5, 0])
        np.testing.assert_allclose(u.site_f, [1.2, 0])
        u.joint_f[0] = 0.25
        u.site_f[0] = 0.0
        assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        assert out.drive_effort[0] == 0.25 and out.actuator(h) == sample
        assert len(calls) == 1
        h.step(out, a, u, dt=DT)
        assert calls[-1]["cylinder.x"] == pytest.approx(
            -1000 * a.actuator(h).ports["lift"].position
        )
        assert calls[-1]["shaft.angle"] == pytest.approx(np.degrees(-2 * out.joint_q[0]))
        assert a.actuator(h).ports["lift"].effort == 5 * sample.memory[0]


def test_independent_multiport_resamples_motion_and_projects_at_predicted_pose():
    b, yaw, _ = arm()
    h = b.add_actuator(
        model=drive(),
        transmissions={"swing": ac.FixedGear(yaw, ratio=-2), "lift": ram(b, yaw.asset)},
    )
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(h, turn_valve=0.75)
    predicted = a.snapshot()
    x, y = h.state(a), h.state()
    h.step(predicted, u, x, y, dt=DT)
    first = y.actuator(h)
    np.testing.assert_allclose(u.site_f, [1.2, 0])
    predicted.joint_q[0] = 0.2
    predicted.joint_qd[0] = 1.0
    h.step(predicted, u, x, y, dt=DT)
    assert y.time == first.time == DT
    assert y.ports["swing"].position == pytest.approx(-0.4)
    assert y.ports["swing"].velocity == -2
    assert y.ports["lift"].line != first.ports["lift"].line
    assert y.memory == pytest.approx((1 + DT * (0.5 - 60 / np.pi),))
    # Unit yaw rate makes generalized load equal to the port's instantaneous power.
    assert u.site_f[0] == pytest.approx(y.ports["lift"].velocity * y.ports["lift"].effort)
    assert u.joint_f[0] == pytest.approx(-1.5)
    h.step(predicted, u, y, x, dt=DT)
    assert x.time == 2 * DT
    assert x.ports["lift"].effort == pytest.approx(5 * y.memory[0])
    assert x.ports["swing"].effort == pytest.approx(0.75 * y.memory[0])
    with sim.solvers.SolverArticulation(m) as solver:
        assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        assert out.actuator(h) == x.actuator(h)


def test_prediction_does_not_reorient_unrelated_held_site_force():
    b, yaw, _ = arm()
    cylinder = b.add_actuator(model=ac.IdealMotor(), transmission=ram(b, yaw.asset))
    motor = b.add_actuator(model=ac.IdealMotor(), joint=yaw)
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(cylinder, effort=5)
    with sim.solvers.SolverArticulation(m) as solver:
        cylinder.step(a, out, u, dt=DT)
        assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        motor.step(out, a, u, dt=DT)
        expected = u.site_f.copy()
        u.clear_actuation()
        predicted = out.snapshot()
        predicted.joint_q[0] += 0.4
        motor.step(predicted, u, motor.state(out), motor.state(), dt=DT)
        np.testing.assert_allclose(u.site_f, expected)
        assert solver.step(out, a, u, dt=DT).status is sim.StepStatus.ACCEPTED
        assert a.actuator(cylinder).time == DT


def test_multirate_shared_model_replaces_both_loads_and_holds_port_efforts(monkeypatch):
    b, yaw, _ = arm()
    b.set_initial_state(yaw.asset, q=(0, 0), qd=(1, 0))
    h = b.add_actuator(
        model=drive(fixed_dt=DT / 4),
        transmissions={"swing": ac.Direct(yaw), "lift": ram(b, yaw.asset)},
    )
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(h, turn_valve=0.25)
    with sim.solvers.SolverArticulation(m) as solver:
        h.step(a, out, u, dt=DT / 4)
        first = out.actuator(h)
        u.joint_f[0] = 42
        with pytest.raises(ValueError, match="requires dt"):
            h.step(a, out, u, dt=DT)
        assert out.actuator(h) == first and u.joint_f[0] == 42
        u.set_actuator(h, turn_valve=0.5)
        h.step(a, out, u, dt=DT / 4)
        trial = out.actuator(h)
        assert trial.time == DT / 2
        assert trial.memory[0] == pytest.approx(1 + (0.5 + 30 / np.pi) * DT / 2)
        np.testing.assert_allclose(u.joint_f, [0.5 * first.memory[0], 0])
        np.testing.assert_allclose(u.site_f, [1.2 * first.memory[0], 0])
        assert solver.step(a, out, u, dt=DT).accepted == (True,)

        def forbidden(*args):
            pytest.fail("holding a port must not advance its external model")

        monkeypatch.setattr(SharedSupply, "evaluate", forbidden)
        assert solver.step(out, a, u, dt=DT).accepted == (True,)
        held = a.actuator(h)
        assert held.time == trial.time and held.memory == trial.memory
        assert held.ports["lift"].effort == trial.ports["lift"].effort
        assert held.ports["lift"].line != trial.ports["lift"].line
        assert a.drive_effort[0] == pytest.approx(trial.ports["swing"].effort)


def test_reject_and_retry_preserve_shared_memory_and_delay(monkeypatch):
    b, yaw, slide = arm()
    h = b.add_actuator(
        model=drive(),
        transmissions={"swing": ac.Direct(yaw), "lift": ac.Direct(slide)},
        command_interface=ac.Delay(1),
    )
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(h, turn_valve=0.75)

    def reject(*args):
        raise KnownRejection("retry")

    with sim.solvers.SolverArticulation(m) as solver:
        h.step(a, out, u, dt=DT / 4)
        first = out.actuator(h)
        assert first.ports["swing"].effort == 0
        h.step(a, out, u, dt=DT / 2)
        trial = out.actuator(h)
        assert trial.ports["swing"].effort == 0.75 * first.memory[0]
        assert trial.time == DT * 0.75
        with monkeypatch.context() as mock:
            mock.setattr(solver._backend, "advance", reject)
            assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.REJECTED
        assert out.actuator(h) == a.actuator(h) == m.actuation.initial[0]
        h.step(a, out, u, dt=DT / 4)
        assert out.actuator(h) == first
        h.step(a, out, u, dt=DT / 2)
        assert out.actuator(h) == trial
        assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        h.step(out, a, u, dt=DT)
        assert a.actuator(h).ports["swing"].effort == 0.75 * trial.memory[0]


@dataclass(frozen=True, slots=True)
class ParallelMotors(ac.ActuatorModel):
    descriptor = ac.ModelDescriptor(
        type_id="test.parallel",
        mechanical_ports={"a": ac.RotationalPort(), "b": ac.RotationalPort()},
        inputs={},
        outputs={"a.effort": ac.Signal.EFFORT, "b.effort": ac.Signal.EFFORT},
    )

    def initial_command(self, position, velocity):
        return ac.PortCommand(())

    def compute(self, command, position, velocity, memory, dt):
        assert position == pytest.approx({"a": 0.2, "b": -0.1})
        assert velocity == pytest.approx({"a": 0.4, "b": -0.2})
        with pytest.raises(TypeError):
            velocity["b"] = 0.0
        return ac.ActuatorOutput({"a": 2.0, "b": 1.0})


def test_host_model_shared_dof_virtual_work_and_fingerprint():
    def build(reverse, ratio):
        b, yaw, _ = arm()
        b.set_initial_state(yaw.asset, q=(0.1, 0), qd=(0.2, 0))
        bindings = {"a": ac.FixedGear(yaw, ratio=ratio), "b": ac.FixedGear(yaw, ratio=-1)}
        if reverse:
            bindings = dict(reversed(bindings.items()))
        h = b.add_actuator(ac.Actuator(model=ParallelMotors(), transmissions=bindings))
        return b.finalize(), h

    m, h = build(True, 2)
    assert m.fingerprint == build(False, 2)[0].fingerprint
    assert m.fingerprint != build(False, 1)[0].fingerprint
    a, out, u = m.state(), m.state(), m.control()
    h.step(a, out, u, dt=DT)
    assert u.joint_f[0] == 3
    ports = out.actuator(h).ports
    assert np.dot(u.joint_f, a.joint_qd) == pytest.approx(
        sum(p.effort * p.velocity for p in ports.values())
    )


@pytest.mark.parametrize("bad", [None, float("nan")])
def test_external_partial_result_is_never_staged(bad):
    class Broken(SharedSupply):
        def evaluate(self, inputs, memory, dt):
            outputs = {"F": 5, "p": 1}
            if bad is not None:
                outputs["T"] = bad
            return ac.ExternalResult(outputs, (2.0,))

    b, yaw, slide = arm()
    h = b.add_actuator(
        drive(backend=Broken()), transmissions={"lift": ac.Direct(slide), "swing": ac.Direct(yaw)}
    )
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    with pytest.raises(ValueError):
        h.step(a, out, u, dt=DT)
    assert out.actuator(h) == a.actuator(h)
    with pytest.raises(RuntimeError):
        _ = u.joint_f


def test_bad_declarations_fail_before_execution():
    spec = drive()
    desc = spec.descriptor
    with pytest.raises(ValueError, match="lift"):
        replace(desc, outputs={"swing.effort": ac.Signal.EFFORT})
    with pytest.raises(ValueError, match="swing"):
        replace(desc, outputs={**desc.outputs, "swing.effort": ac.Signal.EFFORT})
    with pytest.raises(ValueError, match="unknown mechanical"):
        replace(desc, inputs={"ghost.velocity": ac.Signal.VELOCITY})
    with pytest.raises(ValueError, match="named mechanical"):
        replace(desc, inputs={"velocity": ac.Signal.VELOCITY})
    with pytest.raises(ValueError, match="lift.position"):
        replace(desc, inputs={"lift.position": ac.InputPort("x", "rad")})
    with pytest.raises(ValueError, match="rotational"):
        replace(desc, outputs={"lift.torque": ac.Signal.EFFORT})
    with pytest.raises(ValueError, match="not both"):
        replace(desc, mechanical_port=ac.RotationalPort())
    b, yaw, slide = arm()
    good = {"swing": ac.Direct(yaw), "lift": ac.Direct(slide)}
    with pytest.raises(ValueError, match="missing.*lift"):
        b.add_actuator(spec, transmissions={"swing": ac.Direct(yaw)})
    with pytest.raises(ValueError, match="unknown.*spare"):
        b.add_actuator(spec, transmissions={**good, "spare": ac.Direct(slide)})
    with pytest.raises(ValueError, match="omit joint"):
        b.add_actuator(spec, joint=yaw, transmissions=good)
    with pytest.raises(ValueError, match="transmissions"):
        b.add_actuator(spec, transmission=ac.Direct(yaw), transmissions=good)
    with pytest.raises(ValueError, match="control"):
        b.add_actuator(spec, controller=ac.PD(1), transmissions=good)
    with pytest.raises(ValueError, match="unbound"):
        b.add_actuator(spec, transmissions={**good, "lift": ac.Direct()})
    b.add_actuator(spec, transmissions={"lift": ac.Direct(yaw), "swing": ac.Direct(slide)})
    with pytest.raises(ValueError, match="lift.*prismatic"):
        b.finalize()


def test_one_multiport_actuator_cannot_span_worlds():
    b = sim.ModelBuilder(world_keys=(4, 9))
    a, c = (b.add_urdf(ARM, world=w) for w in (4, 9))
    with pytest.raises(ValueError, match="cross worlds"):
        b.add_actuator(
            drive(),
            transmissions={
                "swing": ac.Direct(b.lookup(a, "joint", "yaw")),
                "lift": ac.Direct(b.lookup(c, "joint", "slide")),
            },
        )


@pytest.mark.tyx
def test_four_ports_share_one_model_and_keep_independent_world_histories():
    pytest.importorskip("tyx")

    class Manifold(ac.ExternalBackend):
        def initial_memory(self):
            return (0.0,)

        def evaluate(self, inputs, memory, dt):
            level = memory[0] + inputs["valve"]
            return ac.ExternalResult(
                {"arm.f": level, "boom.f": 2 * level, "bucket.f": -level, "swing.t": level},
                (level,),
            )

    spec = ac.ExternalModel(
        type_id="machine.manifold",
        backend=Manifold(),
        mechanical_ports={
            "boom": ac.TranslationalPort(),
            "arm": ac.TranslationalPort(),
            "bucket": ac.TranslationalPort(),
            "swing": ac.RotationalPort(),
        },
        inputs={"valve": ac.InputPort("valve", "1")},
        outputs={
            "arm.force": ac.OutputPort("arm.f"),
            "boom.force": ac.OutputPort("boom.f"),
            "bucket.force": ac.OutputPort("bucket.f"),
            "swing.torque": ac.OutputPort("swing.t"),
        },
    )
    b = sim.ModelBuilder(gravity=(0, 0, 0), world_keys=(4, 9))
    drives = []
    for w in (4, 9):
        asset = b.add_urdf(ARM, name="arm", world=w)
        path = ram(b, asset)
        drives.append(
            b.add_actuator(
                spec,
                name="manifold",
                transmissions={
                    "arm": ac.Direct(b.lookup(asset, "joint", "slide")),
                    "boom": path,
                    "bucket": ac.Tendon(path.sites),
                    "swing": ac.FixedGear(b.lookup(asset, "joint", "yaw"), ratio=2),
                },
            )
        )
    m = b.finalize()
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(drives[0], valve=0.75)
    u.set_actuator(drives[1], valve=0.5)
    with sim.solvers.SolverPhyCore(m, timestep=DT, use_mujoco_tyx=True) as solver:
        for drive in drives:
            drive.step(a, out, u, dt=DT)
        np.testing.assert_allclose(u.joint_f, [1.5, 0.75, 1, 0.5])
        np.testing.assert_allclose(u.site_f, [0.36, 0, 0.24, 0])
        assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        first, second = (out.actuator(d) for d in drives)
        assert first.memory == (0.75,) and second.memory == (0.5,)
        state = solver.reset(worlds=[9])
        assert state.actuator(drives[0]) == first
        assert state.actuator(drives[1]).memory == (0.0,)
        assert first.ports["bucket"].requested_effort == -0.75
        assert first.ports["bucket"].effort == 0.0
        assert first.ports["boom"].effort == 1.5
        assert first.ports["arm"].effort == first.ports["swing"].effort == 0.75


def test_openmodelica_restartable_co_simulation(tmp_path, monkeypatch):
    """Optional end-to-end test. Compile only the trusted source in this repository."""
    fmpy = pytest.importorskip("fmpy")
    omc = shutil.which("omc")
    if not omc:
        pytest.skip("OpenModelica compiler unavailable")
    examples = Path(__file__).resolve().parents[2] / "examples" / "newton_style"
    for filename in ("SharedHydraulicDrive.mo", "export_shared_drive.mos"):
        shutil.copy(examples / filename, tmp_path)
    result = subprocess.run(
        [omc, "export_shared_drive.mos"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=180,
        check=True,
    )
    artifact = tmp_path / "SharedHydraulicDrive.fmu"
    assert artifact.is_file(), result.stdout + result.stderr
    with pytest.raises(ValueError, match="continuous states"):
        ac.FMI.restartable(artifact, state={})
    with pytest.raises(ValueError, match="parameter"):
        ac.FMI.restartable(artifact, state={"pressure": "unknown"})
    build = runpy.run_path(str(examples / "multiport_actuator.py"))["build"]
    m, h = build(artifact)
    # The same FMU also runs independently, with no actuator or mechanical binding.
    standalone = sim.solvers.SolverExternal(h.model.backend, timestep=DT / 2)
    commands = standalone.control()
    commands.update(liftValve=0.6, turnValve=0.4)
    sample = standalone.state()
    step = standalone.step(standalone.state(), sample, commands, dt=DT)
    assert step.status is sim.StepStatus.ACCEPTED
    assert step.progress[0].completed_substeps == 2
    assert sample.outputs["pressure"] > 1e6
    cs = fmpy.read_model_description(str(artifact)).coSimulation
    assert h.capabilities == ac.Capabilities(
        variable_dt=cs.canHandleVariableCommunicationStepSize,
        substepping=True,
        trial_step=True,
        rollback=True,
        reset=True,
    )
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(h, lift_valve=0.6, swing_valve=0.4)

    def reject(*args):
        raise KnownRejection("retry FMU")

    with sim.solvers.SolverArticulation(m) as solver:
        h.step(a, out, u, dt=DT / 2)
        mid = out.actuator(h)
        assert mid.time == mid.memory[0] == DT / 2
        h.step(a, out, u, dt=DT / 2)
        candidate = out.actuator(h)
        assert candidate.time == candidate.memory[0] == DT
        assert candidate.outputs["pump_pressure"] > mid.outputs["pump_pressure"]
        pressure = candidate.outputs["pump_pressure"]
        assert pressure > 1e6
        assert candidate.ports["lift"].effort == pytest.approx(0.6 * 5e-6 * pressure)
        assert candidate.ports["swing"].effort == pytest.approx(0.4 * 1e-6 * pressure)
        with monkeypatch.context() as mock:
            mock.setattr(solver._backend, "advance", reject)
            assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.REJECTED
        assert a.actuator(h).memory == out.actuator(h).memory == (0.0, 1e6)
        h.step(a, out, u, dt=DT / 2)
        h.step(a, out, u, dt=DT / 2)
        assert out.actuator(h) == candidate
        assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        h.step(out, a, u, dt=DT)
        assert a.actuator(h).memory[0] == 2 * DT
        assert a.actuator(h).outputs["pump_pressure"] > pressure
        assert solver.step(out, a, u, dt=DT).status is sim.StepStatus.ACCEPTED
        start, end = h.state(a), h.state()
        predicted = a.snapshot()
        h.step(predicted, u, start, end, dt=DT)
        sample = end.actuator(h)
        h.step(predicted, u, start, end, dt=DT)
        assert end.actuator(h) == sample
        assert end.time == end.memory[0] == 3 * DT
        assert start.memory == a.actuator(h).memory
        assert solver.step(a, out, u, dt=DT).status is sim.StepStatus.ACCEPTED
        assert out.actuator(h) == sample
        assert solver.reset().actuator(h).memory == (0.0, 1e6)
    # Run the same FMU as one coupled participant, not once per mechanical port.
    from phymeo import coupling

    with sim.solvers.SolverArticulation(m, timestep=DT) as mechanics:
        coupled = sim.solvers.SolverCoupled(
            mechanics,
            actuators=[h],
            method=coupling.GaussSeidel(motion_predictor=coupling.Linear()),
        )
        next_state = m.state()
        result = coupled.step(m.state(), next_state, u)
        assert result.status is sim.StepStatus.ACCEPTED
        assert result.diagnostics["coupling"]["substeps"] == (2,)
        assert next_state.actuator(h) == candidate
    with sim.solvers.SolverArticulation(m, timestep=DT) as mechanics:
        coupled = sim.solvers.SolverCoupled(
            mechanics,
            actuators=[h],
            method=coupling.GaussSeidel(average_effort=True),
        )
        next_state = m.state()
        result = coupled.step(m.state(), next_state, u)
        assert result.status is sim.StepStatus.ACCEPTED
        stats = result.diagnostics["coupling"]
        means = {port: value for (_, _, port), value in zip(
            stats["effort_ports"], stats["mean_effort"], strict=True
        )}
        for name in ("lift", "swing"):
            assert means[name] == pytest.approx(
                (mid.ports[name].effort + candidate.ports[name].effort) / 2
            )
        assert next_state.drive_effort[0] == pytest.approx(2 * means["swing"])
        assert next_state.actuator(h) == candidate
    with sim.solvers.SolverArticulation(m, timestep=DT) as mechanics:
        coupled = sim.solvers.SolverCoupled(
            mechanics,
            actuators=[h],
            method=coupling.FixedPoint(
                motion_predictor=coupling.Linear(),
                interpolation=coupling.Hermite(),
                relaxation=coupling.Aitken(),
            ),
        )
        current, next_state = m.state(), m.state()
        for tick in (1, 2, 3):
            result = coupled.step(current, next_state, u)
            assert result.status is sim.StepStatus.ACCEPTED
            assert result.diagnostics["coupling"]["iterations"] > 1
            assert next_state.stamps[0].tick == tick
            drive = next_state.actuator(h)
            assert drive.time == pytest.approx(tick * DT)
            assert drive.memory[0] == pytest.approx(next_state.time[0])
            assert drive.outputs["pump_pressure"] > current.actuator(h).memory[1]
            current, next_state = next_state, current
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        h.step(m.state(), m.state(), m.control(), dt=DT)
