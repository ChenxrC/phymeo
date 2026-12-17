"""Opt-in real MWS tests. Use only trusted vendor archives on an NVIDIA Windows host."""

import csv
import json
import math
import os
import runpy
from pathlib import Path

import pytest

from phymeo import actuation, backends, coupling, sim
from phymeo.sim._publication import KnownRejection

pytestmark = pytest.mark.cuda
EXAMPLE = Path(__file__).resolve().parents[2] / "examples/newton_style/mrdf_actuator.py"


def archive(key):
    name = f"PHYMEO_TEST_MRDF_{key}"
    if not os.environ.get(name):
        pytest.skip(f"set {name} to enable this native test")
    return Path(os.environ[name])


def test_fullrobot_reference():
    path = archive("FULL")
    reference = path.parents[1] / "tests/default.csv"
    with actuation.MRDF(path, solver_method="Dassl", tolerance=1e-5) as backend:
        u = dict.fromkeys(backend.port_metadata()["inputs"], 0.0)
        frame = backend.initial_memory()
        with reference.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 31
        errors = []
        for row in rows[1:]:
            result = backend.evaluate(u, frame, 0.002)
            assert len(result.outputs) == 15
            errors.extend(abs(float(row[key]) - value) for key, value in result.outputs.items())
            frame = result.memory
        assert max(errors) <= 1e-5
        print(f"Fullrobot max abs error over {len(errors)} outputs: {max(errors):.3g}")


def test_independent_mrdf_solvers_share_one_file_without_actuation():
    def exchange(name, states, inputs):
        inputs["u1"] = 1.0 if name == "left" else -1.0

    with backends.MRDF(archive("FULL"), solver_method="Dassl", tolerance=1e-5) as backend:
        systems = {
            name: sim.solvers.SolverExternal(backend, timestep=0.002) for name in ("left", "right")
        }
        group = sim.solvers.SolverCoupled.from_solvers(
            systems, method=coupling.Jacobi(exchange=exchange)
        )
        a = {name: s.state() for name, s in systems.items()}
        out = {name: s.state() for name, s in systems.items()}
        controls = {name: s.control() for name, s in systems.items()}
        for _ in range(3):
            receipts = group.step(a, out, controls, dt=0.004)
            assert all(r.status is sim.StepStatus.ACCEPTED for r in receipts.values())
            a, out = out, a
        assert a["left"].time == a["right"].time == pytest.approx(0.012)
        assert a["left"].outputs["joint1_dphi"] != a["right"].outputs["joint1_dphi"]
        backend.close()
        for name, solver in systems.items():
            candidate = solver.trial_step(a[name], out[name], controls[name])
            assert solver.step(a[name], out[name], controls[name]).status is sim.StepStatus.ACCEPTED
            assert candidate.outputs == out[name].outputs


def test_drive_and_controller_replay_on_rejection(monkeypatch):
    motor_file, controller_file = archive("WHEEL"), archive("CTRL")
    with (
        actuation.MRDF(motor_file, precision="float32") as motor,
        actuation.MRDF(controller_file, precision="float32") as law,
    ):
        controller = actuation.ExternalController(
            backend=law,
            timestep=0.001,
            inputs={
                "axes": actuation.InputPort("axes"),
                "normal": actuation.InputPort("normal"),
                "geometry": actuation.InputPort("geometry"),
                "bus_voltage": actuation.InputPort(
                    "busVoltage", source="model.bus_voltage", default=7.3
                ),
            },
            outputs={"duty": actuation.OutputPort("duty")},
        )
        with pytest.warns(UserWarning, match="using explicit unit"):
            m, h = runpy.run_path(str(EXAMPLE))["build"](motor, controller=controller)
        a, out, u = m.state(), m.state(), m.control()
        with sim.solvers.SolverArticulation(m, timestep=0.001) as mech:
            solver = sim.solvers.SolverCoupled(mech, [h], method=coupling.Explicit())
            assert solver.step(a, out, u).status is sim.StepStatus.ACCEPTED
            a, out = out, a
            assert a.actuator(h).time == pytest.approx(0.001)
            assert len(a.actuator(h).outputs["controller.duty"]) == 10
            assert a.actuator(h).outputs["bus_voltage"] > 0

            def reject(*args):
                raise KnownRejection("test retry")

            for _ in range(8):
                h.step(a, out, u)
            candidate = out.actuator(h)
            assert candidate.controller_time == 0.001
            assert candidate.time == pytest.approx(0.002)
            with monkeypatch.context() as patch:
                patch.setattr(mech._backend, "advance", reject)
                assert mech.step(a, out, u).status is sim.StepStatus.REJECTED
            for _ in range(8):
                h.step(a, out, u)
            assert out.actuator(h) == candidate
            assert mech.step(a, out, u).status is sim.StepStatus.ACCEPTED


@pytest.mark.tyx
def test_device_solver_with_real_mrdf_and_rejected_dt():
    path = archive("WHEEL")
    pytest.importorskip("tyx")
    with actuation.MRDF(path, precision="float32") as backend:
        with pytest.warns(UserWarning, match="using explicit unit"):
            m, h = runpy.run_path(str(EXAMPLE))["build"](backend, device="cuda:0")
        a, out, u = m.state(), m.state(), m.control()
        u.set_actuator(h, duty=(0.6, 0.4, 0.5, 0.5, 0.4, 0.6, 0.2, 0.4, 0.6, 0.8))
        with sim.solvers.SolverPhyCore(m, timestep=0.001, use_mujoco_tyx=True) as solver:
            for _ in range(8):
                h.step(a, out, u)
            first = out.actuator(h)
            assert solver.step(a, out, u, dt=0.002).status is sim.StepStatus.REJECTED
            assert a.actuator(h).time == 0
            for _ in range(8):
                h.step(a, out, u)
            assert out.actuator(h) == first
            assert solver.step(a, out, u).status is sim.StepStatus.ACCEPTED
            assert any(abs(v) > 0 for v in out.joint_qd)


@pytest.mark.tyx
def test_phycore_fixed_point_with_real_multiport_mrdf():
    path = archive("WHEEL")
    pytest.importorskip("tyx")
    with actuation.MRDF(path, precision="float32") as backend:
        with pytest.warns(UserWarning, match="using explicit unit"):
            model, drive = runpy.run_path(str(EXAMPLE))["build"](backend, device="cuda:0")
        a, out, control = model.state(), model.state(), model.control()
        control.set_actuator(drive, duty=(0.6, 0.4, 0.5, 0.5, 0.4, 0.6, 0.2, 0.4, 0.6, 0.8))
        with sim.solvers.SolverPhyCore(model, timestep=0.001, use_mujoco_tyx=True) as solver:
            limited = sim.solvers.SolverCoupled(
                solver, [drive], method=coupling.FixedPoint(max_iterations=1, tolerance=1e-9)
            )
            failure = limited.step(a, out, control)
            assert failure.status is sim.StepStatus.REJECTED
            assert failure.advanced_dt == (0.0,) and a.actuator(drive).time == 0.0
            assert a.time == out.time == (0.0,)
            coupled = sim.solvers.SolverCoupled(solver, [drive], method=coupling.FixedPoint())
            for tick in range(1, 4):
                result = coupled.step(a, out, control)
                assert result.status is sim.StepStatus.ACCEPTED, result.reason
                info = result.diagnostics["coupling"]
                assert info["iterations"] > 1 and info["converged"] and info["substeps"] == (8,)
                assert out.stamps[0].tick == tick
                assert out.time[0] == pytest.approx(tick * 0.001)
                assert out.actuator(drive).time == pytest.approx(out.time[0])
                a, out = out, a


def test_robotr3_six_axis_feedback():
    path = archive("R3")
    rows = json.loads((path.parents[2] / "models/ports.json").read_bytes())["initial_feedback"]
    columns = tuple(zip(*rows, strict=True))

    class Flanges(actuation.Encoder):
        def signals(self, state):
            return dict(angle=columns[0], speed=columns[1], acceleration=columns[2])

    b = sim.ModelBuilder(gravity=(0, 0, 0))
    ports, transmissions, outputs = {}, {}, {}
    inputs = {
        "angles": actuation.InputPort("flangeAngle", source="sensor.angle"),
        "rates": actuation.InputPort("flangeSpeed", source="sensor.speed"),
        "accels": actuation.InputPort("flangeA", source="sensor.acceleration"),
    }
    for i in range(1, 7):
        axis = f"axis{i}"
        arm = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"), name=axis)
        ports[axis] = actuation.RotationalPort()
        transmissions[axis] = actuation.Direct(b.lookup(arm, "joint", "yaw"))
        inputs[f"{axis}.position"] = actuation.InputPort(f"motorPhi{i}")
        inputs[f"{axis}.velocity"] = actuation.InputPort(f"motorw{i}")
        outputs[f"{axis}.torque"] = actuation.OutputPort(f"motorTau{i}")

    with actuation.MRDF(path) as backend:
        model = actuation.ExternalModel(
            backend=backend,
            type_id="test.r3",
            mechanical_ports=ports,
            inputs=inputs,
            outputs=outputs,
        )
        h = b.add_actuator(
            model=model, transmissions=transmissions, sensor=Flanges(), timestep=0.001
        )
        m = b.finalize()
        state = m.state().snapshot()
        state.joint_q[::2] = columns[3]
        state.joint_qd[::2] = columns[4]
        start, first, second = h.state(m), h.state(), h.state()
        u = m.control()
        h.step(state, u, start, first)
        h.step(state, u, first, second)
        assert len(second.ports) == 6
        assert first.ports["axis1"].effort == pytest.approx(-0.68604954, abs=1e-6)
        assert second.ports["axis1"].effort == pytest.approx(-1.57575983, abs=1e-6)
        backend.close()
        retry = h.state()
        h.step(state, u, first, retry)
        assert retry.actuator(h) == second.actuator(h)


def test_interval_hydraulic_archive_with_nested_dll():
    with actuation.MRDF(archive("HYD"), solver_method="Dassl") as backend:
        inputs = dict.fromkeys(backend.port_metadata()["inputs"], 0.0)
        inputs["inverseDuration"] = 1000.0
        first = backend.evaluate(inputs, backend.initial_memory(), 0.00005)
        assert set(first.outputs) == {"pitchHyd_force_Output", "liftHyd_force_Output"}
        assert all(map(math.isfinite, first.outputs.values()))
        second = backend.evaluate(inputs, first.memory, 0.00005)
        assert backend.evaluate(inputs, first.memory, 0.00005) == second
