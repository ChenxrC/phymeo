"""Native ABI-independent binding, session lifetime and replay checks."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from phymeo import actuation, backends, sim
from phymeo.backends.external import _mrdf
from phymeo.backends.mrdf_runtime import _extract
from phymeo.sim._publication import KnownRejection


def archive(tmp_path, *, real="float", reference="17"):
    if real is not None:
        include = tmp_path / "include"
        include.mkdir(exist_ok=True)
        (include / "mws_common_decl.h").write_text(f"typedef {real} MwsReal;", encoding="ascii")
    path = tmp_path / "drive.mrdf"
    with ZipFile(path, "w") as z:
        z.writestr(
            "modelDescription.xml",
            f"""<ModelDescription><ModelVariables>
          <ScalarVariable name="w" causality="input" valueReference="{reference}"><Real unit="rad/s"/></ScalarVariable>
          <ScalarVariable name="U" causality="input" valueReference="4"><Real unit="mV"/></ScalarVariable>
          <ScalarVariable name="T" causality="output" valueReference="93"><Real unit="N.m"/></ScalarVariable>
        </ModelVariables></ModelDescription>""",
        )
    return path


@pytest.fixture
def runtime(monkeypatch):
    class Engine:
        instances = []
        steps = 0
        bias = 0

        def __init__(self, path, digest, inputs, outputs, **options):
            assert inputs == (17, 4) and outputs == (93,)
            self.options = options
            self.value = self.bias
            self.closed = False
            self.instances.append(self)

        def step(self, row):
            assert not self.closed
            type(self).steps += 1
            velocity, millivolts = row
            self.value += millivolts / 1000 - velocity
            if millivolts == -1000:
                raise RuntimeError("step failed after mutation")
            return (self.value,)

        def close(self):
            assert not self.closed
            self.closed = True

    monkeypatch.setattr(_mrdf, "MRDFRuntime", Engine)
    monkeypatch.setattr(_mrdf, "bridge_path", lambda precision: None)
    return Engine


def motor(backend):
    return actuation.ExternalModel(
        type_id="test.motor",
        backend=backend,
        mechanical_port=actuation.RotationalPort(),
        inputs={"voltage": actuation.InputPort("U"), "velocity": actuation.InputPort("w")},
        outputs={"torque": actuation.OutputPort("T")},
    )


def test_accepted_frame_survives_mechanical_rejection(tmp_path, runtime, monkeypatch):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    with actuation.MRDF(archive(tmp_path)) as backend:
        drive = b.add_actuator(
            joint=b.lookup(arm, "joint", "yaw"), model=motor(backend), timestep=0.001
        )
        m = b.finalize()
        assert not runtime.instances
        assert drive.capabilities.rollback and not drive.capabilities.restore
        a, out, u = m.state(), m.state(), m.control()
        with sim.solvers.SolverArticulation(m, timestep=0.001) as solver:
            u.set_actuator(drive, voltage=1.0)
            drive.step(a, out, u)
            assert out.actuator(drive).effort == 1.0
            assert solver.step(a, out, u).status is sim.StepStatus.ACCEPTED
            a, out = out, a
            drive.step(a, out, u)
            expected = out.actuator(drive)
            assert len(runtime.instances) == 1

            def reject(*args):
                raise KnownRejection("discard candidate")

            with monkeypatch.context() as patch:
                patch.setattr(solver._backend, "advance", reject)
                assert solver.step(a, out, u).status is sim.StepStatus.REJECTED
            assert a.actuator(drive).time == 0.001
            drive.step(a, out, u)
            assert out.actuator(drive) == expected
            assert solver.step(a, out, u).status is sim.StepStatus.ACCEPTED
            assert len(runtime.instances) == 2 and runtime.instances[0].closed
    assert all(engine.closed for engine in runtime.instances)


@pytest.mark.parametrize("worlds", [1, 2])
def test_shared_backend_is_linear_for_registrations_worlds_and_runs(tmp_path, runtime, worlds):
    assert actuation.MRDF is backends.MRDF
    assert actuation.FMI is backends.FMI
    with backends.MRDF(archive(tmp_path)) as backend:
        builder = sim.ModelBuilder(gravity=(0, 0, 0))
        if worlds == 2:
            builder.add_world(1)
        config = motor(backend)
        drives = []
        for i in range(2):
            arm = builder.add_urdf(
                Path(sim.__file__).with_name("arm.urdf"), world=i % worlds, name=f"arm{i}"
            )
            drives.append(
                builder.add_actuator(
                    joint=builder.lookup(arm, "joint", "yaw"), model=config, timestep=0.001
                )
            )
        model = builder.finalize()
        runs = [
            (model.state(), model.control(), [(d.state(model), d.state()) for d in drives])
            for _ in range(2)
        ]
        for k in range(20):
            for run, (frame, control, buffers) in enumerate(runs):
                for idx, drive in enumerate(drives):
                    value = 1 + 2 * run + idx
                    control.set_actuator(drive, voltage=value)
                    current, out = buffers[idx]
                    drive.step(frame, control, current, out)
                    assert out.effort == (k + 1) * value
                    buffers[idx] = out, current
                    control.clear_actuation()
        assert len(runtime.instances) == 4
        assert runtime.steps == 80
    assert all(e.closed for e in runtime.instances)


def test_shared_initial_frame_and_local_restart_do_not_evict_other_sessions(tmp_path, runtime):
    import gc

    with backends.MRDF(archive(tmp_path)) as backend:
        commands = {"w": 0, "U": 1000}
        initial = backend.initial_memory()
        a, b = (backend.evaluate(commands, initial, 0.01).memory for _ in range(2))
        assert a == b
        assert len(runtime.instances) == 2
        del a
        gc.collect()
        assert runtime.instances[0].closed and not runtime.instances[1].closed
        with pytest.raises(RuntimeError, match="mutation"):
            backend.evaluate(dict(commands, U=-1000), initial, 0.02)
        assert backend.evaluate(commands, b, 0.01).outputs["T"] == 2
        assert runtime.steps == 4
    assert all(e.closed for e in runtime.instances)


def test_standalone_solver_publication_trial_and_reset(tmp_path, runtime):
    from phymeo.solvers import SolverExternal

    with backends.MRDF(archive(tmp_path)) as backend:
        solver = sim.solvers.create_solver(
            "external", backend, timestep=0.01, initial_outputs={"T": 0}
        )
        assert isinstance(solver, SolverExternal)
        current, out, inputs = solver.state(), solver.state(), solver.control()
        assert inputs == {"U": 0.0, "w": 0.0}
        inputs["U"] = 1000
        preview = solver.trial_step(current, out, inputs, dt=0.02)
        assert preview.outputs["T"] == 2
        assert current.time == out.time == 0 and out.outputs["T"] == 0
        with pytest.raises(TypeError):
            preview.outputs["T"] = 3
        with pytest.raises(ValueError, match="multiple"):
            solver.step(current, out, inputs, dt=0.015)
        result = solver.step(current, out, inputs, dt=0.02)
        assert result.progress[0].completed_substeps == 2
        assert out.time == 0.02 and out.outputs == preview.outputs
        with pytest.raises(ValueError, match="current"):
            solver.step(current, out, inputs)
        with pytest.raises(RuntimeError, match="mutation"):
            solver.step(out, current, dict(inputs, U=-1000))
        assert current.time == 0
        assert solver.step(out, current, inputs).status is sim.StepStatus.ACCEPTED
        assert current.outputs["T"] == 3
        fresh = solver.reset()
        with pytest.raises(ValueError, match="generation"):
            solver.step(fresh, current, inputs)
        assert solver.step(fresh, solver.state(), inputs).status is sim.StepStatus.ACCEPTED


def test_branch_failure_replay_and_precision(tmp_path, runtime):
    path = archive(tmp_path, real="double")
    with pytest.raises(ValueError, match="conflicts"):
        actuation.MRDF(path, precision="float32")
    with actuation.MRDF(path, solver_method="Dassl", tolerance=1e-5) as backend:

        def step(memory, volts, dt=0.01):
            return backend.evaluate({"U": volts * 1000, "w": 0}, memory, dt)

        first = step(backend.initial_memory(), 2)
        assert runtime.instances[-1].options == dict(
            dt=0.01, precision="float64", method="Dassl", tolerance=1e-5
        )
        with pytest.raises(ValueError, match="fixed dt"):
            step(first.memory, 3, dt=0.02)
        with pytest.raises(RuntimeError, match="mutation"):
            step(first.memory, -1)
        assert runtime.instances[-1].closed
        second = step(first.memory, 3)
        alternate = step(first.memory, 8)
        assert alternate.outputs["T"] == 10
        assert step(second.memory, 1).outputs["T"] == 6
        assert step(backend.initial_memory(), 4).outputs["T"] == 4
        backend.close()
        runtime.bias = 0.1
        with pytest.raises(RuntimeError, match="replay diverged at step 1"):
            step(alternate.memory, 3)
        assert runtime.instances[-1].closed


def test_require_abi_before_execution_but_not_for_metadata(tmp_path, runtime):
    path = archive(tmp_path, real=None)
    backend = actuation.MRDF(path)
    assert backend.port_metadata()["inputs"]["U"] == "mV"
    with pytest.raises(ValueError, match="unknown MwsReal"):
        motor(backend).validate()
    explicit = actuation.MRDF(path, precision="float32")
    motor(explicit).validate()
    with pytest.raises(ValueError, match="bind all MRDF inputs"):
        actuation.ExternalModel(
            type_id="test.missing",
            backend=explicit,
            mechanical_port=actuation.RotationalPort(),
            inputs={},
            outputs={"torque": actuation.OutputPort("T")},
        ).validate()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed after binding"):
        motor(explicit).validate()
    assert not runtime.instances


@pytest.mark.parametrize("bad", ["4", "-1", "4294967296", "unknown"])
def test_bad_references_never_reach_native_code(tmp_path, bad, runtime):
    with pytest.raises(ValueError, match="valueReference"):
        motor(actuation.MRDF(archive(tmp_path, reference=bad))).validate()
    assert not runtime.instances


@pytest.mark.parametrize("name", ["../x", "C:/x", "bin\\..\\x", "/abs", "res/a:stream"])
def test_invalid_member_paths(tmp_path, name):
    data = BytesIO()
    with ZipFile(data, "w") as z:
        z.writestr(name, b"test")
    with pytest.raises(ValueError, match="archive path"):
        _extract(data.getvalue(), tmp_path)
    assert not list(tmp_path.iterdir())


def test_extract_keeps_nested_runtime_resources(tmp_path):
    data = BytesIO()
    with ZipFile(data, "w") as z:
        z.writestr("binaries/win64/motor.dll", b"main")
        z.writestr("resources/native/submodel.dll", b"other")
    assert _extract(data.getvalue(), tmp_path).read_bytes() == b"main"
    assert (tmp_path / "resources/native/submodel.dll").read_bytes() == b"other"
