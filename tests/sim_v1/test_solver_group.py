"""Independent solver exchange preserves clock ownership and per-runtime receipts."""

from pathlib import Path

import pytest

from phymeo import backends, coupling, sim
from phymeo.sim.solvers import SolverArticulation, SolverCoupled, SolverXPBD


class Engine:
    capabilities = backends.Capabilities(substepping=True, reset=True)

    def __init__(self, name, timestep):
        self.name = name
        self.timestep = timestep
        self.calls = []
        self.next = sim.WorldStatus.FULL_FRAME
        self.tick = 0

    def step(self, a, out, control, *, dt):
        assert dt == self.timestep
        return self.step_interval(a, out, control, dt=dt)

    def step_interval(self, a, out, control, *, dt):
        self.calls.append((dt, control["value"]))
        status = self.next
        start = self.tick
        if status is sim.WorldStatus.FULL_FRAME:
            self.tick += 1
            out["value"] = a["value"] + control["value"]
            steps, elapsed = round(dt / self.timestep), dt
        elif status is sim.WorldStatus.REJECTED:
            steps, elapsed = 0, 0.0
        elif status is sim.WorldStatus.PARTIAL_SUBSTEP:
            steps, elapsed = 1, self.timestep
        else:
            steps, elapsed = None, None
        stamp = sim.CommitStamp(self.name, 0, 0, self.tick, self.tick)
        return sim.StepReceipt((sim.WorldProgress(stamp, start, steps, status, elapsed),))

    def reset(self):
        self.tick = 0
        self.next = sim.WorldStatus.FULL_FRAME
        return dict(value=0)


def exchange(name, states, control):
    other = "b" if name == "a" else "a"
    control["value"] = states[other]["value"]


def build(method=coupling.Jacobi):
    engines = {"a": Engine("a", 0.001), "b": Engine("b", 0.002)}
    group = SolverCoupled.from_solvers(engines, method=method(exchange=exchange))
    inputs = {"a": dict(value=3), "b": dict(value=7)}
    outputs = {name: {} for name in engines}
    controls = {name: {} for name in engines}
    return group, engines, (inputs, outputs, controls)


@pytest.mark.parametrize("method,expected", [(coupling.Jacobi, 10), (coupling.GaussSeidel, 17)])
def test_independent_clocks_and_explicit_phases(method, expected):
    group, engines, buffers = build(method)
    result = group.step(*buffers, dt=0.004)
    assert buffers[1] == {"a": dict(value=10), "b": dict(value=expected)}
    assert [r.progress[0].completed_substeps for r in result.values()] == [4, 2]
    assert [r.progress[0].stamp.runtime_id for r in result.values()] == ["a", "b"]
    assert all(r.status is sim.StepStatus.ACCEPTED for r in result.values())
    assert engines["a"].calls == [(0.004, 7)]


@pytest.mark.parametrize("method", [coupling.Jacobi, coupling.GaussSeidel])
def test_retry_after_second_declines_never_repeats_first(method):
    group, engines, buffers = build(method)
    engines["b"].next = sim.WorldStatus.REJECTED
    result = group.step(*buffers, dt=0.002)
    assert result["a"].status is sim.StepStatus.ACCEPTED
    assert result["b"].status is sim.StepStatus.REJECTED
    assert not group.needs_reset
    with pytest.raises(ValueError, match="outstanding"):
        group.step(*buffers, dt=0.004)
    with pytest.raises(ValueError, match="outstanding"):
        group.step(buffers[0], {"a": {}, "b": {}}, buffers[2], dt=0.002)
    engines["b"].next = sim.WorldStatus.FULL_FRAME
    retry = group.step(*buffers, dt=0.002)
    assert retry["a"] is result["a"]
    assert retry["b"].status is sim.StepStatus.ACCEPTED
    assert result["b"].status is sim.StepStatus.REJECTED
    assert len(engines["a"].calls) == 1
    assert engines["b"].calls[0] == engines["b"].calls[1]
    group.step(buffers[1], buffers[0], buffers[2], dt=0.002)
    assert engines["a"].tick == engines["b"].tick == 2


@pytest.mark.parametrize("status", [sim.WorldStatus.UNKNOWN, sim.WorldStatus.PARTIAL_SUBSTEP])
def test_uncertain_progress_blocks_reentry_until_reset(status):
    group, engines, buffers = build()
    engines["a"].next = status
    result = group.step(*buffers, dt=0.002)
    assert result["b"] is None and not engines["b"].calls
    assert group.needs_reset
    with pytest.raises(RuntimeError, match="reset"):
        group.step(*buffers, dt=0.002)
    fresh = group.reset()
    assert not group.needs_reset
    assert group.step(fresh, *buffers[1:], dt=0.002)["b"].status is sim.StepStatus.ACCEPTED


def test_exception_does_not_erase_first_receipt(monkeypatch):
    group, engines, buffers = build()

    def fail(*args, **kwargs):
        raise OSError("lost connection")

    monkeypatch.setattr(engines["b"], "step", fail)
    with pytest.raises(OSError, match="lost connection"):
        group.step(*buffers, dt=0.002)
    assert group.needs_reset
    assert group.last_receipts["a"].status is sim.StepStatus.ACCEPTED
    assert group.last_receipts["b"] is None


def test_preflight_rejects_wrong_grids_unsupported_methods_and_aliases():
    group, engines, buffers = build()
    with pytest.raises(ValueError, match="b: .*multiple"):
        group.step(*buffers, dt=0.003)
    with pytest.raises(ValueError, match="distinct"):
        group.step(buffers[0], buffers[0], buffers[2], dt=0.002)
    with pytest.raises(ValueError, match="control buffer"):
        group.step(*buffers[:2], dict.fromkeys(engines, {}), dt=0.002)
    with pytest.raises(TypeError, match="explicit exchange"):
        SolverCoupled.from_solvers(engines, method=coupling.FixedPoint())
    with pytest.raises(ValueError, match="predictors"):
        SolverCoupled.from_solvers(
            engines,
            method=coupling.Explicit(motion_predictor=coupling.Constant(), exchange=exchange),
        )
    assert not any(s.calls for s in engines.values())


@pytest.mark.tyx
@pytest.mark.parametrize("method", [coupling.Jacobi, coupling.GaussSeidel])
def test_articulation_and_particle_solver_exchange_with_distinct_buffers(method, tyx_mode):
    if tyx_mode not in ("cpu_llvm", "cuda"):
        pytest.skip("requires a compiled public XPBD device")
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    robot = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    builder.set_drive(robot, kp=0, kd=0, effort_limit=[12, 8])
    arm = builder.finalize()
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    builder.add_particle((0, 0, 1), inverse_mass=1)
    particles = builder.finalize(device="cpu" if tyx_mode == "cpu_llvm" else "cuda:0")
    models = {"arm": arm, "particles": particles}
    inputs = {k: m.state() for k, m in models.items()}
    outputs = {k: m.state() for k, m in models.items()}
    controls = {k: m.control() for k, m in models.items()}

    def transfer(name, states, target):
        if name == "arm":
            target.set_joint_targets(
                robot, q=[0, 0], feedforward=[float(states["particles"].position[0, 2]), 0]
            )
        else:
            target.force[0, 0] = states["arm"].joint_qd[0]

    with SolverArticulation(arm, timestep=0.0005) as rigid, SolverXPBD(particles) as xpbd:
        group = SolverCoupled.from_solvers(
            {"arm": rigid, "particles": xpbd}, method=method(exchange=transfer)
        )
        for _ in range(2):
            result = group.step(inputs, outputs, controls, dt=0.001)
            assert all(r.status is sim.StepStatus.ACCEPTED for r in result.values())
            assert result["arm"].progress[0].completed_substeps == 2
            source = inputs if method is coupling.Jacobi else outputs
            assert controls["particles"].force[0, 0] == pytest.approx(source["arm"].joint_qd[0])
            inputs, outputs = outputs, inputs
        assert inputs["arm"].joint_qd[0] > 0
        assert inputs["particles"].velocity[0, 0] > 0
