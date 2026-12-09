"""Exercise the model-bound protocol through the same user-facing stepping loop."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from phymeo import sim

example = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/newton_style/solver_step.py"))
run_steps = example["run_steps"]


@pytest.mark.tyx
def test_particle_rejection_and_retry_from_original_input(tyx_mode):
    if tyx_mode not in ("cpu_llvm", "cuda"):
        pytest.skip("requires a compiled public XPBD device")
    model, control = example["particles"]("cpu" if tyx_mode == "cpu_llvm" else "cuda:0")
    initial = model.state()
    with sim.solvers.SolverXPBD(model, iterations=1) as solver:
        assert isinstance(solver, sim.Solver)
        target = model.state()
        target.position.fill(123)
        last, out, failure = run_steps(solver, initial, target, control, dt=0.125, steps=1)
        assert isinstance(failure, sim.StepReceipt)
        assert failure.status is sim.StepStatus.REJECTED
        assert "iteration budget exhausted" in failure.reason
        assert failure.advanced_dt == (0.0,)
        assert last is initial and out is target
        np.testing.assert_array_equal(out.position, 123)
        np.testing.assert_array_equal(initial.position, model.state().position)
        state, out, success = run_steps(solver, last, out, control, dt=0.001, steps=2)
        assert success.status is sim.StepStatus.ACCEPTED
        assert success.diagnostics["report"].backend == f"tyx:{tyx_mode}"
        assert state is initial and out is target
        assert state.position[1, 2] < model.state().position[1, 2]
        assert success.progress[0].end_tick == 2


def test_arm_rejection_and_retry_from_last_committed_tick():
    model, control = example["arm"]()
    with sim.solvers.SolverArticulation(model) as solver:
        assert isinstance(solver, sim.Solver)
        last, out, failure = run_steps(solver, model.state(), model.state(), control, dt=0.001, steps=593)
        assert isinstance(failure, sim.StepReceipt)
        assert failure.status is sim.StepStatus.REJECTED
        assert failure.advanced_dt == (0.0,)
        assert "joint position" in failure.reason
        assert last.stamps == solver.observe().stamps and last.stamps[0].tick == 592
        q = last.joint_q.copy()
        state, out, success = run_steps(solver, last, out, control, dt=0.00001, steps=1)
        assert success.status is sim.StepStatus.ACCEPTED
        assert state.stamps == solver.observe().stamps and state.stamps[0].tick == 593
        assert state.time[0] == pytest.approx(last.time[0] + 0.00001)
        np.testing.assert_array_equal(last.joint_q, q)


def test_arm_lost_readback_blocks_retry_until_reset(monkeypatch):
    model, control = example["arm"]()
    with sim.solvers.SolverArticulation(model) as solver:
        last, out, _ = run_steps(solver, model.state(), model.state(), control, dt=0.001, steps=2)
        advance = solver._backend.advance
        physical_ticks = []

        def lose_readback(packet, dt):
            physical_ticks.append(advance(packet, dt).tick)
            raise OSError("lost readback after physical advance")

        monkeypatch.setattr(solver._backend, "advance", lose_readback)
        state, out, failure = run_steps(solver, last, out, control, dt=0.001, steps=1)
        assert state is last and failure.status is sim.StepStatus.UNKNOWN
        assert failure.reset_required == (True,)
        assert failure.reason == "lost readback after physical advance"
        assert solver.observe().stamps == last.stamps and last.stamps[0].tick == 2
        with pytest.raises(RuntimeError, match="requires recovery"):
            run_steps(solver, last, out, control, dt=0.001, steps=1)
        assert physical_ticks == [3]
        fresh = solver.reset()
        assert fresh.stamps[0].generation == last.stamps[0].generation + 1
        assert fresh.stamps[0].tick == 0
        np.testing.assert_array_equal(fresh.joint_q, model.state().joint_q)
        with pytest.raises(ValueError, match="current authorized frame"):
            run_steps(solver, last, out, control, dt=0.001, steps=1)
        state, out, success = run_steps(solver, fresh, model.state(), control, dt=0.001, steps=1)
        assert success.status is sim.StepStatus.ACCEPTED and state.stamps[0].tick == 1


@pytest.mark.tyx
def test_invalid_particle_output_never_advances(tyx_mode):
    if tyx_mode not in ("cpu_llvm", "cuda"):
        pytest.skip("requires a compiled public XPBD device")
    model, control = example["particles"]("cpu" if tyx_mode == "cpu_llvm" else "cuda:0")
    state, out = model.state(), model.state()
    with sim.solvers.SolverXPBD(model) as solver:
        with pytest.raises(ValueError, match="distinct"):
            solver.step(state, state, control, dt=.001)
        out.velocity.setflags(write=False)
        before = out.position.copy()
        with pytest.raises(ValueError, match="writable"):
            solver.step(state, out, control, dt=.001)
        np.testing.assert_array_equal(out.position, before)
        out.velocity.setflags(write=True)
        receipt = solver.step(state, out, control, dt=.001)
        assert all(receipt.accepted) and receipt.progress[0].end_tick == 1
