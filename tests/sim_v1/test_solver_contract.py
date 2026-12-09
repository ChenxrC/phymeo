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
        last, failure = run_steps(solver, initial, control, dt=0.125, steps=1)
        assert isinstance(failure, sim.StepResult)
        assert failure.status is sim.StepStatus.REJECTED
        assert "iteration budget exhausted" in failure.reason
        assert failure.state is None and failure.contacts == ()
        assert last is initial
        state, success = run_steps(solver, last, control, dt=0.001, steps=2)
        assert success.status is sim.StepStatus.ACCEPTED and state is success.state
        assert success.report.backend == f"tyx:{tyx_mode}"
        assert state.position[1, 2] < initial.position[1, 2]
        np.testing.assert_array_equal(initial.position, model.state().position)
        np.testing.assert_array_equal(initial.velocity, model.state().velocity)


def test_arm_rejection_and_retry_from_last_committed_tick():
    model, control = example["arm"]()
    with sim.solvers.SolverArticulation(model) as solver:
        assert isinstance(solver, sim.Solver)
        last, failure = run_steps(solver, model.state(), control, dt=0.001, steps=593)
        assert isinstance(failure, sim.StepResult)
        assert failure.status is sim.StepStatus.REJECTED
        assert failure.state is None and failure.contacts == ()
        assert "joint position" in failure.reason
        assert last.stamps == solver.observe().stamps and last.stamps[0].tick == 592
        q = last.joint_q.copy()
        state, success = run_steps(solver, last, control, dt=0.00001, steps=1)
        assert success.status is sim.StepStatus.ACCEPTED and state is success.state
        assert state.stamps == solver.observe().stamps and state.stamps[0].tick == 593
        assert state.time[0] == pytest.approx(last.time[0] + 0.00001)
        np.testing.assert_array_equal(last.joint_q, q)


def test_arm_lost_readback_blocks_retry_until_reset(monkeypatch):
    model, control = example["arm"]()
    with sim.solvers.SolverArticulation(model) as solver:
        last, _ = run_steps(solver, model.state(), control, dt=0.001, steps=2)
        advance = solver._backend.advance
        physical_ticks = []

        def lose_readback(packet, dt):
            physical_ticks.append(advance(packet, dt).tick)
            raise OSError("lost readback after physical advance")

        monkeypatch.setattr(solver._backend, "advance", lose_readback)
        state, failure = run_steps(solver, last, control, dt=0.001, steps=1)
        assert state is last and failure.status is sim.StepStatus.UNKNOWN
        assert failure.state is None and failure.contacts == ()
        assert failure.reason == "lost readback after physical advance"
        assert solver.observe().stamps == last.stamps and last.stamps[0].tick == 2
        with pytest.raises(RuntimeError, match="requires recovery"):
            run_steps(solver, last, control, dt=0.001, steps=1)
        assert physical_ticks == [3]
        fresh = solver.reset()
        assert fresh.stamps[0].generation == last.stamps[0].generation + 1
        assert fresh.stamps[0].tick == 0
        np.testing.assert_array_equal(fresh.joint_q, model.state().joint_q)
        with pytest.raises(ValueError, match="current authorized frame"):
            run_steps(solver, last, control, dt=0.001, steps=1)
        state, success = run_steps(solver, fresh, control, dt=0.001, steps=1)
        assert success.status is sim.StepStatus.ACCEPTED and state.stamps[0].tick == 1


def test_explicit_output_and_result_calls_share_the_accepted_arm_state():
    model, control = example["arm"]()
    with sim.solvers.SolverArticulation(model) as solver:
        a, out = model.state(), model.state()
        receipt = solver.step(a, out, control, None, dt=0.001)
        assert isinstance(receipt, sim.StepReceipt) and receipt.status is sim.StepStatus.ACCEPTED
        result = solver.step(state=out, control=control, dt=0.001)
        assert result.state.stamps[0].tick == 2
        receipt = solver.step(a=result.state, out=a, control=control, dt=0.001)
        assert receipt.status is sim.StepStatus.ACCEPTED
        assert a.stamps == solver.observe().stamps and a.stamps[0].tick == 3
