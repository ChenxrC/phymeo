"""TYX particle batches commit all worlds and all steps together."""

from dataclasses import replace

import numpy as np
import pytest

from phymeo import sim


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def model(request):
    tx = pytest.importorskip("tyx")
    if request.param != "cpu" and not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    builder = sim.ModelBuilder(world_keys=(17, 103), gravity=(0, 0, -10))
    builder.add_ground_plane()
    pairs = {103: [], 17: []}
    for x in (0., .25):
        for key in pairs:
            pairs[key].append(builder.add_particle(
                (x, 0., .05), velocity=(.1, .1, 0.), world=key, inverse_mass=1., radius=.05
            ))
    for key, pair in pairs.items():
        builder.set_particle_contact_material(world=key, friction=.25, restitution=0.)
        builder.add_distance_constraint(*pair, rest_length=.25)
    return builder.finalize(device=request.param)


def test_atomic_batch_matches_sync_and_resets_only_selected_slots(model):
    with sim.solvers.SolverXPBD(model) as solver, sim.solvers.SolverXPBD(model) as sync:
        batch = solver.batch_execution(timestep=.01)
        assert batch is solver.batch_execution() and isinstance(batch, sim.BatchExecution)
        assert batch.execution_modes == ("direct",)
        assert not hasattr(batch, "drive_layout") and not hasattr(batch, "inverse_coordinates")
        assert batch.capabilities_for(model.device) == sim.BatchExecution.capabilities_for(model.device, solver="xpbd")
        assert "particle_state" in batch.capabilities_for(model.device)
        with pytest.raises(ValueError, match="mode"):
            batch.enqueue_steps(1, execution_mode="cuda_graph")
        with pytest.raises(ValueError, match="fixed"):
            solver.batch_execution(timestep=.02)
        a, out, control = model.state(), model.state(), model.control()
        control.force[[1, 3], 1] = 2.
        batch.set_control(control)
        with pytest.raises(RuntimeError, match="batch"):
            solver.step(a, out, control, dt=.01)
        for _ in range(3):
            receipt = sync.step(a, out, control, dt=.01)
            assert receipt.status is sim.StepStatus.ACCEPTED
            a, out = out, a
        with pytest.raises(RuntimeError, match="sync"):
            sync.batch_execution(timestep=.01)
        control.force.fill(0.)
        batch.enqueue_steps(1)
        ticket = batch.pending_execution
        batch.enqueue_steps(2)
        with pytest.raises(RuntimeError, match="pending"):
            batch.reset()
        with pytest.raises(RuntimeError, match="complete"):
            batch.accept_execution(ticket)
        batch.complete_execution(ticket)
        np.testing.assert_array_equal(batch.read_field("particle_position"), model.state().position)
        assert batch.read_contacts() == ()
        assert batch.discard_pending()
        with pytest.raises(RuntimeError, match="stale"):
            batch.accept_execution(ticket)
        batch.enqueue_steps(3)
        assert batch.synchronize() and not batch.synchronize()
        np.testing.assert_array_equal(batch.read_field("particle_position"), a.position)
        grouped = batch.read_field("particle_position", by_world=True)
        np.testing.assert_array_equal(grouped, a.position[[[1, 3], [0, 2]]])
        grouped.fill(0)
        np.testing.assert_array_equal(batch.read_state().position, a.position)
        np.testing.assert_array_equal(batch.read_state().velocity, a.velocity)
        assert batch.read_contacts() == receipt.diagnostics["contacts"]
        assert {c.world for c in batch.read_contacts()} == {17, 103}
        assert any(np.linalg.norm(c.tangent_impulse) > 0 for c in batch.read_contacts())
        accepted = batch.stamps
        contacts = batch.read_contacts()
        batch.reset([True, False])
        assert batch.stamps[0].generation == 1 and batch.stamps[1] == accepted[1]
        assert [s.tick for s in batch.stamps] == [0, 3]
        assert batch.read_contacts() == tuple(c for c in contacts if c.world == 103)
        state = batch.read_state()
        np.testing.assert_array_equal(state.position[[0, 2]], a.position[[0, 2]])
        np.testing.assert_array_equal(state.velocity[[1, 3]], model.state().velocity[[1, 3]])
        state.position.fill(88.)
        batch.enqueue_steps(1)
        batch.synchronize()
        assert [s.tick for s in batch.stamps] == [1, 4]
        assert np.max(batch.read_state().position) < 1.
    with pytest.raises(RuntimeError, match="closed"):
        batch.read_state()


def test_rejected_second_step_and_unknown_failure(model, monkeypatch):
    with sim.solvers.SolverXPBD(model) as solver:
        batch = solver.batch_execution(timestep=.01)
        batch.enqueue_steps(1)
        batch.synchronize()
        state, contacts, stamps = batch.read_state(), batch.read_contacts(), batch.stamps
        advance = solver._backend.step
        calls = 0

        def reject_second(*args):
            nonlocal calls
            result = advance(*args)
            calls += 1
            if calls == 2:
                return replace(result, report=replace(result.report, accepted=False, reason="injected"))
            return result

        with monkeypatch.context() as patch:
            patch.setattr(solver._backend, "step", reject_second)
            batch.enqueue_steps(3)
            batch.enqueue_steps(2)
            with pytest.raises(sim.BatchRejected, match="step 2") as exc:
                batch.synchronize()
            assert exc.value.rejected_step_count == 5 and calls == 2
            assert batch.discard_pending()
        assert batch.stamps == stamps and batch.read_contacts() == contacts
        np.testing.assert_array_equal(batch.read_state().position, state.position)
        np.testing.assert_array_equal(batch.read_state().velocity, state.velocity)
        batch.enqueue_steps(3)
        batch.synchronize()
        assert [s.tick for s in batch.stamps] == [4, 4]

        def fail(*args):
            raise RuntimeError("device failed")

        monkeypatch.setattr(solver._backend, "step", fail)
        with pytest.raises(RuntimeError, match="device failed"):
            batch.enqueue_steps(1)
        for call in [batch.read_state, batch.read_contacts, batch.reset, lambda: batch.enqueue_steps(1)]:
            with pytest.raises(RuntimeError, match="rebuild"):
                call()
