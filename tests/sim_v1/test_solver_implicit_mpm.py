from itertools import product

import numpy as np
import pytest

from phymeo import sim, solvers


def particles(material=None, **options):
    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, -9.81), **options)
    for i, j, k in product(range(2), repeat=3):
        builder.add_particle((i * 0.04, j * 0.04, 2 + k * 0.04),
                             radius=0.02, inverse_mass=1.0, mpm_material=material)
    builder.add_ground_plane(height=0.25)
    return builder


def use_cuda_mpm():
    pytest.importorskip("newton")
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available():
        pytest.skip("requires the Newton-TYX MPM backend on CUDA")


def test_public_registration_and_material_ownership():
    assert solvers.SOLVER_REGISTRY is sim.solvers.SOLVER_REGISTRY
    assert solvers.SOLVER_REGISTRY["mpm_tyx"] is solvers.SolverImplicitMPM
    with pytest.raises(ValueError, match="unknown solver"):
        sim.solvers.create_solver("absent", None)
    material = {"friction": 0.25}
    builder = particles(material)
    material["friction"] = 0.75
    model = builder.finalize()
    assert model.fingerprint == particles({"friction": 0.25}).finalize().fingerprint
    assert model.fingerprint != particles(material).finalize().fingerprint
    with pytest.raises(ValueError, match="CUDA"):
        solvers.create_solver("mpm_tyx", model)
    with pytest.raises(ValueError, match="unknown MPM"):
        particles({"particle_stress": 2})


@pytest.mark.parametrize("invalid", ["multiworld", "constraint", "radius", "fixed", "bounce"])
def test_unsupported_declarations_fail_at_binding(invalid):
    builder = sim.ModelBuilder()
    a = builder.add_particle((0, 0, 1), inverse_mass=0 if invalid == "fixed" else 1,
                             radius=0 if invalid == "radius" else 0.02)
    b = builder.add_particle((0, 0, 2), inverse_mass=1, radius=0.02)
    if invalid == "multiworld":
        builder.add_world(3)
    if invalid == "constraint":
        builder.add_distance_constraint(a, b, rest_length=1)
    if invalid == "bounce":
        builder.set_particle_contact_material(friction=0.2, restitution=0.5)
    with pytest.raises(ValueError, match="world|constraints|mass|radius|restitution"):
        sim.solvers.create_solver("mpm_tyx", builder.finalize(device="cuda:0"))


@pytest.mark.cuda
@pytest.mark.tyx
@pytest.mark.parametrize("grid", ["dense", "fixed"])
def test_registered_free_fall_and_commit(grid):
    use_cuda_mpm()
    model = particles({"friction": 0.35}).finalize(device="cuda:0")
    a, out, control = model.state(), model.state(), model.control()
    initial = a.position.copy()
    grid_options = {"grid_padding": 3, "max_active_cell_count": 64} if grid == "fixed" else {}
    with sim.solvers.create_solver("mpm_tyx", model, grid_type=grid, **grid_options) as solver:
        assert isinstance(solver, sim.Solver)
        from mpm_tyx import SolverImplicitMPM
        from mpm_tyx._compute import wp
        from mpm_tyx.solver_implicit_mpm import SolverImplicitMPM as BundledSolver

        native_solver = solver._session._solver
        assert isinstance(native_solver, SolverImplicitMPM)
        assert isinstance(getattr(native_solver, "_impl", native_solver), BundledSolver)
        assert wp.__name__ == "tyx.compat.warp"
        native = solver._session.model
        np.testing.assert_array_equal(native.mpm.friction.numpy(), np.full(8, 0.35, np.float32))
        with pytest.raises(ValueError, match="distinct"):
            solver.step(a, a, control, dt=0.01)
        control.force[0, 0] = 1
        with pytest.raises(ValueError, match="force"):
            solver.step(a, out, control, dt=0.01)
        control.force.fill(0)
        for tick in (1, 2, 3):
            before = a.position.copy()
            receipt = solver.step(a, out, control, dt=0.01)
            assert receipt.status is sim.StepStatus.ACCEPTED, receipt.reason
            assert receipt.worlds == (17,) and receipt.progress[0].end_tick == tick
            np.testing.assert_array_equal(a.position, before)
            np.testing.assert_allclose(out.position[:, :2], initial[:, :2], rtol=0, atol=3e-6)
            dz = -9.81 * 0.01**2 * tick * (tick + 1) / 2
            np.testing.assert_allclose(out.position[:, 2], initial[:, 2] + dz, rtol=0, atol=4e-6)
            a, out = out, a
        with pytest.raises(ValueError, match="current"):
            solver.step(out, a, control, dt=0.01)
        a.velocity[0, 1] += 1
        with pytest.raises(ValueError, match="history"):
            solver.step(a, out, control, dt=0.01)
    solver.close()
    with pytest.raises(RuntimeError, match="closed"):
        solver.step(a, out, control, dt=0.01)


def test_lost_result_preserves_output_and_requires_fresh_binding(monkeypatch):
    from phymeo.sim import _implicit_mpm

    class FailingSession:
        def step(self, *args, **kwargs):
            raise RuntimeError("lost MPM result")

        def close(self):
            pass

    monkeypatch.setattr(_implicit_mpm, "_bind_particles", lambda *_: FailingSession())
    model = particles().finalize(device="cuda:0")
    a, out, control = model.state(), model.state(), model.control()
    out.position.fill(42)
    with solvers.create_solver("mpm_tyx", model) as solver:
        receipt = solver.step(a, out, control, dt=0.01)
        assert receipt.status is sim.StepStatus.UNKNOWN and receipt.reason == "lost MPM result"
        assert receipt.reset_required == (True,) and receipt.progress[0].end_tick == 0
        np.testing.assert_array_equal(out.position, 42)
        with pytest.raises(RuntimeError, match="fresh binding"):
            solver.step(a, out, control, dt=0.01)
