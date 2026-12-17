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
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available():
        pytest.skip("requires the TYX MPM backend on CUDA")


@pytest.mark.cuda
def test_cuda_surface_is_closed_outward_and_read_only():
    use_cuda_mpm()
    model = particles().finalize(device="cuda:0")
    options = dict(lower=(-.1, -.1, 1.8), upper=(.1, .1, 2.1), voxel_size=.01, kernel_radius=.07)
    with sim.solvers.create_solver("mpm_tyx", model, voxel_size=.1, surface=options) as solver:
        initial = solver.read_particle_field("particle_position")
        v, n, tri = solver.read_particle_surface()
        assert len(v) > 0 and tri.min() == 0 and tri.max() == len(v) - 1
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1., atol=1e-5)
        assert np.all(np.sum(n * (v - initial.mean(axis=0)), axis=1) > 0)
        a, b, c = v[tri].transpose(1, 0, 2)
        assert np.all(np.sum(np.cross(b - a, c - a) * n[tri[:, 0]], axis=1) > 0)
        edges = np.sort(np.vstack((tri[:, :2], tri[:, 1:], tri[:, [2, 0]])), axis=1)
        assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)
        np.testing.assert_array_equal(solver.read_particle_field("particle_position"), initial)
        assert solver.step_resident(dt=.01).status is sim.StepStatus.ACCEPTED
        assert solver.read_particle_surface()[0][:, 2].max() < v[:, 2].max()
    for change, error in [({"max_triangles": 1}, OverflowError), ({"max_vertices": 1}, OverflowError),
                          ({"lower": [-.1, -.1, 1.], "upper": [.1, .1, 1.5]}, ValueError)]:
        with sim.solvers.create_solver("mpm_tyx", model, voxel_size=.1, surface=options | change) as solver:
            with pytest.raises(error):
                solver.read_particle_surface()
            import tyx as tx
            nv, nt = solver.surface_capacity
            mapped = tx.empty(1 + 2 * nv + nt, tx.vec3f, device="cuda:0")
            mapped.zero_()
            with pytest.raises(error):
                solver.copy_particle_surface_into(mapped)
            np.testing.assert_array_equal(mapped.numpy(), 0.)
            np.testing.assert_array_equal(solver.read_particle_field("particle_position"), initial)


@pytest.mark.cuda
def test_moving_collider_transfers_velocity_without_particle_external_forces():
    use_cuda_mpm()
    from phymeo.geometry.kinematic_mesh import collider_triangles
    from phymeo.geometry.ray_surface import RaySurface

    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    for i, j, k in product(range(2), repeat=3):
        builder.add_particle((.02*i,.02*j,.005+.02*k), radius=.01, inverse_mass=1.)
    model = builder.finalize(device="cuda:0")
    vertices, indices = collider_triangles(RaySurface("slab","platform","box",(.2,.2,.05)))
    baseline = [0, 0, -.05, 0, 0, 0, 1]
    def advance(height):
        with sim.solvers.create_solver("mpm_tyx", model, voxel_size=.04,
                collider_velocity_mode="backward", kinematic_meshes=[(vertices, indices, baseline)]) as solver:
            pose = baseline.copy()
            pose[2] += height
            solver.set_kinematic_poses([pose])
            current, output = model.state(), model.state()
            receipt = solver.step(current, output, model.control(), dt=.02)
            assert receipt.status is sim.StepStatus.ACCEPTED, receipt.reason
            return output.velocity.copy()
    still, moving = advance(0), advance(.02)
    assert moving[:,2].mean() > still[:,2].mean() + .05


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


def test_replicate_remaps_authored_particle_materials():
    template = sim.ModelBuilder()
    template.add_particle((0, 0, 0), inverse_mass=1)
    template.add_particle((1, 0, 0), inverse_mass=1, mpm_material={"friction": 0.25})
    target = sim.ModelBuilder()
    target.add_particle((2, 0, 0), inverse_mass=1, mpm_material={"friction": 0.75})
    target.replicate(template, copy_count=2)
    materials = {i: dict(params) for i, params in target.finalize().particles.mpm_parameters}
    assert materials == {0: {"friction": 0.75}, 2: {"friction": 0.25}, 4: {"friction": 0.25}}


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
def test_registered_free_fall_and_commit(grid, monkeypatch):
    import sys

    class ProductImports:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in {"newton", "warp"}:
                raise AssertionError(f"product MPM requested {fullname}")

    monkeypatch.setattr(sys, "meta_path", [ProductImports(), *sys.meta_path])
    use_cuda_mpm()
    material = {"friction": 0.35} if grid == "dense" else None
    model = particles(material).finalize(device="cuda:0")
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
        np.testing.assert_array_equal(native.mpm.friction.numpy(), np.full(8, 0.35 if material else 0.5, np.float32))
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


@pytest.mark.cuda
def test_resident_acceptance_and_nonfinite_velocity(monkeypatch):
    use_cuda_mpm()
    import tyx as tx
    model = particles().finalize(device="cuda:0")
    with solvers.create_solver("mpm_tyx", model) as solver:
        q0 = solver.read_particle_field("particle_position")
        receipt = solver.step_resident(dt=0.01)
        assert receipt.status is sim.StepStatus.ACCEPTED, receipt.reason
        assert receipt.progress[0].end_tick == 1
        q = solver.read_particle_field("particle_position")
        target = tx.empty(len(q), tx.vec3f, device="cuda:0")
        solver.copy_particle_field_into("particle_position", target)
        np.testing.assert_array_equal(target.numpy(), q)
        solver.copy_particle_field_into("particle_velocity", target)
        np.testing.assert_array_equal(target.numpy(), solver.read_particle_field("particle_velocity"))
        with pytest.raises(ValueError, match="particle vector"):
            solver.copy_particle_field_into("particle_position", tx.empty(len(q), tx.f32, device="cuda:0"))
        np.testing.assert_allclose(q[:, 2], q0[:, 2] - .000981, atol=4e-6)
        q.fill(0)
        assert solver.read_particle_field("particle_position")[0, 2] > 1
        with pytest.raises(ValueError, match="resident"):
            solver.step(model.state(), model.state(), model.control(), dt=.01)
        step = solver._session.step

        def corrupt(*args, **kwargs):
            state = step(*args, **kwargs)
            v = state.particle_qd.numpy()
            v[0, 0] = np.nan
            state.particle_qd.assign(v)
            return state

        monkeypatch.setattr(solver._session, "step", corrupt)
        receipt = solver.step_resident(dt=.01)
        assert receipt.status is sim.StepStatus.UNKNOWN and receipt.reset_required == (True,)
        assert receipt.progress[0].end_tick == 1
        with pytest.raises(RuntimeError, match="fresh binding"):
            solver.read_particle_field("particle_position")
        with pytest.raises(RuntimeError, match="fresh binding"):
            solver.copy_particle_field_into("particle_velocity", target)

@pytest.mark.cuda
@pytest.mark.parametrize("warmstart", ["none", "particles"])
def test_captured_dense_matches_eager_across_growth_and_substeps(warmstart):
    use_cuda_mpm()
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    for side, j, k in product((-1, 1), range(2), range(2)):
        builder.add_particle((side * .13, j * .03, .4 + k * .03),
                             velocity=(5 * side, 0, 0), radius=.015, inverse_mass=1)
    model = builder.finalize(device="cuda:0")

    def frames(capture):
        result = []
        with solvers.create_solver(
            "mpm_tyx", model, voxel_size=.05, substeps=2, capture_dense=capture,
            transfer_scheme="pic", warmstart_mode=warmstart, project_outside=True,
        ) as solver:
            plan = solver._session._solver._dense_plan
            original_grid = plan.grid if capture else None
            a, out, control = model.state(), model.state(), model.control()
            for dt in (0.02, 0.02, 0.015, 0.02, 0.02, 0.02):
                before = a.position.copy()
                receipt = solver.step(a, out, control, dt=dt)
                assert receipt.status is sim.StepStatus.ACCEPTED, receipt.reason
                np.testing.assert_array_equal(a.position, before)
                result.append((out.position.copy(), out.velocity.copy()))
                a, out = out, a
            if capture:
                assert plan.grid is not original_grid
        return result

    for eager, replay in zip(frames(False), frames(True), strict=True):
        np.testing.assert_array_equal(eager, replay)
