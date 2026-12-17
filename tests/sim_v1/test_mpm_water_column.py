"""Closed-tank regression. The reference values do not require Warp at runtime."""

import numpy as np
import pytest

from phymeo import sim

pytestmark = [pytest.mark.cuda, pytest.mark.tyx]


@pytest.mark.parametrize("budget", [1, 4, 5, 7, 12, 250])
def test_solver_batch_never_exceeds_budget(budget):
    from types import SimpleNamespace
    from unittest.mock import Mock

    pytest.importorskip("tyx")
    from mpm_tyx.solve_rheology import _graph_batch_size, _run_solver_loop

    batch = _graph_batch_size(budget)
    assert 0 < batch <= 5 and budget % batch == 0
    if budget % 5 == 0:
        assert batch == 5
    contact = SimpleNamespace(collision=SimpleNamespace(rigidity_operator=object()), solve=Mock())
    solver = Mock()
    solver.eval_residual.return_value.numpy.return_value = np.ones((2, 1))
    _run_solver_loop(solver, contact, budget, 1.e-6, 1., False, False, None)
    assert contact.solve.call_count == solver.solve.call_count == budget


def test_stress_transfer_is_the_adjoint_of_strain():
    if not pytest.importorskip("tyx").cuda.is_available():
        pytest.skip("requires TYX CUDA")
    from mpm_tyx._compute import wp
    from mpm_tyx.rheology_solver_kernels import (
        _symmetric_part_op,
        _symmetric_part_transposed_op,
        vec6,
    )

    @wp.kernel
    def work(check: wp.array[float]):
        b = wp.vec3(0.5, -0.75, 0.125)
        u = wp.vec3(-2.0, 1.25, 3.0)
        stress = vec6(3.0, 1.0, -0.5, 0.75, -0.125, 2.0)
        check[0] = wp.dot(_symmetric_part_op(b, u), stress)
        check[1] = wp.dot(u, _symmetric_part_transposed_op(b, stress))

    values = wp.zeros(2, dtype=float, device="cuda:0")
    wp.launch(work, dim=1, inputs=[values], device="cuda:0")
    strain_work, traction_work = values.numpy()
    assert abs(strain_work) > 0.1
    assert strain_work == pytest.approx(traction_work, abs=1e-6)


def tank():
    from phymeo.geometry.kinematic_mesh import collider_triangles
    from phymeo.geometry.ray_surface import RaySurface

    # Same inner faces as P2PE mpm_water, transformed to Z up. Gate stays shut.
    walls = []
    for name, pos, size in (
        ("left", (-.765, 0, .30), (.045, .33, .36)),
        ("right", (.765, 0, .30), (.045, .33, .36)),
        ("back", (0, .285, .30), (.81, .045, .36)),
        ("front", (0, -.285, .30), (.81, .045, .36)),
        ("gate", (-.315, 0, .27), (.045, .33, .30)),
    ):
        vertices, faces = collider_triangles(RaySurface(name, name, "box", size))
        walls.append((vertices, faces, (*pos, 0, 0, 0, 1)))
    return walls


@pytest.fixture(scope="module")
def water():
    if not pytest.importorskip("tyx").cuda.is_available():
        pytest.skip("requires TYX CUDA")
    builder = sim.ModelBuilder(gravity=(0, 0, -9.81))
    builder.add_ground_plane(height=0.)
    builder.set_particle_contact_material(friction=0., restitution=0.)
    points = (np.indices((36, 48, 48)).reshape(3, -1).T + .5) * .01 + [-.72, 0., -.24]
    points += np.random.default_rng(42).uniform(-.004, .004, points.shape)
    for x, y, z in points:
        builder.add_particle((x, -z, y), radius=.005, inverse_mass=1000.,
                             mpm_material={"friction": 0., "viscosity": .001})
    return builder.finalize(device="cuda:0")


@pytest.mark.cuda
def test_water_surface_uses_live_gate_and_preserves_particles(water):
    walls = tank()
    surface = dict(lower=(-.74, -.26, -.02), upper=(.74, .26, .85), voxel_size=.009, kernel_radius=.03,
                   anisotropic=True, extrapolate_into_colliders=True, mesh_smooth_iterations=1)
    with sim.solvers.create_solver(
        "mpm_tyx", water, voxel_size=.03, kinematic_meshes=walls,
        collider_velocity_mode="backward", surface=surface,
    ) as solver:
        initial = solver.read_particle_field("particle_position")
        v, normals, triangles = solver.read_particle_surface()
        assert np.isfinite(v).all() and 0 <= triangles.min() < triangles.max() < len(v)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1., atol=1.e-5)
        # Newton 1.9.0 water preset, 9 mm voxels. Compare geometry, not GPU vertex IDs.
        np.testing.assert_allclose(v.min(0), [-.73743, -.25978, -.01741], atol=.001)
        np.testing.assert_allclose(v.max(0), [-.34260, .25972, .49488], atol=.001)
        a, b, c = v[triangles].astype(float).transpose(1, 0, 2)
        volume = np.einsum("ij,ij", a, np.cross(b, c)) / 6
        assert volume == pytest.approx(.102916, rel=.002)
        # Move only the gate. Reconstruction observes the new boundary before any advance.
        poses = np.array([w[2] for w in walls], dtype=np.float32)
        poses[-1, 2] += .63
        solver.set_kinematic_poses(poses)
        opened = solver.read_particle_surface()[0]
        assert opened[:, 0].max() < v[:, 0].max() - .001
        # Reuse a stationary stencil, then invalidate it on the return motion.
        solver.set_kinematic_poses(poses)
        repeated = solver.read_particle_surface()[0]
        np.testing.assert_allclose(repeated.max(0), opened.max(0), atol=1.e-6)
        poses[-1, 2] = walls[-1][2][2]
        solver.set_kinematic_poses(poses)
        restored = solver.read_particle_surface()[0]
        np.testing.assert_allclose(restored.max(0), v.max(0), atol=1.e-6)
        np.testing.assert_array_equal(solver.read_particle_field("particle_position"), initial)


@pytest.mark.parametrize("mode,mean,top", [("none", .20951, .43587), ("particles", .23194, .46919)])
def test_pressure_and_settlement_against_newton_190(water, mode, mean, top):
    with sim.solvers.create_solver(
        "mpm_tyx", water, voxel_size=.03, grid_type="dense", transfer_scheme="pic",
        warmstart_mode=mode, max_iterations=50, tolerance=1e-6, project_outside=True,
        kinematic_meshes=tank(), collider_velocity_mode="backward", capture_dense=True,
    ) as solver:
        for step in range(1, 501):
            receipt = solver.step_resident(dt=.003)
            assert receipt.status is sim.StepStatus.ACCEPTED, receipt.reason
            if step in (1, 60, 500):
                mpm = solver._session.state.mpm
                pressure = np.trace(mpm.particle_stress.numpy(), axis1=1, axis2=2) / 3
                assert np.isfinite(pressure).all()
                assert np.all(mpm.particle_Jp.numpy() > 0)
                if step == 1:
                    assert pressure.mean() == pytest.approx(1007., rel=.05)
                else:
                    assert pressure.mean() == pytest.approx(2354.4 if step == 60 else 9810 * mean, rel=.06)
        q = solver.read_particle_field("particle_position")
        assert q.shape == (82944, 3)
        assert np.isfinite(q).all()
        assert q[:, 0].max() < -.355
        assert q[:, 2].min() >= -.005
        # Half a particle spacing for both the center of mass and the free surface.
        assert q[:, 2].mean() == pytest.approx(mean, abs=.005)
        assert q[:, 2].max() == pytest.approx(top, abs=.005)
