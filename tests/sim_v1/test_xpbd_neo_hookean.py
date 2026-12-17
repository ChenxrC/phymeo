"""Independent mechanical and publication checks for TYX tetrahedral XPBD."""

import numpy as np
import pytest

from phymeo import sim

TET = np.array([[0., 0., 0.], [.125, 0., 0.], [0., .125, 0.], [0., 0., .125]])
MODES = ["neo_hookean", "neo_hookean_split"]


@pytest.fixture(params=[("cpu", False), pytest.param(("cuda:0", False), marks=pytest.mark.cuda),
                        pytest.param(("cuda:0", True), marks=pytest.mark.cuda)])
def backend(request):
    tx = pytest.importorskip("tyx")
    if request.param[0] != "cpu" and not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def soft(x=TET, nu=.3, pinned=(0, 1, 2)):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_soft_mesh(x, [[0, 1, 2, 3]], pinned=pinned, density=1000.,
                    young_modulus=32000., poisson_ratio=nu)
    return b


def reference(rest, initial, mode, dt):
    # Dense FP64 Jacobian and multiplier solve, independent of TYX and its
    # cofactor, gather and Schur-complement implementations.
    dm = (rest[1:] - rest[0]).T
    volume = np.linalg.det(dm)/6
    inv = np.linalg.inv(dm)
    mu = 32000./2.6
    lam = 1.5*mu
    stable = mode == "neo_hookean"
    k = lam + mu if stable else lam
    alpha = 1/(volume*dt**2*np.array([mu, k]))
    weights = np.repeat([0., 1., 1., 1.], 3)*4/(1000*volume)
    q = initial.astype(float)
    lm = np.zeros(2)
    for _ in range(20):
        f = (q[1:] - q[0]).T @ inv
        j = np.linalg.det(f)
        norm = np.linalg.norm(f)
        values = [norm if stable else norm**2-3, j-1-(mu/k if stable else 0.)]
        d = np.stack([f/norm if stable else 2*f, j*np.linalg.inv(f).T]) @ inv.T
        grad = np.concatenate([-d.sum(axis=2, keepdims=True), d], axis=2).transpose(0, 2, 1).reshape(2, 12)
        system = (grad*weights) @ grad.T + np.diag(alpha)
        if not stable:
            system = np.diag(np.diag(system))
        dl = -.9*np.linalg.solve(system, values + alpha*lm)
        lm += dl
        q += (weights * (dl @ grad)).reshape(4, 3)
    return q


@pytest.mark.parametrize("mode", MODES)
def test_skew_cell_matches_dense_solve(backend, mode):
    device, graph = backend
    x = TET.copy()
    x[2, 0], x[3, 1] = .03125, -.015625
    m = soft(x, pinned=(0,)).finalize(device=device)
    a, out, u = m.state(), m.state(), m.control()
    a.position[3] += [.015, .01, -.025]
    dt = .002
    expected = reference(x, a.position, mode, dt)
    with sim.solvers.SolverXPBD(m, tet_material=mode, fixed_iterations=True, cuda_graph=graph) as s:
        receipt = s.step(a, out, u, dt=dt)
        report = receipt.diagnostics["report"]
        assert report.accepted and report.iterations == 20 and report.max_residual <= 1.e-5
        np.testing.assert_allclose(out.position, expected, atol=6.e-8, rtol=0)
        np.testing.assert_allclose(out.velocity, (expected-a.position)/dt, atol=3.e-5, rtol=0)


def test_rigid_motion_and_small_shear(backend):
    device, graph = backend
    m = soft().finalize(device=device)
    speeds = []
    for mode in MODES:
        with sim.solvers.SolverXPBD(m, tet_material=mode, cuda_graph=graph) as s:
            a, out, u = m.state(), m.state(), m.control()
            a.position[:] = TET @ np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]]) + .25
            assert s.step(a, out, u, dt=.001).status == sim.StepStatus.ACCEPTED
            np.testing.assert_array_equal(out.position, a.position)
        with sim.solvers.SolverXPBD(m, tet_material=mode, cuda_graph=graph) as s:
            a, out = m.state(), m.state()
            a.position[3, 0] = .005
            assert s.step(a, out, u, dt=.001).status == sim.StepStatus.ACCEPTED
            speeds.append(-out.velocity[3, 0])
    # The squared trace constraint has a cubic response to small pure shear.
    assert speeds[0] > .001 and 0 <= speeds[1] < .02*speeds[0]


@pytest.mark.parametrize("fixed", [False, True])
def test_world_failure_retry_and_reset(backend, fixed):
    device, graph = backend
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.replicate(soft(nu=0.), copy_count=2)
    m = b.finalize(device=device)
    a, out, u = m.state(), m.state(), m.control()
    with sim.solvers.SolverXPBD(m, tet_material="neo_hookean", cuda_graph=graph,
                                fixed_iterations=fixed) as s:
        assert s._backend._packed
        u.force[7, 2] = -20000
        out.position.fill(42)
        out.velocity.fill(43)
        report = s.step(a, out, u, dt=.001).diagnostics["report"]
        assert not report.accepted and "world 1: inverted" in report.reason
        np.testing.assert_array_equal(out.position, 42)
        np.testing.assert_array_equal(out.velocity, 43)
        u.force[7, 2] = -10
        report = s.step(a, out, u, dt=.001).diagnostics["report"]
        assert report.accepted and (report.iterations == 20) == fixed
        assert out.position[7, 2] < a.position[7, 2]
        np.testing.assert_array_equal(out.position[:4], a.position[:4])
    with sim.solvers.SolverXPBD(m, tet_material="neo_hookean", cuda_graph=graph,
                                fixed_iterations=fixed) as s:
        batch = s.batch_execution(timestep=.001)
        batch.set_control(u)
        batch.enqueue_steps(1)
        batch.synchronize()
        np.testing.assert_array_equal(batch.read_state().position, out.position)
        batch.reset(np.array([False, True]))
        np.testing.assert_array_equal(batch.read_state().position, a.position)


def test_fixed_budget_still_rejects(backend):
    device, graph = backend
    m = soft().finalize(device=device)
    with sim.solvers.SolverXPBD(m, tet_material="neo_hookean", cuda_graph=graph,
                                iterations=1, fixed_iterations=True) as s:
        a, out, u = m.state(), m.state(), m.control()
        out.position.fill(42.)
        u.force[3, 2] = 1.
        report = s.step(a, out, u, dt=.001).diagnostics["report"]
        assert not report.accepted and "budget" in report.reason
        np.testing.assert_array_equal(out.position, 42.)


@pytest.mark.parametrize("mode", MODES)
def test_floor_and_shared_nodes(backend, mode):
    device, graph = backend
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    # Two tetrahedra share a face, and a second mesh has different coefficients.
    x = np.vstack([TET, [.125, .125, .125]])
    b.add_soft_mesh(x, [[0, 1, 2, 3], [1, 2, 3, 4]], density=1000.,
                    young_modulus=32000., poisson_ratio=.3)
    b.add_soft_mesh(TET + [.25, 0, .125], [[0, 1, 2, 3]], density=700.,
                    young_modulus=15000., poisson_ratio=.2)
    b.add_ground_plane()
    m = b.finalize(device=device)
    with sim.solvers.SolverXPBD(m, tet_material=mode, cuda_graph=graph) as s:
        a, out, u = m.state(), m.state(), m.control()
        a.velocity[:5, 2] = -.2
        u.force[8, 0] = 1.
        for frame in range(4):
            receipt = s.step(a, out, u, dt=.001)
            assert receipt.status == sim.StepStatus.ACCEPTED
            if frame == 0:
                assert receipt.diagnostics["contacts"]
            # FP32 normal impulse application can leave roundoff at z=0.
            assert out.position[:, 2].min() >= -1.e-10
            a, out = out, a
        assert a.position[8, 0] > .25


def test_material_selection_and_default():
    m = soft().finalize(device="cpu")
    xpbd = sim.solvers.SolverXPBD
    with xpbd(m) as default, xpbd(m, tet_material="stvk") as stvk, xpbd(m, tet_material="neo_hookean") as nh:
        assert default.problem_signature() == stvk.problem_signature() != nh.problem_signature()
    with pytest.raises(ValueError, match="tet_material"):
        xpbd(m, tet_material="unknown")
    with pytest.raises(ValueError, match="fixed_iterations"):
        xpbd(m, fixed_iterations=True)
    with pytest.raises(ValueError, match="positive Poisson"):
        xpbd(soft(nu=0.).finalize(device="cpu"), tet_material="neo_hookean_split")
    cloth = sim.ModelBuilder()
    cloth.add_cloth_mesh(TET[:3], [[0, 1, 2]], thickness=.01, density=1000.,
                         young_modulus=32000., poisson_ratio=.3)
    with pytest.raises(ValueError, match="tetrahedral"):
        xpbd(cloth.finalize(device="cpu"), tet_material="neo_hookean")


@pytest.mark.parametrize("mode", MODES)
def test_fixed_first_inversion_is_sticky_and_retryable(backend, mode):
    device, graph = backend
    m = soft().finalize(device=device)
    a, out, u = m.state(), m.state(), m.control()
    with sim.solvers.SolverXPBD(m, tet_material=mode, cuda_graph=graph, fixed_iterations=True) as s:
        out.position.fill(42)
        out.velocity.fill(43)
        u.force[3, 2] = -20000.
        report = s.step(a, out, u, dt=.001).diagnostics["report"]
        assert not report.accepted and report.iterations == 1 and "inverted" in report.reason
        np.testing.assert_array_equal(out.position, 42)
        np.testing.assert_array_equal(out.velocity, 43)
        u.force[3, 2] = -1.
        report = s.step(a, out, u, dt=.001).diagnostics["report"]
        assert report.accepted and report.iterations == 20
        assert 0 < out.position[3, 2] < a.position[3, 2]


@pytest.mark.cuda
def test_fixed_capture_preserves_accepted_bank():
    if not pytest.importorskip("tyx").cuda.is_available():
        pytest.skip("requires CUDA")
    m = soft().finalize(device="cuda:0")
    with sim.solvers.SolverXPBD(m, tet_material="neo_hookean", cuda_graph=True, fixed_iterations=True) as s:
        batch = s.batch_execution(timestep=.001)
        batch.enable_device_publication()
        before = batch.stamps
        scope = batch.prepare_mesh_graph()
        assert scope in ("step", "iteration") and batch.prepare_mesh_graph() == scope
        assert before == batch.stamps
        np.testing.assert_array_equal(batch.read_state().position, TET)
        u = m.control()
        u.force[3, 2] = -1.
        batch.set_control(u)
        batch.enqueue_steps(1, execution_mode="cuda_graph")
        batch.synchronize()
        assert batch.read_state().position[3, 2] < .125
        batch.reset()
        np.testing.assert_array_equal(batch.read_state().position, TET)
