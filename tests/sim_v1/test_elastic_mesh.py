"""Independent mechanics checks and cross-solver publication of the same mesh."""

import numpy as np
import pytest

from phymeo import sim

MATERIAL = dict(density=1000., young_modulus=32000., poisson_ratio=.3)
TET = np.array([[0, 0, 0], [.1, 0, 0], [0, .1, 0], [0, 0, .1]])
SHEET = np.array([[0, 0, 0], [.1, 0, 0], [0, .1, 0], [.1, .1, 0]])
TRIS = [[0, 1, 2], [1, 3, 2]]


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def device(request):
    tx = pytest.importorskip("tyx")
    if request.param != "cpu" and not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def mesh(kind):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    if kind == "tet":
        b.add_soft_mesh(TET, [[0, 1, 2, 3]], pinned=(0, 1, 2), **MATERIAL)
    else:
        b.add_cloth_mesh(SHEET, TRIS, thickness=.01, pinned=(0, 1), **MATERIAL)
    return b


@pytest.mark.parametrize("kind,axis", [("tet", 2), ("cloth", 1)])
def test_one_model_two_solvers_force_release(device, kind, axis):
    model = mesh(kind).finalize(device=device)
    trajectories = []
    for cls in (sim.solvers.SolverXPBD, sim.solvers.SolverVBD):
        a, out, control = model.state(), model.state(), model.control()
        initial = a.position.copy()
        trace = []
        with cls(model, tolerance=1.e-6) as solver:
            for frame in range(20):
                control.force[-1, axis] = float(frame < 10)
                receipt = solver.step(a, out, control, dt=.003)
                assert receipt.status == sim.StepStatus.ACCEPTED, receipt
                a, out = out, a
                np.testing.assert_array_equal(a.position[:2], initial[:2])
                trace.append(float(a.position[-1, axis] - initial[-1, axis]))
        assert trace[9] > .001 and trace[-1] < 0
        trajectories.append(trace)
    np.testing.assert_allclose(*trajectories, atol=.00012)
    if kind == "tet":
        # Uniaxial stretch with three pinned vertices. Solve the implicit Euler
        # scalar equilibrium by bisection, independent of either solver.
        lo, hi = 0., .01
        for _ in range(50):
            u = .5 * (lo + hi)
            stretch = 1 + u/.1
            stress = 32000 * .7 / (1.3 * .4) * (stretch**2 - 1) / 2
            if u / (24 * .003**2) + .01 / 6 * stress * stretch > 1:
                hi = u
            else:
                lo = u
        for trace in trajectories:
            assert trace[0] == pytest.approx(u, abs=1.e-6)


@pytest.mark.parametrize("name", ["xpbd", "vbd"])
def test_shared_batch_and_retry(device, name):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.replicate(mesh("tet"), copy_count=2)
    model = b.finalize(device=device)
    initial = model.state().position.copy()
    assert model.particles.meshes[1].elements.min() == 4
    with sim.solvers.create_solver(name, model) as solver:
        batch = solver.batch_execution(timestep=.003)
        control = model.control()
        control.force[[3, 7], 2] = [1, 2]
        assert batch.solver_name == name
        batch.set_control(control)
        batch.enqueue_steps(3)
        assert batch.synchronize()
        after = batch.read_field("particle_position")
        assert after[7, 2] > after[3, 2] > initial[3, 2]
        batch.reset(np.array([True, False]))
        now = batch.read_field("particle_position")
        np.testing.assert_array_equal(now[:4], initial[:4])
        np.testing.assert_array_equal(now[4:], after[4:])
    with sim.solvers.create_solver(name, model, iterations=1, tolerance=1.e-6) as solver:
        a, out, control = model.state(), model.state(), model.control()
        control.force[3, 2] = 8.
        out.position.fill(42.)
        assert solver.step(a, out, control, dt=.008).status == sim.StepStatus.REJECTED
        np.testing.assert_array_equal(a.position, initial)
        np.testing.assert_array_equal(out.position, 42.)
        control.force.fill(0)
        assert solver.step(a, out, control, dt=.003).status == sim.StepStatus.ACCEPTED


@pytest.mark.parametrize("name", ["xpbd", "vbd"])
def test_flat_hinge_resists_folding_and_floor_supports_mesh(device, name):
    def displacement(stiffness):
        builder = sim.ModelBuilder(gravity=(0, 0, 0))
        builder.add_cloth_mesh(SHEET, TRIS, density=1000., thickness=.01,
                               young_modulus=32000., poisson_ratio=.3, pinned=(0, 1, 2),
                               bending_stiffness=stiffness)
        model = builder.finalize(device=device)
        a, out, force = model.state(), model.state(), model.control()
        force.force[-1, 2] = 1.
        with sim.solvers.create_solver(name, model) as solver:
            receipt = solver.step(a, out, force, dt=.005)
            assert receipt.status == sim.StepStatus.ACCEPTED, receipt
        return out.position[-1, 2]

    assert 0 < displacement(.5) < displacement(0.) * .9
    builder = sim.ModelBuilder(gravity=(0, 0, -9.81))
    builder.add_ground_plane()
    builder.add_soft_mesh(TET, [[0, 1, 2, 3]], **MATERIAL)
    model = builder.finalize(device=device)
    a, out, force = model.state(), model.state(), model.control()
    with sim.solvers.create_solver(name, model) as solver:
        receipt = solver.step(a, out, force, dt=.001)
        assert receipt.status == sim.StepStatus.ACCEPTED, receipt
        assert out.position[:, 2].min() >= -1.e-6
        assert receipt.diagnostics["contacts"]


def test_vbd_does_not_drop_distance_constraints():
    b = sim.ModelBuilder()
    nodes = b.add_soft_mesh(TET, [[0, 1, 2, 3]], **MATERIAL)
    b.add_distance_constraint(nodes[0], nodes[1], rest_length=.1)
    with pytest.raises(ValueError, match="distance"):
        sim.solvers.SolverVBD(b.finalize(device="cpu"))


def test_rigid_transform_of_adjacent_tetrahedra_has_no_strain(device):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_soft_mesh(np.vstack([TET, [0, 0, -.1]]), [[0, 1, 2, 3], [0, 1, 2, 4]], **MATERIAL)
    model = b.finalize(device=device)
    with sim.solvers.SolverXPBD(model) as xpbd, sim.solvers.SolverVBD(model) as vbd:
        assert xpbd.problem_signature() == vbd.problem_signature()
        for solver in (xpbd, vbd):
            a, out = model.state(), model.state()
            a.position[:] = a.position[:, [2, 0, 1]] + [.2, .3, .4]
            receipt = solver.step(a, out, model.control(), dt=.001)
            assert receipt.status == sim.StepStatus.ACCEPTED, receipt
            np.testing.assert_allclose(out.position, a.position, atol=1.e-7, rtol=0.)


def cube(case):
    from itertools import permutations, product

    xyz = np.array(list(product([0., .1], repeat=3)))
    cells = [[0, a, a+b, 7] for a, b, _ in permutations([1, 2, 4])]
    b = sim.ModelBuilder(gravity=(0, 0, -9.81 if case == "drop" else 0.))
    pinned = ()
    if case == "drop":
        xyz[:, 2] += .01
        b.add_ground_plane()
    else:
        pinned = np.flatnonzero(xyz[:, 2] == 0.)
    b.add_soft_mesh(xyz, cells, pinned=pinned, **MATERIAL)
    return b


def reference_compression(rest, cells, force, dt):
    # Independent FP64 implicit Euler by fixed point on the first Piola stress.
    basis = (rest[cells[:, 1:]] - rest[cells[:, :1]]).transpose(0, 2, 1)
    inverse = np.linalg.inv(basis)
    volume = np.linalg.det(basis) / 6
    mass = np.bincount(cells.ravel(), np.repeat(volume * 1000. / 4, 4))
    q = rest.copy()
    for _ in range(50):
        deformation = (q[cells[:, 1:]] - q[cells[:, :1]]).transpose(0, 2, 1) @ inverse
        strain = (deformation.transpose(0, 2, 1) @ deformation - np.eye(3)) / 2
        trace = strain.trace(axis1=1, axis2=2)[:, None, None]
        piola = deformation @ (32000./1.3 * (strain + .3/.4 * trace * np.eye(3)))
        nodal = -volume[:, None, None] * (inverse @ piola.transpose(0, 2, 1))
        total = force.astype(float)
        np.add.at(total, cells[:, 1:], nodal)
        np.add.at(total, cells[:, 0], -nodal.sum(axis=1))
        total[rest[:, 2] == 0.] = 0.
        nxt = rest + dt*dt * total/mass[:, None]
        if np.max(np.abs(nxt-q)) < 1.e-13:
            return nxt
        q = nxt
    raise AssertionError("FP64 equilibrium did not converge")


@pytest.mark.parametrize("name", ["xpbd", "vbd"])
def test_compression_changing_timestep_and_reusing_workspace(device, name):
    model = cube("press").finalize(device=device)
    a, out, control = model.state(), model.state(), model.control()
    control.force[1::2, 2] = -1.25
    rest = a.position.astype(float)
    cells = model.particles.meshes[0].elements
    with sim.solvers.create_solver(name, model) as solver:
        dt = .001
        expected = reference_compression(rest, cells, control.force, dt)
        assert solver.step(a, out, control, dt=dt).status == sim.StepStatus.ACCEPTED
        np.testing.assert_allclose(out.position, expected, atol=2.e-7, rtol=0.)
        a, out = out, a
        for dt in (.001, .0005, .001):
            saved = a.position.copy()
            with sim.solvers.create_solver(name, model) as fresh:
                target = model.state()
                assert fresh.step(a, target, control, dt=dt).status == sim.StepStatus.ACCEPTED
            assert solver.step(a, out, control, dt=dt).status == sim.StepStatus.ACCEPTED
            np.testing.assert_array_equal(a.position, saved)
            np.testing.assert_array_equal(out.position, target.position)
            np.testing.assert_array_equal(out.velocity, target.velocity)
            a, out = out, a


@pytest.mark.parametrize("name", ["xpbd", "vbd"])
def test_drop_contact_impulse_and_recovery(device, name):
    model = cube("drop").finalize(device=device)
    a, out, control = model.state(), model.state(), model.control()
    cells = model.particles.meshes[0].elements
    mass = 1. / model.particles.model.inverse_mass.astype(float)
    ratios, impact = [], None
    tol = 1.e-8 if name == "vbd" else 1.e-6
    with sim.solvers.create_solver(name, model, tolerance=tol) as solver:
        for frame in range(120):
            receipt = solver.step(a, out, control, dt=.001)
            assert receipt.status == sim.StepStatus.ACCEPTED, (frame, receipt)
            contacts = receipt.diagnostics["contacts"]
            if contacts and impact is None:
                impact = frame + 1
                impulse = sum(c.normal_impulse for c in contacts)
                delta_p = mass @ (out.velocity[:, 2] - a.velocity[:, 2])
                assert impulse == pytest.approx(delta_p + .00981, abs=2.e-5)
            assert out.position[:, 2].min() >= -1.e-7
            edges = out.position[cells[:, 1:]] - out.position[cells[:, :1]]
            jac = np.linalg.det(edges) / .001
            assert jac.min() > 0
            ratios.append(jac.mean())
            a, out = out, a
    assert impact == 45
    assert .94 < min(ratios) < .99
    assert max(ratios[np.argmin(ratios):]) - min(ratios) > .01


@pytest.mark.parametrize("name", ["xpbd", "vbd"])
def test_rejected_inversion_does_not_poison_same_dt_retry(device, name):
    model = mesh("tet").finalize(device=device)
    a, out, u = model.state(), model.state(), model.control()
    u.force[3, 2] = -10000.
    with sim.solvers.create_solver(name, model) as solver:
        receipt = solver.step(a, out, u, dt=.001)
        assert receipt.status == sim.StepStatus.REJECTED
        assert "inverted" in receipt.diagnostics["report"].reason
        np.testing.assert_array_equal(a.position, model.state().position)
        u.force[3, 2] = 1.
        assert solver.step(a, out, u, dt=.001).status == sim.StepStatus.ACCEPTED
    with sim.solvers.create_solver(name, model) as fresh:
        target = model.state()
        assert fresh.step(a, target, u, dt=.001).status == sim.StepStatus.ACCEPTED
        np.testing.assert_array_equal(out.position, target.position)
        np.testing.assert_array_equal(out.velocity, target.velocity)


@pytest.mark.parametrize("name", ["xpbd", "vbd"])
def test_invalid_start_cannot_be_hidden_by_velocity(device, name):
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    builder.replicate(mesh("tet"), copy_count=2)
    model = builder.finalize(device=device)
    a, out, control = model.state(), model.state(), model.control()
    control.force[3, 2] = 1.
    a.position[7, 2], a.velocity[7, 2] = -.1, 200.
    out.position.fill(10.)
    out.velocity.fill(20.)
    before = a.copy()
    with sim.solvers.create_solver(name, model) as solver:
        receipt = solver.step(a, out, control, dt=.001)
        assert receipt.status == sim.StepStatus.REJECTED
        assert "world 1: invalid input: inverted" in receipt.diagnostics["report"].reason
        np.testing.assert_array_equal(a.position, before.position)
        np.testing.assert_array_equal(a.velocity, before.velocity)
        np.testing.assert_array_equal(out.position, 10.)
        np.testing.assert_array_equal(out.velocity, 20.)
        a.position[7, 2], a.velocity[7, 2] = .1, 0.
        assert solver.step(a, out, control, dt=.001).status == sim.StepStatus.ACCEPTED
        assert out.position[3, 2] > a.position[3, 2]


@pytest.mark.parametrize("name", ["xpbd", "vbd"])
def test_mesh_device_binding_is_explicit(name):
    model = mesh("tet").finalize(device="cuda:1")
    with pytest.raises(ValueError, match="cuda:0"):
        sim.solvers.create_solver(name, model)


def test_elastic_example_needs_no_newton_or_warp(device):
    """Run the public example in a fresh interpreter, including cold module imports."""
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "examples" / "elastic_mesh.py"
    code = """
import runpy
import sys

attempts = []
class BlockReferenceEngines:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('newton', 'warp'):
            attempts.append(name)
            raise ImportError(name)

sys.meta_path.insert(0, BlockReferenceEngines())
runpy.run_path(sys.argv[1])['run'](sys.argv[2])
assert not attempts, attempts
assert not {'warp', 'newton'}.intersection(sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", code, str(script), device],
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    for method in ("SolverXPBD", "SolverVBD"):
        assert f"{device} {method} step 20" in result.stdout


@pytest.mark.parametrize("name", ["xpbd", "vbd"])
def test_mesh_residual_reduction_checks_last_stripe_and_retry(device, name):
    # More than 64 elements, only the final cell inverts. A positive residual
    # from the first stripe must not hide failure in a later one.
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    x = np.vstack([TET + [i * .125, 0, 0] for i in range(66)])
    b.add_soft_mesh(x, np.arange(len(x)).reshape(-1, 4), **MATERIAL,
                    pinned=np.flatnonzero(np.arange(len(x)) % 4 != 3))
    model = b.finalize(device=device)
    a, out, u = model.state(), model.state(), model.control()
    with sim.solvers.create_solver(name, model) as solver:
        u.force[-1, 2] = -10000.
        out.position.fill(42.)
        failed = solver.step(a, out, u, dt=.001)
        assert failed.status == sim.StepStatus.REJECTED
        assert "inverted" in failed.diagnostics["report"].reason
        np.testing.assert_array_equal(out.position, 42.)
        u.force[-1, 2] = 1.
        accepted = solver.step(a, out, u, dt=.001)
        assert accepted.status == sim.StepStatus.ACCEPTED
        assert out.position[-1, 2] > a.position[-1, 2]


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["xpbd", "vbd"])
def test_iteration_graph_matches_direct_after_retry_dt_change_and_ground(name):
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    b = mesh("tet")
    b.add_ground_plane(height=-.5)
    model = b.finalize(device="cuda:0")
    traces = []
    for enabled in (False, True):
        a, out, u = model.state(), model.state(), model.control()
        trace = []
        with sim.solvers.create_solver(name, model, cuda_graph=enabled) as solver:
            for i, dt in enumerate((.001, .001, .002, .002, .001)):
                u.force[3, 2] = -10000. if i == 0 else i
                receipt = solver.step(a, out, u, dt=dt)
                if i == 0:
                    assert receipt.status == sim.StepStatus.REJECTED
                    np.testing.assert_array_equal(a.position, model.state().position)
                    continue
                assert receipt.status == sim.StepStatus.ACCEPTED
                report = receipt.diagnostics["report"]
                a, out = out, a
                trace.append((a.position.copy(), a.velocity.copy(), report.iterations, report.max_residual))
        traces.append(trace)
    for left, right in zip(*traces, strict=True):
        for x, y in zip(left, right, strict=True):
            np.testing.assert_array_equal(x, y)


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["xpbd", "vbd"])
def test_packed_graph_reuses_banks_and_reports_failed_world(name):
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_conditional_graph_supported():
        pytest.skip("requires native conditional graphs")
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.replicate(mesh("tet"), copy_count=8)
    model = b.finalize(device="cuda:0")
    with sim.solvers.create_solver(name, model, cuda_graph=True) as solver:
        batch = solver.batch_execution(timestep=.001)
        batch.enable_device_publication()
        assert batch.prepare_mesh_graph() == "step"
        batch.enqueue_steps(1)
        batch.synchronize()
        state = batch.read_state().position.copy()
        u = model.control()
        u.force[-1, 2] = -10000.
        batch.set_control(u)
        batch.enqueue_steps(1)
        with pytest.raises(sim.BatchRejected, match="world 7: inverted"):
            batch.synchronize()
        batch.discard_pending()
        np.testing.assert_array_equal(batch.read_state().position, state)
        u.force[-1, 2] = 0.5
        batch.set_control(u)
        batch.enqueue_steps(1)
        batch.synchronize()
        current = batch.read_state().position
        np.testing.assert_array_equal(current[:-4], state[:-4])
        assert current[-1, 2] != state[-1, 2]


@pytest.mark.parametrize("name", ["xpbd", "vbd"])
def test_packed_worlds_stop_independently_and_reject_atomically(device, name):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.replicate(mesh("tet"), copy_count=8)
    model = b.finalize(device=device)
    a, out, u = model.state(), model.state(), model.control()
    single = mesh("tet").finalize(device=device)
    reference = []
    from contextlib import ExitStack
    with ExitStack() as stack:
        solo = [stack.enter_context(sim.solvers.create_solver(name, single)) for _ in range(8)]
        prev = [single.state() for _ in range(8)]
        for frame in range(4):
            for world in range(8):
                src, dst, load = prev[world], single.state(), single.control()
                load.force[3, 2] = world*.4 if frame < 2 else 0.
                assert solo[world].step(src, dst, load, dt=.002).status == sim.StepStatus.ACCEPTED
                prev[world] = dst
            reference.append((np.vstack([s.position for s in prev]), np.vstack([s.velocity for s in prev])))
    with sim.solvers.create_solver(name, model, cuda_graph=device.startswith("cuda")) as packed:
        assert packed._backend._packed
        u.force[-1, 2] = -10000.
        out.position.fill(123.)
        failed = packed.step(a, out, u, dt=.001)
        assert failed.status == sim.StepStatus.REJECTED
        assert "world 7: inverted" in failed.diagnostics["report"].reason
        np.testing.assert_array_equal(out.position, 123.)
        for frame, (q, v) in enumerate(reference):
            u.force[3::4, 2] = np.arange(8)*.4 if frame < 2 else 0.
            assert packed.step(a, out, u, dt=.002).status == sim.StepStatus.ACCEPTED
            a, out = out, a
            np.testing.assert_array_equal(a.position, q)
            np.testing.assert_array_equal(a.velocity, v)
    b.add_ground_plane(height=-.1)
    grounded = b.finalize(device=device)
    with sim.solvers.create_solver(name, grounded) as separate:
        assert not separate._backend._packed
        assert separate.step(grounded.state(), grounded.state(), grounded.control(), dt=.001).status == sim.StepStatus.ACCEPTED


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["xpbd", "vbd"])
def test_device_publication_is_transactional(name, monkeypatch):
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.replicate(mesh("tet"), copy_count=8)
    model = b.finalize(device="cuda:0")
    initial = model.state()
    control = model.control()
    buf = tx.empty(len(initial.position), tx.vec3f, device="cuda:0")
    with sim.solvers.create_solver(name, model, cuda_graph=True) as solver:
        batch = solver.batch_execution(timestep=.001)
        batch.enable_device_publication()

        def check(expected):
            for field, array in (("particle_position", expected.position), ("particle_velocity", expected.velocity)):
                batch.copy_particle_field_into(field, buf)
                np.testing.assert_array_equal(buf.numpy(), array)
                np.testing.assert_array_equal(batch.read_field(field), array)

        check(initial)
        control.force[-1, 2] = -10000.
        batch.set_control(control)
        batch.enqueue_steps(2)
        with pytest.raises(sim.BatchRejected, match="world 7"):
            batch.synchronize()
        check(initial)
        batch.discard_pending()
        control.force[3::4, 2] = .5
        batch.set_control(control)
        batch.enqueue_steps(2)
        check(initial)
        batch.discard_pending()
        check(initial)
        # Neither stepping nor writing a CUDA destination may stage an XYZ array on the host.
        read, upload = tx.CudaArray.to_numpy, tx.CudaArray.copy_from

        def guard(fn):
            def checked(array, *args, **kwargs):
                assert tuple(array.shape) != initial.position.shape
                return fn(array, *args, **kwargs)
            return checked

        with monkeypatch.context() as patch:
            patch.setattr(tx.CudaArray, "to_numpy", guard(read))
            patch.setattr(tx.CudaArray, "copy_from", guard(upload))
            batch.enqueue_steps(2)
            batch.synchronize()
            batch.copy_particle_field_into("particle_velocity", buf)
        expected = batch.read_state()
        assert expected.position[-1, 2] > initial.position[-1, 2]
        check(expected)
        batch.reset(np.arange(8) == 0)
        expected.position[:4] = initial.position[:4]
        expected.velocity[:4] = initial.velocity[:4]
        check(expected)
        with pytest.raises(ValueError):
            batch.copy_particle_field_into("particle_velocity", tx.empty(2, tx.vec3f, device="cuda:0"))


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["xpbd", "vbd"])
def test_prepared_floor_reuses_storage_without_retaining_impulses(name, monkeypatch):
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    from phymeo.backends._particle_contact_plan import ContactSweep

    builder = cube("drop")
    builder.set_particle_contact_material(friction=.3, restitution=.2)
    model = builder.finalize(device="cuda:0")

    def trace(prepared, graph=False):
        with sim.solvers.create_solver(name, model, cuda_graph=graph) as solver:
            state = model.state()
            state.position[:, 2] -= .01
            state.velocity[:] = [.1, 0, -.2]
            out = model.state()
            control = model.control()
            results = []
            for _ in range(3):
                receipt = solver.step(state, out, control, dt=.001)
                assert receipt.status == sim.StepStatus.ACCEPTED
                cached = solver._backend._worlds[0].backend._workspace.contact._floor_response
                assert (cached is not None) == prepared
                results.append((out.position.copy(), out.velocity.copy(), receipt.diagnostics["contacts"]))
                state, out = out, state
            assert results[0][2]
            return results

    cached = trace(True)
    for actual, reference in zip(trace(True, graph=True), cached, strict=True):
        np.testing.assert_array_equal(actual[0], reference[0])
        np.testing.assert_array_equal(actual[1], reference[1])
        assert actual[2] == reference[2]
    monkeypatch.setattr(ContactSweep, "prepare_floor", lambda *_: None)
    for actual, reference in zip(cached, trace(False), strict=True):
        np.testing.assert_array_equal(actual[0], reference[0])
        np.testing.assert_array_equal(actual[1], reference[1])
        assert actual[2] == reference[2]


@pytest.mark.parametrize("kind", ["sheet", "tet"])
def test_vbd_rest_timestep_planning(device, kind):
    model = mesh(kind).finalize(device=device)
    with sim.solvers.SolverVBD(model) as solver:
        with pytest.raises(ValueError):
            solver.recommended_substeps(0)
        assert solver.recommended_substeps(.0001) == 1
        parts = solver.recommended_substeps(.02)
        assert parts > 1
        assert solver.recommended_substeps(.02 / parts) == 1
        batch = solver.batch_execution(timestep=.02 / parts)
        batch.enqueue_steps(parts)
        batch.synchronize()
        assert batch.stamps[0].tick == parts
        np.testing.assert_allclose(batch.read_state().position, model.state().position, atol=1.e-7)


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["xpbd", "vbd"])
def test_elastic_conditional_graph_stops_once_and_retries(name, monkeypatch):
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_conditional_graph_supported():
        pytest.skip("requires native conditional graphs")
    model = mesh("tet").finalize(device="cuda:0")
    a, out, u = model.state(), model.state(), model.control()
    reads = []
    original = tx.CudaArray.to_numpy

    def read(buf, *args, **kwargs):
        reads.append(buf.shape)
        return original(buf, *args, **kwargs)

    with sim.solvers.create_solver(name, model, iterations=3, tolerance=0., cuda_graph=True) as solver:
        u.force[3, 2] = 1.
        out.position.fill(9.)
        with monkeypatch.context() as patch:
            patch.setattr(tx.CudaArray, "to_numpy", read)
            receipt = solver.step(a, out, u, dt=.001)
        assert receipt.status == sim.StepStatus.REJECTED
        report = receipt.diagnostics["report"]
        assert report.iterations == 3 and "budget" in report.reason
        assert reads.count((3,)) == 1
        np.testing.assert_array_equal(out.position, 9.)
        u.force[3, 2] = -np.finfo(np.float32).max
        receipt = solver.step(a, out, u, dt=.001)
        assert receipt.status == sim.StepStatus.REJECTED
        assert "prediction" in receipt.diagnostics["report"].reason
        np.testing.assert_array_equal(out.position, 9.)
        u.force[3, 2] = 1.
        retry = solver.step(a, out, u, dt=.001)
        assert retry.diagnostics["report"] == report


@pytest.mark.cuda
def test_elastic_graph_without_conditional_nodes(monkeypatch):
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setattr(tx.cuda, "is_conditional_graph_supported", lambda: False)
    model = mesh("tet").finalize(device="cuda:0")
    with sim.solvers.SolverXPBD(model, cuda_graph=True) as solver:
        u = model.control()
        u.force[3, 2] = 1.
        out = model.state()
        result = solver.step(model.state(), out, u, dt=.001)
        assert result.status == sim.StepStatus.ACCEPTED
        assert out.position[-1, 2] > model.state().position[-1, 2]
        assert solver._backend._worlds[0].backend._workspace.solve_step is None


@pytest.mark.cuda
def test_large_mixed_xpbd_last_stripe_inversion():
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_cloth_mesh(SHEET, TRIS, thickness=.01, pinned=(0, 1), bending_stiffness=.01, **MATERIAL)
    x = (TET[None] + np.arange(4097)[:, None, None] * [.125, 0, 0]).reshape(-1, 3)
    b.add_soft_mesh(x, np.arange(len(x)).reshape(-1, 4), **MATERIAL,
                    pinned=np.flatnonzero(np.arange(len(x)) % 4 != 3))
    model = b.finalize(device="cuda:0")
    a, out, u = model.state(), model.state(), model.control()
    with sim.solvers.SolverXPBD(model, cuda_graph=True) as solver:
        u.force[-1, 2] = -10000.
        rejected = solver.step(a, out, u, dt=.001)
        assert rejected.status == sim.StepStatus.REJECTED
        assert "inverted" in rejected.diagnostics["report"].reason
        u.force[-1, 2] = 1.
        u.force[3, 2] = .1
        accepted = solver.step(a, out, u, dt=.001)
        assert accepted.status == sim.StepStatus.ACCEPTED
        assert out.position[-1, 2] > a.position[-1, 2]
        assert out.position[3, 2] > a.position[3, 2]


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["xpbd", "vbd"])
def test_banked_graph_contacts_follow_acceptance(name, monkeypatch):
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_conditional_graph_supported():
        pytest.skip("requires conditional graphs")
    b = sim.ModelBuilder(gravity=(0, 0, -9.81))
    b.add_cloth_mesh(SHEET, TRIS, thickness=.01, **MATERIAL)
    b.add_ground_plane()
    model = b.finalize(device="cuda:0")
    control = model.control()
    control.force[:, 0] = .01
    with sim.solvers.create_solver(name, model) as direct:
        expected = []
        a, out = model.state(), model.state()
        for _ in range(4):
            receipt = direct.step(a, out, control, dt=.001)
            assert receipt.status == sim.StepStatus.ACCEPTED
            expected.append((out.position.copy(), out.velocity.copy(), receipt.diagnostics["contacts"]))
            a, out = out, a
    assert expected[0][2]
    with sim.solvers.create_solver(name, model, cuda_graph=True) as solver:
        batch = solver.batch_execution(timestep=.001)
        batch.enable_device_publication()
        assert batch.prepare_mesh_graph() == "step"
        batch.set_control(control)
        packet_reads = []
        original = tx.CudaArray.to_numpy

        def trace(buf, *args, **kwargs):
            if buf.shape == (4, 6):
                packet_reads.append(buf.device_ptr)
            return original(buf, *args, **kwargs)

        monkeypatch.setattr(tx.CudaArray, "to_numpy", trace)
        batch.enqueue_steps(1)
        assert batch.read_contacts() == ()
        batch.synchronize()
        batch.reset(np.array([False]))
        batch.enqueue_steps(2)
        assert not packet_reads
        assert batch.read_contacts() == batch.read_contacts() == expected[0][2]
        assert len(packet_reads) == 1
        batch.discard_pending()
        np.testing.assert_array_equal(batch.read_state().position, expected[0][0])
        for steps, idx in [(2, 2), (1, 3)]:
            batch.enqueue_steps(steps, execution_mode="cuda_graph")
            batch.synchronize()
            q, v, rows = expected[idx]
            actual = batch.read_state()
            np.testing.assert_array_equal(actual.position, q)
            np.testing.assert_array_equal(actual.velocity, v)
            assert batch.read_contacts() == rows
        assert len(packet_reads) == 3
        bad = model.control()
        bad.force[:, 2] = -np.finfo(np.float32).max
        batch.set_control(bad)
        stamps = batch.stamps
        batch.enqueue_steps(1)
        with pytest.raises(sim.BatchRejected):
            batch.synchronize()
        batch.discard_pending()
        assert batch.stamps == stamps
        assert batch.read_contacts() == expected[-1][2]
        np.testing.assert_array_equal(batch.read_state().position, expected[-1][0])
        batch.reset()
        assert batch.read_contacts() == ()
        batch.set_control(control)
        batch.enqueue_steps(1)
        batch.synchronize()
        assert batch.read_contacts() == expected[0][2]
        np.testing.assert_array_equal(batch.read_state().velocity, expected[0][1])
