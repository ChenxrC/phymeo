"""FP64 TYX contact sweeps, shared generalized velocity and solver scratch."""

import numpy as np
import pytest

from phymeo import sim


def _rows(count, reverse=False):
    # Consecutive witnesses share flexible nodes and rigid velocity columns.
    rng = np.random.default_rng(913)
    nv = 5
    weights = np.linspace(.6, 1.3, count+2)
    inverse = np.diag(np.linspace(.01, .035, nv))
    rows = []
    for i in range(count):
        nodes = np.arange(i, i+1+i%3)
        if reverse:
            nodes = count+1-nodes
        w = np.arange(1, len(nodes)+1, dtype=float)
        w /= w.sum()
        n = np.array([0., 0., 1.])
        j = rng.normal(size=(3, nv))
        mobility = j @ inverse @ j.T + np.eye(3) * ((w*w) @ weights[nodes])
        rows.append((None, None, nodes, w, n, j, mobility, 0., .4, np.zeros(3)))
    particles = rng.normal(size=(len(weights), 3))
    particles[:, 2] += 1.
    return rows, inverse, weights, rng.normal(size=nv)*.01, particles, np.zeros(nv)


def _reference(rows, inverse, weights, velocity, particles, total):
    for k in range(10):
        for _, _, ids, w, n, jac, m, _, mu, p in rows:
            rel = jac @ velocity - w @ particles[ids]
            normal = max(0., p@n - (rel@n)/(n@m@n))
            new = n*normal
            if k >= 2:
                slip = rel + m @ (new - n*(p@n))
                trial = p - slip / np.trace(m)
                tangent = trial - n*(trial@n)
                new += tangent * min(1., mu*normal / max(1.e-30, np.linalg.norm(tangent)))
            delta = new-p
            p[:] += delta
            effort = jac.T @ delta
            velocity += inverse @ effort
            total += effort
            particles[ids] -= (weights[ids]*w)[:, None]*delta


@pytest.mark.parametrize("device,graph", [
    ("cpu", False), pytest.param("cuda:0", False, marks=pytest.mark.cuda),
    pytest.param("cuda:0", True, marks=pytest.mark.cuda),
])
def test_rigid_sweeps_shared_axes_reuse_and_resize(device, graph):
    tx = pytest.importorskip("tyx")
    if device != "cpu" and not tx.cuda.is_available():
        pytest.skip("CUDA required")
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_cloth_mesh([[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.]], [[0, 1, 2]],
                     thickness=.01, young_modulus=3000., density=1000., poisson_ratio=.3)
    model = b.finalize(device=device)
    with sim.solvers.SolverXPBD(model, cuda_graph=graph) as solver:
        assert solver.step(model.state(), model.state(), model.control(), dt=.001).status == sim.StepStatus.ACCEPTED
        domain = solver._backend
        work = domain._worlds[0].backend._workspace
        last = None
        for count in (32, 33, 33, 97, 12):
            reverse = last is not None and last.key[0] == count
            expected = _rows(count, reverse)
            actual = _rows(count, reverse)
            _reference(*expected)
            domain.project_rigid(*actual, 10, 2)
            block = work._rigid_block
            assert (block.graph is not None) is graph
            assert block.sparse == (count > 32)
            if last is not None and last.key == block.key:
                assert last is block
            last = block
            for result, reference in zip(actual[3:], expected[3:], strict=True):
                np.testing.assert_allclose(result, reference, rtol=1.e-10, atol=1.e-12)
            np.testing.assert_allclose([r[9] for r in actual[0]], [r[9] for r in expected[0]],
                                       rtol=1.e-10, atol=1.e-12)

        # Nearly redundant sliding contacts converge too slowly with 100
        # sequential sweeps. Symmetry fixes the exact split of the load.
        # Eight contacts fill all 24 rows of the cooperative CUDA solve.
        for count in (2, 4, 8):
            for speed in (.6, -.6):
                rows = [(None, None, np.array([i]), np.ones(1), np.array([0., 0., 1.]),
                         np.eye(3), 1.01*np.eye(3), 0., .4, np.zeros(3)) for i in range(count)]
                velocity = np.zeros(3)
                particles = np.array([[speed, 0., 1.]]*count)
                remaining = domain.project_rigid(rows, np.eye(3), np.full(count, .01), velocity,
                                                 particles, np.zeros(3), 100, 16)
                assert remaining == 0
                expected_load = np.array([np.copysign(.4, speed), 0., 1.])/(count+.01)
                for row in rows:
                    np.testing.assert_allclose(row[9], expected_load, atol=1.e-10, rtol=0.)
                np.testing.assert_allclose(particles[:, 2], velocity[2], atol=1.e-11, rtol=0.)
