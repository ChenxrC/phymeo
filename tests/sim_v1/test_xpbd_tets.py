"""CUDA tetrahedral specialization must agree with the general elastic solver."""

import numpy as np
import pytest

from phymeo import sim

pytestmark = pytest.mark.cuda


def _scene(count, poisson):
    # Dyadic rest shapes include duplicates, a skew cell, and separate free
    # tips. The last tip is outside the probe prefix and has its own multiplier.
    base = np.array([[0., 0., 0.], [.125, 0., 0.], [0., .125, 0.], [0., 0., .125]])
    vertices = base + np.arange(count)[:, None, None] * [.25, 0., 0.]
    vertices[-1, 3, 1] = .03125
    cells = np.arange(count*4).reshape(-1, 4)
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    builder.add_soft_mesh(vertices.reshape(-1, 3), cells, pinned=cells[:, :3].ravel(),
                          density=1000., young_modulus=32000., poisson_ratio=poisson)
    return builder.finalize(device="cuda:0")


def _trace(model, graph, tolerance):
    a, out, control = model.state(), model.state(), model.control()
    trace = []
    with sim.solvers.SolverXPBD(model, cuda_graph=graph, iterations=3, tolerance=tolerance) as solver:
        for first, last in [(40., -30000.), (0., 90.), (40., 90.), (0., 0.)]:
            control.force[3, 2] = first
            control.force[-1, 2] = last
            out.position.fill(42.)
            out.velocity.fill(43.)
            result = solver.step(a, out, control, dt=.002)
            report = result.diagnostics["report"]
            trace.append((report, out.position.copy(), out.velocity.copy()))
            if report.accepted:
                a, out = out, a
            else:
                np.testing.assert_array_equal(out.position, 42.)
                np.testing.assert_array_equal(out.velocity, 43.)
    return trace


@pytest.mark.parametrize("count,poisson,tolerance", [(8193, .3, 0.), (13, 0., 1.e-5)])
def test_uniform_tetrahedra_match_all_rows(monkeypatch, count, poisson, tolerance):
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    from phymeo.backends._elastic_elements import StrainProjection

    model = _scene(count, poisson)
    with monkeypatch.context() as patch:
        patch.setattr(StrainProjection, "_uniform_tets", lambda *_: False)
        full = _trace(model, False, tolerance)
    assert "inverted" in full[0][0].reason
    if tolerance == 0.:
        for report, _, _ in full[1:3]:
            assert report.iterations == 3 and "budget" in report.reason
    assert full[-1][0].accepted
    for graph in (False, True):
        optimized = _trace(model, graph, tolerance)
        for actual, reference in zip(optimized, full, strict=True):
            assert actual[0] == reference[0]
            np.testing.assert_array_equal(actual[1], reference[1])
            np.testing.assert_array_equal(actual[2], reference[2])
