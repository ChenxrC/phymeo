"""Independent arithmetic checks for saved moving M16 cone cancellation."""

import json
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

if find_spec("tyx") is None:
    pytest.skip("optional tyx package is not installed", allow_module_level=True)

import tyx as tx

from phymeo.backends.mujoco_tyx._elliptic_contact import EllipticContactWorkspace
from phymeo.backends.mujoco_tyx._elliptic_dynamics_kernels import (
    center,
    residuals,
    scalar_cost_precise,
    scalar_hessian_precise,
)
from phymeo.backends.mujoco_tyx._elliptic_precision import scalar_force_precise

CASES = json.loads((Path(__file__).parent.parent / "fixtures/m16_cone_cancellation.json").read_text())


def oracle(r, d, friction, mu):
    r, d, friction = (np.asarray(x, dtype=float) for x in (r, d, friction))
    n = r[0] * mu
    u = r[1:] * friction
    t = np.linalg.norm(u)
    if n >= mu * t or (t <= 0 and n >= 0):
        return np.zeros(3), np.zeros((3, 3)), 0.0, 0
    if mu * n + t <= 0 or (t <= 0 and n < 0):
        return -d * r, np.diag(d), 0.5 * np.dot(d * r, r), 1
    dm = d[0] / (mu * mu * (1 + mu * mu))
    delta = n - mu * t
    fn = -dm * delta * mu
    f = np.r_[fn, -fn / t * u * friction]
    h = np.empty((3, 3))
    h[0, 0] = dm * mu * mu
    h[0, 1:] = h[1:, 0] = -dm * mu * mu * u / t * friction
    for i in range(2):
        for j in range(2):
            term = mu * n / t * (u[i] / t) * (u[j] / t)
            if i == j:
                term += mu * mu - mu * n / t
            h[i + 1, j + 1] = dm * friction[i] * friction[j] * term
    return f, h, 0.5 * dm * delta * delta, 4


@pytest.mark.tyx
@pytest.mark.parametrize("index", range(8))
def test_saved_near_cone_force_precision(tyx_mode, tmp_path, index):
    case = CASES[index]
    r, d, f, mu = (np.asarray([case[k]], np.float32) for k in ["residual", "D", "friction", "mu"])
    expected = oracle(r[0], d[0], f[0], float(mu[0]))
    with EllipticContactWorkspace(1, mode=tyx_mode, cache_root=tmp_path) as work:
        out = work.evaluate(r, d, f, mu, np.ones(1, np.int32)).read()
    assert out["status"][0] == 0
    assert out["state"][0] == expected[3]
    np.testing.assert_allclose(out["force"][0], expected[0], rtol=2e-7, atol=1e-9)
    np.testing.assert_allclose(out["hessian"][0], expected[1], rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(out["cost"][0], expected[2], rtol=2e-7, atol=1e-10)


def unit_inputs(normal=1.0, mu=1.0):
    return (
        np.array([[normal, 1.0, 0.0]], np.float32),
        np.array([[1.0, 1 / mu**2, 1 / mu**2]], np.float32),
        np.ones((1, 2), np.float32),
        np.array([mu], np.float32),
        np.ones(1, np.int32),
    )


@pytest.mark.tyx
@pytest.mark.parametrize(
    "normal,mu,tail,state",
    [(1, 1, -2e-8, 4), (1, 1, 2e-8, 0), (-4, 0.5, -1e-7, 1), (-4, 0.5, 1e-7, 4)],
)
def test_low_lane_changes_cone_region(tyx_mode, tmp_path, normal, mu, tail, state):
    inputs = unit_inputs(normal, mu)
    low = np.array([[tail, 0, 0]], np.float32)
    expected = oracle(inputs[0][0].astype(float) + low[0], inputs[1][0], inputs[2][0], mu)
    assert expected[3] == state
    with EllipticContactWorkspace(1, mode=tyx_mode, cache_root=tmp_path) as work:
        out = work.evaluate(*inputs, residual_low=low).read()
    assert out["status"][0] == 0
    assert out["state"][0] == state
    np.testing.assert_allclose(out["force"][0], expected[0], rtol=2e-7, atol=1e-12)
    np.testing.assert_allclose(out["hessian"][0], expected[1], rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(out["cost"][0], expected[2], rtol=3e-7, atol=1e-20)


@pytest.mark.tyx
def test_optional_low_lane_never_reuses_old_tail(tyx_mode, tmp_path):
    inputs = unit_inputs()
    with EllipticContactWorkspace(1, mode=tyx_mode, cache_root=tmp_path) as work:
        first = work.evaluate(*inputs, residual_low=np.array([[-2e-8, 0, 0]], np.float32))
        assert first.read()["state"][0] == 4
        second = work.evaluate(*inputs)
        assert second.read()["state"][0] == 0
        np.testing.assert_array_equal(second.read()["force"], 0)
        with pytest.raises(RuntimeError, match="expired"):
            first.read()


@pytest.mark.tyx
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_low_lane_is_invalid(tyx_mode, tmp_path, bad):
    with EllipticContactWorkspace(1, mode=tyx_mode, cache_root=tmp_path) as work:
        out = work.evaluate(*unit_inputs(), residual_low=np.array([[bad, 0, 0]], np.float32)).read()
        assert out["status"][0] != 0
        assert out["state"][0] == -1
        np.testing.assert_array_equal(out["force"], 0)
        np.testing.assert_array_equal(out["hessian"], 0)


@pytest.mark.parametrize("bad", [np.zeros((1, 2), np.float32), np.zeros((1, 3), np.float64)])
def test_low_lane_schema_rejection_invalidates_result(tmp_path, bad):
    with EllipticContactWorkspace(1, mode="interpret", cache_root=tmp_path) as work:
        first = work.evaluate(*unit_inputs())
        with pytest.raises(ValueError, match="shape/dtype"):
            work.evaluate(*unit_inputs(), residual_low=bad)
        with pytest.raises(RuntimeError, match="expired"):
            first.read()


@pytest.mark.tyx
def test_center_and_residual_keep_low_lanes(tyx_mode, tmp_path):
    smooth = np.array([[10000, 0.25, -3]], np.float32)
    smooth_low = np.array([[1e-4, -3e-9, 2e-8]], np.float32)
    jac = np.array([[[1, 0.2, 0.3], [-0.125, 0.7, 0.13], [0.5, -0.3, 1]]], np.float32)
    sj = np.array([[[0.2, -0.5, 0.11]]], np.float32)
    aref = np.array([[0.3, 0.4, 0.5]], np.float32)
    sa = np.array([[0.25]], np.float32)
    values = [
        np.ones(1, np.int32),
        np.ones(1, np.int32),
        smooth,
        smooth_low,
        jac,
        aref,
        sj,
        sa,
        np.zeros((1, 3), np.float32),
        np.zeros((1, 3), np.float32),
        np.zeros((1, 1), np.float32),
        np.zeros((1, 1), np.float32),
        np.zeros((1, 3), np.float32),
        np.zeros((1, 3), np.float32),
        np.zeros(1, np.int32),
    ]
    with closing(
        tx.Runtime(backend="cuda" if tyx_mode == "cuda" else "cpu", cache_root=tmp_path)
    ) as runtime:
        with runtime.activate():
            arrays = [tx.cuda.array(x) for x in values] if tyx_mode == "cuda" else values
            try:
                center(1, 3, 1, 1, *arrays, mode=tyx_mode)
                runtime.sync()

                def get(x):
                    return x.to_numpy() if tyx_mode == "cuda" else x.copy()

                ch, cl, sh, sl = (get(x) for x in arrays[8:12])
                expected = aref.astype(float) - np.einsum(
                    "cij,cj->ci", jac.astype(float), smooth.astype(float) + smooth_low
                )
                scalar_expected = sa.astype(float) - np.einsum(
                    "cij,cj->ci", sj.astype(float), smooth.astype(float) + smooth_low
                )
                np.testing.assert_allclose(ch.astype(float) + cl, expected, atol=1e-9, rtol=0)
                np.testing.assert_allclose(
                    sh.astype(float) + sl, scalar_expected, atol=1e-9, rtol=0
                )
                assert np.max(np.abs(ch.astype(float) - expected)) > 5e-5
                residuals(
                    1,
                    3,
                    1,
                    arrays[0],
                    arrays[4],
                    arrays[8],
                    arrays[9],
                    arrays[12],
                    arrays[13],
                    arrays[5],
                    arrays[3],
                    mode=tyx_mode,
                )
                runtime.sync()
                np.testing.assert_allclose(
                    get(arrays[5]).astype(float) + get(arrays[3]), -expected, atol=1e-9, rtol=0
                )
            finally:
                if tyx_mode == "cuda":
                    for value in arrays:
                        value.free()


@tx.kernel
def scalar_boundary_kernel(
    r: tx.ndarray(tx.f32, 1), low: tx.ndarray(tx.f32, 1), out: tx.ndarray(tx.f32, 2)
):
    for i in tx.range(4):
        out[i, 0] = scalar_force_precise(r[i], low[i], 1.0, 1.0, 1)
        out[i, 1] = scalar_hessian_precise(r[i], low[i], 1.0, 1.0, 1)
        out[i, 2] = scalar_cost_precise(r[i], low[i], 1.0, 1.0, 1)


@pytest.mark.tyx
def test_scalar_loss_boundary_uses_tail(tyx_mode, tmp_path):
    r = np.array([1, 1, -1, -1], np.float32)
    low = np.array([2e-8, -2e-8, -2e-8, 2e-8], np.float32)
    out = np.zeros((4, 3), np.float32)
    with closing(
        tx.Runtime(backend="cuda" if tyx_mode == "cuda" else "cpu", cache_root=tmp_path)
    ) as runtime:
        with runtime.activate():
            arrays = (
                [tx.cuda.array(x) for x in (r, low, out)] if tyx_mode == "cuda" else [r, low, out]
            )
            try:
                scalar_boundary_kernel(*arrays, mode=tyx_mode)
                runtime.sync()
                if tyx_mode == "cuda":
                    out = arrays[2].to_numpy()
            finally:
                if tyx_mode == "cuda":
                    for value in arrays:
                        value.free()
    np.testing.assert_array_equal(out[:, 1], [0, 1, 0, 1])
    full = r.astype(float) + low
    np.testing.assert_allclose(out[:, 0], np.clip(-full, -1, 1), atol=3e-8, rtol=0)
    np.testing.assert_allclose(
        out[:, 2], np.where(np.abs(full) > 1, np.abs(full) - 0.5, 0.5 * full**2), atol=3e-8, rtol=0
    )


@pytest.mark.tyx
def test_contact_row_permutation_preserves_response(tyx_mode, tmp_path):
    inputs = [
        np.array([case[key] for case in CASES], np.float32)
        for key in ["residual", "D", "friction", "mu"]
    ]
    eligible = np.ones(8, np.int32)
    permutation = np.array([7, 0, 6, 1, 5, 2, 4, 3])
    with EllipticContactWorkspace(8, mode=tyx_mode, cache_root=tmp_path) as work:
        original = work.evaluate(*inputs, eligible).read()
        shuffled = work.evaluate(*(x[permutation] for x in inputs), eligible).read()
    for key in original:
        np.testing.assert_array_equal(shuffled[key], original[key][permutation])
