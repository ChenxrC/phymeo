"""Replay the 36-row mixed face that stalled in Panda world 4031 at physical step 257."""

import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = [
    pytest.mark.musa,
    pytest.mark.skipif(os.environ.get("PHYMEO_TEST_MUSA") != "1", reason="requires a MUSA GPU"),
]
FIXTURE = Path(__file__).parent.parent / "fixtures/panda_pickup_mixed/world-4031-attempt-257.npz"
NV, ROWS, CAPACITY, BUDGET = 22, 36, 256, 100
TOL = float(np.float32(2e-5))


def _solve(inputs, cache):
    from phymeo.backends.mujoco_tyx._constraint_solver import solve
    from phymeo.backends.tyx_musa.compiler import MusaKernel
    from phymeo.backends.tyx_musa.runtime import MusaRuntime

    arrays = {k: inputs[k] for k in ("mass", "applied", "passive", "bias", "counts")}
    arrays["efc_data"] = np.zeros((CAPACITY, 14), np.float32)
    arrays["efc_data"][:ROWS] = inputs["efc_data"]
    arrays["efc_data"][:, 9:11] = 0  # Force and gradient are solver outputs.
    arrays["efc_J"] = np.zeros((CAPACITY, NV), np.float32)
    arrays["efc_J"][:ROWS] = inputs["efc_jacobian"]
    for name in ("physical_factor", "face_matrix", "face_factor"):
        arrays[name] = np.zeros((NV, NV), np.float32)
    for name in ("mass_work", "smooth_acc", "face_rhs", "face_forward", "trial_acc",
                 "constraint", "total_applied", "physical_acc"):
        arrays[name] = np.zeros(NV, np.float32)
    for name in ("trial_force", "previous_force"):
        arrays[name] = np.zeros(CAPACITY, np.float32)
    for name in ("working", "previous_working"):
        arrays[name] = np.zeros(CAPACITY, np.int32)
    arrays["free_ids"] = np.zeros(NV, np.int32)
    arrays["diagnostics"] = np.zeros(10, np.float32)
    arrays["status"] = np.asarray(0, np.int32)

    with MusaRuntime(0) as device:
        info = device.report()
        assert "S4000" in info["device_name"]
        kernel = MusaKernel(solve, cache_root=cache, arch=info["arch"])
        buffers = {k: device.from_numpy(np.ascontiguousarray(v[None])) for k, v in arrays.items()}
        ordered_buffers = [buffers[name] for name in tuple(solve.signature)[5:]]
        device.launch(kernel, 1, NV, CAPACITY, BUDGET, TOL, *ordered_buffers)
        device.synchronize()
        assert device.report()["completed_kernels"] - info["completed_kernels"] == 1
        return {k: buffers[k].to_numpy()[0]
                for k in ("efc_data", "physical_acc", "constraint", "diagnostics", "status")}


def test_stalled_pickup_face_passes_physical_mass_and_box_kkt(tmp_path):
    with np.load(FIXTURE, allow_pickle=False) as data:
        a = dict(data)
    shapes = dict(mass=(NV, NV), bias=(NV,), passive=(NV,), applied=(NV,), counts=(3,),
                  efc_data=(ROWS, 14), efc_jacobian=(ROWS, NV))
    assert set(a) == set(shapes)
    for name, array in a.items():
        assert array.shape == shapes[name]
        assert array.dtype == (np.int32 if name == "counts" else np.float32)
        assert np.isfinite(array).all()
    assert a["counts"][2] == ROWS
    result = _solve(a, tmp_path)
    diag = result["diagnostics"]
    assert result["status"] == 0 and np.isfinite(diag).all()
    assert diag[6] == 1 and diag[4] == ROWS and 0 < diag[0] <= diag[7] == BUDGET
    assert diag[3] == 0 and diag[1] <= TOL and diag[8] <= TOL

    rows = result["efc_data"][:ROWS]
    np.testing.assert_array_equal(rows[:, :9], a["efc_data"][:, :9])
    np.testing.assert_array_equal(rows[:, 11:], a["efc_data"][:, 11:])
    ref, reg, lo, hi, force, stored_grad, upper = rows[:, [3, 4, 7, 8, 9, 10, 12]].T
    assert np.isfinite(force).all() and np.isfinite(stored_grad).all()
    assert np.all(force >= lo) and np.all((upper == 0) | (force <= hi))
    at_lo, at_hi = force == lo, (upper == 1) & (force == hi)
    bound_error = np.where(
        at_lo, np.maximum(-stored_grad, 0), np.where(at_hi, np.maximum(stored_grad, 0), 0)
    )
    assert np.max(bound_error / np.maximum(np.float32(1), abs(reg * force))) <= TOL

    # Independent FP64 equations on the actual published FP32 force and acceleration.
    mass, jac = a["mass"].astype(float), a["efc_jacobian"].astype(float)
    acc = result["physical_acc"].astype(float)
    rhs = a["applied"].astype(float) + a["passive"].astype(float) - a["bias"].astype(float)
    load = jac.T @ force
    load_scale = max(1., np.max(abs(jac).T @ abs(force)))
    assert np.max(abs(result["constraint"] - load)) / load_scale <= TOL
    mass_scale = max(1., np.max(abs(rhs) + abs(load) + abs(mass) @ abs(acc)))
    assert np.max(abs(mass @ acc - rhs - load)) / mass_scale <= TOL
    rf = reg.astype(float) * force
    grad = jac @ acc - ref + rf
    violation = np.where(
        at_lo, np.maximum(-grad, 0), np.where(at_hi, np.maximum(grad, 0), abs(grad))
    )
    global_scale = max(1., np.max(abs(ref) + abs(jac) @ abs(acc) + abs(rf)))
    assert np.max(violation) / global_scale <= TOL
    assert np.max(np.where(at_lo | at_hi, violation / np.maximum(1., abs(rf)), 0)) <= TOL
