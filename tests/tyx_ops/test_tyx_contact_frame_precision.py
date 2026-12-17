"""Saved moving M16 frames and independent contact-reference arithmetic."""

import json
from pathlib import Path

import numpy as np
import pytest

from phymeo.backends.mujoco_tyx._contact_material import compile_materials

CASES = json.loads(
    (Path(__file__).parent.parent / "fixtures/m16_contact_frame_precision.json").read_text()
)


def material_constants():
    mj = pytest.importorskip("mujoco")
    return (mj.mjMINVAL, mj.mjMINIMP, mj.mjMAXIMP, mj.mjMINMU)


def split(x):
    v = np.asarray(x, dtype=float)
    hi = v.astype(np.float32)
    return hi, (v - hi).astype(np.float32)


def assemble(case, mode, cache):
    import tyx as tx

    from phymeo.backends.mujoco_tyx import _mesh_contact_kernels as k

    C = material_constants()
    n = len(case["qvel"])
    kinds = np.asarray(case["kinds"], np.int32)
    ids, materials = compile_materials(kinds, case["params"], case["h"], case["impratio"], C, 2**26)
    com, cl = split(np.r_[np.zeros((1, 3)), case["com"]][None])
    bj, bl = split(np.r_[np.zeros((1, 6, n)), case["body_jac"]][None])
    axis = np.stack(split(case["axis"]), axis=-1)[None]
    host = dict(
        counts=np.ones(1, np.int32),
        kinds=kinds,
        material_ids=ids,
        materials=materials,
        pairs=np.array([[0, 1]], np.int32),
        geometry=np.asarray([case["geometry"]], np.float32),
        point_low=np.asarray([case["point_low"]], np.float32),
        com=com,
        com_low=cl,
        bj=bj,
        bj_low=bl,
        qvel=np.asarray([case["qvel"]], np.float32),
        frame=np.zeros((1, 3, 3), np.float32),
        frame_low=np.zeros((1, 3, 3), np.float32),
        contact_axis=axis,
        jac=np.zeros((1, 3, n), np.float32),
        aref=np.zeros((1, 3), np.float32),
        D=np.zeros((1, 3), np.float32),
        R=np.zeros((1, 3), np.float32),
        friction=np.zeros((1, 2), np.float32),
        mu=np.zeros(1, np.float32),
        eligible=np.zeros(1, np.int32),
        law=np.zeros((1, 10), np.float32),
        law_low=np.zeros((1, 10), np.float32),
        status=np.zeros(1, np.int32),
    )
    runtime = tx.Runtime(backend="cuda" if mode == "cuda" else "cpu", cache_root=cache)
    try:
        with runtime.activate():
            device = {name: tx.cuda.array(v) if mode == "cuda" else v for name, v in host.items()}
            try:
                values = list(device.values())
                k.assemble_contacts(
                    1,
                    1,
                    n,
                    1,
                    case["h"],
                    case["impratio"],
                    *C,
                    *values[:4],
                    int(round(len(materials) ** 0.5)),
                    *values[4:],
                    mode=mode,
                )
                runtime.sync()
                return {
                    name: v.to_numpy() if mode == "cuda" else v.copy() for name, v in device.items()
                }
            finally:
                for v in device.values():
                    if hasattr(v, "free"):
                        v.free()
    finally:
        runtime.close()


@pytest.mark.tyx
@pytest.mark.parametrize("index", range(8))
@pytest.mark.parametrize(
    "variant",
    ["original", "rotate_translate", "rescale_axis", "positive_boundary", "negative_boundary"],
)
def test_saved_frame_and_reference_preserve_precision(tyx_mode, tmp_path, index, variant):
    case = json.loads(json.dumps(CASES[index]))
    axis = np.asarray(case["axis"])
    relative = np.asarray(case["relative_jacobian"])
    if variant == "rotate_translate":
        rot = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        shift = np.array([0.125, -0.25, 0.0625])
        point = np.asarray(case["geometry"])[1:4] + np.asarray(case["point_low"])
        ph, pl = split(rot @ point + shift)
        case["geometry"][1:4] = ph.tolist()
        case["point_low"] = pl.tolist()
        case["com"] = (np.asarray(case["com"]) @ rot.T + shift).tolist()
        bj = np.asarray(case["body_jac"])
        case["body_jac"] = np.concatenate((rot @ bj[:, :3], rot @ bj[:, 3:]), axis=1).tolist()
        relative = rot @ relative
        axis = rot @ axis
    elif variant == "rescale_axis":
        axis = axis * 1.375
    elif variant.endswith("boundary"):
        y = (0.5 - 1e-9) * (1 if variant == "positive_boundary" else -1)
        axis = np.array([np.sqrt(1 - y * y), y, 0.0])
    case["axis"] = axis.tolist()
    raw = assemble(case, tyx_mode, tmp_path)
    normal = axis / np.linalg.norm(axis)
    seed = np.eye(3)[1 if abs(normal[1]) < 0.5 else 2]
    tangent = seed - normal * np.dot(seed, normal)
    tangent /= np.linalg.norm(tangent)
    expected = np.array([normal, tangent, np.cross(normal, tangent)])
    frame = raw["frame"][0].astype(float) + raw["frame_low"][0]
    np.testing.assert_allclose(frame, expected, atol=4e-14, rtol=0)
    np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=8e-14, rtol=0)
    # Final Jacobian stays FP32; intermediate frame error must not add ULPs.
    target = expected @ relative
    np.testing.assert_allclose(raw["jac"][0], target, atol=3e-8, rtol=6e-8)
    law = raw["law"][0].astype(float) + raw["law_low"][0]
    velocity = raw["jac"][0].astype(float) @ raw["qvel"][0].astype(float)
    expected_ref = -law[9] * velocity
    expected_ref[0] -= law[8] * law[7] * raw["geometry"][0, 0]
    np.testing.assert_allclose(raw["aref"][0], expected_ref, rtol=6e-8, atol=1e-7)
    assert raw["status"].tolist() == [0]


def test_material_deduplication_budget_and_original_low_bits():
    C = material_constants()
    case = CASES[0]
    kinds = np.asarray(case["kinds"])
    params = np.asarray(case["params"])
    ids, table = compile_materials(kinds, params, case["h"], case["impratio"], C, 2**20)
    ids2, table2 = compile_materials(
        np.tile(kinds, (2, 1)), np.tile(params, (2, 1)), case["h"], case["impratio"], C, 2**20
    )
    np.testing.assert_array_equal(table, table2)
    np.testing.assert_array_equal(ids2, np.tile(ids, 2))
    assert np.any(table[..., 1] != 0)
    with pytest.raises(MemoryError):
        compile_materials(kinds, params, case["h"], case["impratio"], C, 1)
    params[0, 0] = np.nan
    with pytest.raises(ValueError):
        compile_materials(kinds, params, case["h"], case["impratio"], C, 2**20)


@pytest.mark.tyx
@pytest.mark.parametrize("capacity", [3, 4])
def test_compaction_axis_provenance_box_fallback_and_overflow(tyx_mode, tmp_path, capacity):
    import tyx as tx

    from phymeo.backends.mujoco_tyx import _mesh_contact_kernels as k

    normal = np.tile([0.0, 0.0, 1.0], (3, 1)).astype(np.float32)
    axis = np.full((3, 3, 2), np.nan, np.float32)
    axis[0] = np.stack(split([0.25, -0.125, 0.75]), axis=-1)
    boxes = np.zeros((1, 1, 11), np.float32)
    boxes[0, 0, :8] = [1, -0.001, 0, 0, 0, 1, 0, 0]
    host = dict(
        kinds=np.array([[7, 0, 1], [7, 0, 2], [7, 0, 3], [6, 0, 4], [6, 0, 5]], np.int32),
        qcounts=np.array([3], np.int32),
        qpairs=np.array([[0, 1], [0, 2], [1, 2]], np.int32),
        gap=np.full((3, 1), -0.001, np.float32),
        normal=normal,
        corrected=np.array([2, 0, 1], np.int32),
        feature_axis=axis,
        surface=np.zeros((3, 2, 3), np.float32),
        surface_low=np.zeros((3, 2, 3), np.float32),
        box_slot_pairs=np.array([[3, 4]], np.int32),
        raw_boxes=boxes,
        pairs=np.zeros((capacity, 2), np.int32),
        geometry=np.zeros((capacity, 7), np.float32),
        point_low=np.ones((capacity, 3), np.float32),
        contact_axis=np.ones((capacity, 3, 2), np.float32),
        counts=np.zeros(1, np.int32),
        status=np.zeros(1, np.int32),
    )
    runtime = tx.Runtime(backend="cuda" if tyx_mode == "cuda" else "cpu", cache_root=tmp_path)
    try:
        with runtime.activate():
            device = {
                name: tx.cuda.array(v) if tyx_mode == "cuda" else v for name, v in host.items()
            }
            try:
                k.compact_contacts(1, 5, 3, capacity, 1, *device.values(), mode=tyx_mode)
                runtime.sync()
                raw = {
                    name: v.to_numpy() if tyx_mode == "cuda" else v for name, v in device.items()
                }
                np.testing.assert_array_equal(raw["contact_axis"][0], axis[0])
                np.testing.assert_array_equal(raw["contact_axis"][1:3, :, 0], normal[1:])
                np.testing.assert_array_equal(raw["contact_axis"][1:3, :, 1], 0)
                assert raw["status"].tolist() == [int(capacity < 4)]
                if capacity == 4:
                    np.testing.assert_array_equal(raw["contact_axis"][3, :, 0], [1, 0, 0])
                    np.testing.assert_array_equal(raw["contact_axis"][3, :, 1], 0)
                    np.testing.assert_array_equal(raw["point_low"][3], 0)
            finally:
                for v in device.values():
                    if hasattr(v, "free"):
                        v.free()
    finally:
        runtime.close()
