"""Finite frozen FANUC pose: collision must not trigger an initialization trap.

The pose comes from the failed B1d trajectory. It is a collision regression,
not a stability qualification for that trajectory or its controller settings.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from phycore_cases import connection_plan, robot_template
from test_phycore_runtime import payload as payload

from phymeo import PhyCoreRuntime


def frozen_reference():
    return json.loads(
        (Path(__file__).parent / "fixtures/fanuc_frozen_contacts.json").read_text(encoding="utf-8")
    )


def authored_frames():
    # Same qpos and pairs. Warp evaluates uncentered STL vertices at the
    # native FP32 geom transforms, independently verified against CPU FK.
    return json.loads(
        (Path(__file__).parent / "fixtures/fanuc_authored_frames.json").read_text(encoding="utf-8")
    )


@pytest.mark.mujoco_reference
@pytest.mark.cuda
def test_fanuc_warp_contact_references():
    import warp as wp
    from native_assets.test_native_exclusions import fanuc_template
    from phycore_collision_oracle import warp_oracle

    template = fanuc_template()
    model = template.with_collision_exclusions(connection_plan(template)).compilation.fresh_native_model()
    ref = frozen_reference()
    wp.init()
    with wp.ScopedDevice("cuda:0"):
        for capture in (None, authored_frames()):
            actual = warp_oracle(model, ref, capture)
            for field, values in actual.items():
                expected = capture if capture is not None and field == "frame" else ref["fields"]
                np.testing.assert_allclose(values, expected[field], atol=1e-6, rtol=0, err_msg=field)


@pytest.mark.mujoco_reference
def test_fanuc_oracle_model_identity():
    """Only the original reference generator has an MJB byte identity."""
    import mujoco
    from native_assets.test_native_exclusions import fanuc_template

    template = fanuc_template()
    model = template.with_collision_exclusions(connection_plan(template)).compilation.fresh_native_model()
    binary = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=binary)
    assert hashlib.sha256(binary).hexdigest() == frozen_reference()["model_sha256"]


@pytest.mark.cuda
@pytest.mark.numerical
@pytest.mark.parametrize("nworld", [1, 8, 64])
def test_fanuc_finite_pose_convex_collision(payload, nworld):
    template = robot_template("fanuc-explicit", legacy_scalar=True)
    expected = {(0, 5), (1, 3), (1, 4), (1, 5), (1, 6), (2, 4), (2, 5), (4, 6)}
    reference = frozen_reference()
    capture = authored_frames()
    expected_order = np.asarray(reference["fields"]["geom"])
    with PhyCoreRuntime(template.compilation, payload=payload, nworld=nworld, nconmax=128) as runtime:
        ticket = runtime.begin_execution()
        storage = runtime.storage_binding()
        qpos = np.tile(np.asarray(reference["qpos"], np.float32), (nworld, 1))
        storage.borrow("qpos", runtime.writable_bank, write=True).assign(qpos, stream=storage.stream)
        runtime.enqueue_forward(ticket)
        runtime.complete_execution(ticket)
        runtime.accept_execution(ticket)
        native_data = runtime._banks[runtime.active_bank]
        count = int(native_data.nacon.numpy()[0])
        assert count == nworld * len(expected)
        pairs = native_data.contact.geom.numpy()[:count]
        worlds = native_data.contact.worldid.numpy()[:count]
        for field in ("geom_xpos", "geom_xmat"):
            expected_pose = np.broadcast_to(capture[field], (nworld, 7, len(capture[field][0])))
            np.testing.assert_allclose(
                getattr(native_data, field).numpy().reshape(expected_pose.shape),
                expected_pose, atol=1e-6, rtol=0, err_msg=field,
            )
        for world in range(nworld):
            assert {tuple(pair) for pair in pairs[worlds == world]} == expected
            rows = np.flatnonzero(worlds == world)
            order = [rows[np.flatnonzero(np.all(pairs[rows] == pair, axis=1))[0]]
                     for pair in expected_order]
            for field in ("dist", "pos", "frame"):
                # Keep the original distance and position oracle. The old
                # frame used principal-axis meshes and adjacency hill climbing.
                oracle = capture if field == "frame" else reference["fields"]
                np.testing.assert_allclose(
                    getattr(native_data.contact, field).numpy()[order],
                    oracle[field], atol=1e-6, rtol=0, err_msg=field,
                )
        for field in ("dist", "pos", "frame"):
            assert np.all(np.isfinite(getattr(native_data.contact, field).numpy()[:count]))
