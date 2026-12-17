"""Compact device validation and recovery of the last accepted tree receipt."""

import numpy as np
import pytest

import mj_compat.test_mujoco_tyx_activation as activation

pytestmark = pytest.mark.tyx


@pytest.mark.parametrize("mode", activation.MODES)
@pytest.mark.parametrize("case", ["hinge", "coupled", "slide"])
def test_resident_tree_recovers_accepted_device_receipt_after_scratch_reuse(mode, case):
    keys = (23, 4)
    _, model, _, _, runtime = activation.fixture(activation.source(case), mode, keys)
    with runtime:
        device = runtime._device
        for tick in range(3):
            runtime.set_controls(
                {k: activation.control(model, tick, slot=i) for i, k in enumerate(keys)}
            )
            ctrl, applied, force, _ = runtime._pack_controls()
            device.advance(ctrl, applied, force)
            device.validate_resident_candidate([tick] * len(keys))
            reference = device.download()
            device.publish()
            accepted = device.download_accepted()
            for name in reference:
                assert reference[name].tobytes() == accepted[name].tobytes(), name
            with device.runtime_scope():
                device._put(
                    device.acceleration, np.full(device.acceleration.shape, np.nan, np.float32)
                )
                inactive = device.q[1 - device.active]
                device._put(inactive, np.full(inactive.shape, np.nan, np.float32))
                previous = {
                    name: device._get(b[device.active]).tobytes()
                    for name, b in device.entry.items()
                }
            device.replay_accepted(ctrl, applied, force)
            restored = device.download_accepted()
            with device.runtime_scope():
                assert {
                    name: device._get(b[device.active]).tobytes()
                    for name, b in device.entry.items()
                } == previous
            for name in accepted:
                assert accepted[name].tobytes() == restored[name].tobytes(), name
            initial_bytes = device.counts["downloaded_bytes"]
            all_rows = device.download_accepted()
            full_bytes = device.counts["downloaded_bytes"] - initial_bytes
            initial_bytes = device.counts["downloaded_bytes"]
            selected = device.download_accepted(rows=(1,))
            if mode == "cuda":
                assert device.counts["downloaded_bytes"] - initial_bytes == full_bytes // len(keys)
            for name, values in selected.items():
                assert values.tobytes() == all_rows[name][[1]].tobytes(), name


@pytest.mark.parametrize("mode", activation.MODES)
def test_resident_validation_checks_row_order_and_prioritizes_solver_status(mode):
    _, model, _, _, runtime = activation.fixture(activation.source("hinge"), mode, (19, 3))
    with runtime:
        device = runtime._device
        runtime.set_controls({k: activation.control(model, 0) for k in runtime.world_keys})
        controls = runtime._pack_controls()[:3]
        device.advance(*controls)
        with pytest.raises(RuntimeError, match="metadata mismatch"):
            device.validate_resident_candidate([0, 1])
        for physical_error in (False, True):
            device.advance(*controls)
            with device.runtime_scope():
                jac = device._get(device.jacobian)
                jac[0, -1, 0, 0] = np.nan
                device._put(device.jacobian, jac)
                if physical_error:
                    device._put(device.status, np.array([0, 4], dtype=np.int32))
            cause = "nonpositive_mass_matrix" if physical_error else "nonfinite publication data"
            with pytest.raises(RuntimeError, match=cause):
                device.validate_resident_candidate([0, 0])

        # Saturation in the last world must reject the entire bank, using the
        # original fused producer's status, before publishing any valid world.
        active = device.active
        with device.runtime_scope():
            meta = device._get(device.entry_meta[active])
            meta[1, 2] = np.iinfo(np.int32).max
            device._put(device.entry_meta[active], meta)
        device.advance(*controls)
        with pytest.raises(RuntimeError, match="nonfinite_candidate"):
            device.validate_resident_candidate(meta[:, 2])
        assert device.active == active
        with device.runtime_scope():
            np.testing.assert_array_equal(device._get(device.entry_meta[active]), meta)
