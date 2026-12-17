"""Caller-supplied generalized forces in native DOF order, with one-attempt lifetime."""
import os

import numpy as np
import pytest


def test_qfrc_staging_masks_worlds_checks_finiteness_and_clears_padding():
    pytest.importorskip("tyx")
    from phymeo.backends.mujoco_tyx._control_kernels import reject_invalid_qfrc, stage_resident_qfrc

    # The non-unit strides of the coordinate values expose any transpose or
    # reuse of a single world's input. The final two columns are ABI padding.
    source = np.arange(54, dtype=np.float32).reshape(3, 18)
    source[1, 12] = np.nan
    source[2, 17] = np.inf
    active = np.array([1, 0, 1], dtype=np.int32)
    applied = np.full((3, 20), 42., np.float32)
    invalid = np.full(3, 7, np.int32)
    stage_resident_qfrc(3, 18, 20, 1, 1, active, source, applied, invalid, mode="interpret")
    np.testing.assert_array_equal(applied[0, :18], source[0])
    assert not np.any(applied[:, 18:]) and not np.any(applied[1])
    assert applied[2, 17] == 0
    np.testing.assert_array_equal(invalid, [0, 0, 1])
    status = np.array([5, 7, 7], dtype=np.int32)
    reject_invalid_qfrc(3, invalid, status, mode="interpret")
    np.testing.assert_array_equal(status, [5, 7, 10])
    stage_resident_qfrc(3, 18, 20, 0, 0, active, source, applied, invalid, mode="interpret")
    assert not np.any(invalid) and not np.any(applied)


@pytest.mark.musa
@pytest.mark.skipif(os.environ.get("PHYMEO_TEST_MUSA") != "1", reason="requires a MUSA device")
def test_wide_resident_qfrc_native_and_masked_failure_lifetime(tmp_path, monkeypatch):
    mj = pytest.importorskip("mujoco")
    import torch
    import torch_musa  # noqa: F401
    from mj_compat.test_mujoco_tyx_wide_fixed_constraints import _xml

    from phymeo.backends.mujoco_runtime import MuJoCoRuntime
    from phymeo.builders.mujoco_compiler import compile_mujoco_xml
    from phymeo.training.resident_stepper import PhysicsStepFailure

    asset = compile_mujoco_xml(_xml(18), require_asset=False)
    model = asset.mj_model
    keys = (17, 3)
    # A thread lead maps slide force to the opposite hinge moment. Test
    # generalized-force inputs beyond the narrow specialization's 8 columns.
    loads = np.zeros((2, model.nv), np.float32)
    loads[:, 9] = [2., -3.]
    loads[:, 17] = -(.0015 / (2*np.pi)) * loads[:, 9]
    tor = torch.tensor(loads, device="musa:0")
    all_active = torch.ones(2, dtype=torch.bool, device=tor.device)
    left_only = torch.tensor([True, False], device=tor.device)

    def native():
        return [mj.MjData(model) for _ in keys]

    def reference(cpu, forces, active):
        for index in range(len(keys)):
            if active[index]:
                cpu[index].qfrc_applied[:] = forces[index]
                mj.mj_step(model, cpu[index])

    def compare(views, cpu):
        q, v, t = (views[name].to_numpy() for name in ("qpos", "qvel", "time"))
        for index, data in enumerate(cpu):
            np.testing.assert_allclose(q[index], data.qpos, rtol=0, atol=3e-5)
            np.testing.assert_allclose(v[index], data.qvel, rtol=3e-3, atol=3e-4)
            assert t[index, 0] - t[index, 1] == pytest.approx(data.time, abs=2e-7)

    zeros = np.zeros_like(loads)
    with MuJoCoRuntime(asset, mode="musa", world_keys=keys, cache_root=tmp_path / "kernels",
                       contact_capacity=2, constraint_capacity=8) as gpu, gpu.musa_resident() as bank:
        cpu = native()
        before = bank.report()
        views = bank.step(qfrc_applied=tor)
        submitted = bank.report()
        assert submitted["qfrc_applied_submissions"] == 1
        assert submitted["uploaded_bytes"] == before["uploaded_bytes"]
        assert submitted["torch_to_tyx_bytes"] - before["torch_to_tyx_bytes"] == loads.nbytes
        assert submitted["status_downloaded_bytes"] - before["status_downloaded_bytes"] == 4*len(keys)
        reference(cpu, loads, (True, True))
        compare(views, cpu)
        assert abs(cpu[0].qvel[9] - cpu[1].qvel[9]) > .001
        views = bank.step()
        reference(cpu, zeros, (True, True))
        compare(views, cpu)

        # Reset directly after an applied-force step, then make a zero-load
        # step and check both worlds return to the independent native trajectory.
        bank.step(qfrc_applied=tor)
        bank.reset()
        cpu = native()
        reference(cpu, zeros, (True, True))
        compare(bank.step(), cpu)
        bad = tor.clone()
        bad[1, 17] = float("nan")
        for call in (lambda: bank.step(qfrc_applied=bad),
                     lambda: bank.step_masked(all_active, qfrc_applied=bad)):
            with pytest.raises(PhysicsStepFailure) as caught:
                call()
            assert caught.value.accepted_worlds == dict.fromkeys(keys, False)
            assert "10" in str(caught.value)
            compare(bank.buffers(), cpu)
        views, codes = bank.step_masked(left_only, qfrc_applied=bad)
        np.testing.assert_array_equal(codes, [0, -1])
        reference(cpu, loads, (True, False))
        compare(views, cpu)
        views, codes = bank.step_masked(all_active)
        np.testing.assert_array_equal(codes, [0, 0])
        reference(cpu, zeros, (True, True))
        compare(views, cpu)

        # Classify row 1 after the genuine candidate solve to exercise each
        # retirement cause. On its next call inspect the actual solver input,
        # even though publication would discard a retired row anyway.
        device = bank._device
        advance = device.advance
        for reason in (5, 7):
            bank.reset()
            cpu = native()

            def retire(*args):
                advance(*args)
                codes_in = device.status.to_numpy()
                np.testing.assert_array_equal(codes_in, [0, 0])
                codes_in[1] = reason
                device.status.copy_from(codes_in)

            with monkeypatch.context() as patch:
                patch.setattr(device, "advance", retire)
                views, codes = bank.step_masked(all_active, qfrc_applied=tor)
            np.testing.assert_array_equal(codes, [0, reason])
            reference(cpu, loads, (True, False))
            compare(views, cpu)

            def inspect(ctrl, applied, body_force):
                rows = applied.to_numpy()
                np.testing.assert_array_equal(rows[0], loads[0])
                np.testing.assert_array_equal(rows[1], zeros[1])
                advance(ctrl, applied, body_force)

            with monkeypatch.context() as patch:
                patch.setattr(device, "advance", inspect)
                views, codes = bank.step_masked(all_active, qfrc_applied=bad)
            np.testing.assert_array_equal(codes, [0, -1])
            reference(cpu, loads, (True, False))
            compare(views, cpu)
