"""Mixed resident quarantine: preserve state, clock, force attribution and untouched physical worlds."""
import os

import numpy as np
import pytest


def test_masked_kernel_gates_distinguish_failures_pauses_and_corrupt_inputs():
    pytest.importorskip("tyx")
    from phymeo.backends.mujoco_tyx._resident_mask_kernels import finish, prepare

    w = 9
    def vector(numbers):
        return np.array(numbers, dtype=np.int32)
    ctrl = np.full((w, 2), 7., np.float32)
    ctrl[4,1] = np.nan
    active = vector([1,1,0,1,1,0,1,0,0])
    retired = vector([0,0,0,1,0,0,0,0,0])
    saved_ctrl = np.empty_like(ctrl)
    submitted = ctrl.copy()
    prepare(w, 2, 1, active, retired, ctrl, saved_ctrl, mode="interpret")
    np.testing.assert_array_equal(saved_ctrl, submitted)
    assert active.tolist() == [1,1,0,0,1,0,1,0,0]
    assert np.all(ctrl[[2,3,5,7,8]] == 0)
    status = vector([0,5,0,5,7,2,7,-1,7])
    old = [np.arange(w*size, dtype=np.float32).reshape(w,size) for size in (9,8,2)]
    new = [a+256 for a in old]
    bias = np.full((w,8), 7., np.float32)
    obs = [np.full(shape, 7, dtype=kind) for shape,kind in (
        ((w,3),np.int32), ((w,2,3),np.int32), ((w,2,6),np.float32), ((w,1,32),np.float32))]
    next_retired = np.full(w, 99, np.int32)
    finish(w,2,9,8,2,1,1,active,retired,next_retired,status,ctrl,*old,*new,bias,*obs,mode="interpret")
    assert status.tolist() == [0,5,-1,-1,9,2,7,-2,-1]
    assert next_retired.tolist() == [0,1,0,1,0,0,1,0,0]
    held = [1,2,3,6,8]
    for a,b in zip(old,new, strict=True):
        assert b[0].tobytes() == (a[0]+256).tobytes()
        assert b[held].tobytes() == a[held].tobytes()
    for a in (bias,*obs):
        assert np.all(a[0] == 7) and np.all(a[held] == 0)
    assert np.all(ctrl[held] == 0)


@pytest.mark.musa
@pytest.mark.skipif(os.environ.get("PHYMEO_TEST_MUSA") != "1", reason="requires actual MUSA")
@pytest.mark.parametrize("rejection", [5, 7])
def test_resident_mask_keeps_physical_peer_exact_and_isolates_mixed_rejections(tmp_path, monkeypatch, rejection):
    import torch
    import torch_musa  # noqa: F401
    from mj_compat.test_mujoco_tyx_musa_capsule_box import _source

    from phymeo.backends.mujoco_runtime import MuJoCoRuntime
    from phymeo.builders.mujoco_compiler import compile_mujoco_xml
    from phymeo.training.resident_stepper import PhysicsStepFailure

    asset = compile_mujoco_xml(_source(3), require_asset=False)
    keys = (31, 19)
    options = dict(mode="musa", world_keys=keys, cache_root=tmp_path/"cache", contact_capacity=2, constraint_capacity=8)
    commands = torch.tensor([[-.12],[-.16]], device="musa:0")
    all_active = torch.ones(2, dtype=torch.bool, device="musa:0")
    def snapshots(views):
        return {k:views[k].to_numpy() for k in ("qpos","qvel","time")}
    with MuJoCoRuntime(asset, **options) as rt, rt.musa_resident() as bank:
        views = bank.buffers()
        original = snapshots(views)
        ordinary = []
        for _ in range(2):
            views["ctrl"].copy_from_torch(commands)
            views = bank.step()
            ordinary.append(snapshots(views))
        views = bank.reset()
        # Inject a known solver classification *after* computing the physical
        # two-world candidate, to test the publication boundary independently
        # of the specific iteration at which any real solver may fail.
        device = bank._device
        advance = device.advance
        def inject_statuses(first, second):
            def injected(*args):
                advance(*args)
                status = device.status.to_numpy()
                assert status.tolist() == [0, 0]
                status[:] = [first, second]
                device.status.copy_from(status)
            return injected
        before = bank.report()
        with monkeypatch.context() as m:
            m.setattr(device, "advance", inject_statuses(0, rejection))
            views["ctrl"].copy_from_torch(commands)
            views, codes = bank.step_masked(all_active)
        assert codes.tolist() == [0,rejection]
        after = bank.report()
        assert after["isolated_world_steps"] - before["isolated_world_steps"] == 1
        for code in (5, 7):
            field = f"isolated_status{code}_world_steps"
            assert after[field] - before[field] == int(code == rejection)
        for name, a in snapshots(views).items():
            assert a[0].tobytes() == ordinary[0][name][0].tobytes()
            assert a[1].tobytes() == original[name][1].tobytes()
        for name, view in bank.contact_buffers().items():
            if name != "slot_ids":
                assert np.all(view.to_numpy()[1] == 0)
        assert np.all(views["entry_bias"].to_numpy()[1] == 0)
        with pytest.raises(RuntimeError, match="masked episode"):
            bank.step()
        before = bank.report()
        views["ctrl"].copy_from_torch(commands)
        views, codes = bank.step_masked(all_active)
        after = bank.report()
        assert codes.tolist() == [0,-1]
        assert after["accepted_world_steps"]-before["accepted_world_steps"] == 1
        assert after["torch_to_tyx_bytes"]-before["torch_to_tyx_bytes"] == 2*(1+1)*4
        assert after["status_downloaded_bytes"]-before["status_downloaded_bytes"] == 8
        for name, a in snapshots(views).items():
            assert a[0].tobytes() == ordinary[1][name][0].tobytes()
            assert a[1].tobytes() == original[name][1].tobytes()
        views = bank.reset()
        # A simultaneous unhandled error rejects the complete batch, including
        # its tentative retirement. Retrying valid controls must advance both.
        views["ctrl"].copy_from_torch(commands)
        saved_ctrl = views["ctrl"].to_numpy()
        before = bank.report()
        with monkeypatch.context() as m:
            m.setattr(device, "advance", inject_statuses(rejection, 6))
            with pytest.raises(PhysicsStepFailure, match="unhandled per-world") as error:
                bank.step_masked(all_active)
        assert error.value.accepted_worlds == dict.fromkeys(keys, False)
        views = bank.buffers()
        after = bank.report()
        for field in ("isolated_world_steps", "isolated_status5_world_steps", "isolated_status7_world_steps",
                      "accepted_world_steps", "masked_steps"):
            assert after[field] == before[field]
        assert after["failed_batches"] == before["failed_batches"] + 1
        assert views["ctrl"].to_numpy().tobytes() == saved_ctrl.tobytes()
        assert "entry_bias" not in views
        for name, a in snapshots(views).items():
            assert a.tobytes() == original[name].tobytes()
        bad = torch.full_like(commands, float("nan"))
        views["ctrl"].copy_from_torch(bad)
        with pytest.raises(PhysicsStepFailure) as error:
            bank.step_masked(all_active)
        assert error.value.accepted_worlds == dict.fromkeys(keys, False)
        views = bank.buffers()
        for name, a in snapshots(views).items():
            np.testing.assert_array_equal(a, original[name])
        views["ctrl"].copy_from_torch(commands)
        _, codes = bank.step_masked(all_active)
        assert codes.tolist() == [0,0]
