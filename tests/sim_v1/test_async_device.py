"""H05: real CUDA candidate/event/lease evidence, never a CPU async substitute."""

from dataclasses import replace

import numpy as np
import pytest

from phymeo import sim
from phymeo.sim._async_device import AsyncDeviceBusy, AsyncDeviceTyx
from phymeo.sim._device_graph import DeviceGraphBatch

ARM = """<robot name="arm"><link name="base"/><link name="mass">
<inertial><mass value="2"/><inertia ixx=".25" iyy=".25" izz=".25"
ixy="0" ixz="0" iyz="0"/></inertial></link>
<joint name="slide" type="prismatic"><parent link="base"/><child link="mass"/>
<axis xyz="0 0 1"/><limit lower="-2" upper="2" effort="100" velocity="20"/>
</joint></robot>"""
FIELDS = ("q", "qd", "drive_effort", "generalized_applied")


def _model(tmp_path, *, world=17):
    path = tmp_path / f"async-{world}.urdf"
    path.write_text(ARM, encoding="utf-8")
    builder = sim.ModelBuilder(world_key=world, gravity=(0, 0, 0))
    arm = builder.add_urdf(path)
    model = builder.finalize()
    control = model.control()
    control.set_joint_targets(arm, q=[0], feedforward=[1.25])
    return model, control


def _cuda(tyx_mode):
    if tyx_mode != "cuda":
        pytest.skip("H05 requires real CUDA streams/events")


def _owner(model, tmp_path, h=0.001):
    return AsyncDeviceTyx(model, timestep=h, joint_limits="metadata_only", cache_root=tmp_path)


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "interpret"},
        {"mode": "musa"},
        {"precision": "float64"},
        {"joint_limits": "enforce"},
        {"contact_mode": "internal"},
        {"precompile": True},
        {"timestep": 0},
        {"timestep": float("inf")},
        {"timestep": 1e-50},
        {"timestep": 1e40},
    ],
)
def test_async_profile_rejects_unsupported_before_runtime(tmp_path, monkeypatch, options):
    import phymeo.sim._async_device as module

    model, _ = _model(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("unsupported request reached runtime allocation")

    monkeypatch.setattr(module, "TyxWorldBatch", forbidden)
    arguments = {"timestep": 0.001, "joint_limits": "metadata_only", **options}
    with pytest.raises((ValueError, TypeError)):
        AsyncDeviceTyx(model, **arguments)


@pytest.mark.tyx
def test_submit_wait_reads_only_status_and_matches_real_direct_physics(
    tyx_mode, tmp_path, monkeypatch
):
    _cuda(tyx_mode)
    model, control = _model(tmp_path)
    with (
        _owner(model, tmp_path) as owner,
        DeviceGraphBatch(
            (model,),
            timestep=0.001,
            execution="direct",
            joint_limits="metadata_only",
            cache_root=tmp_path,
        ) as direct,
    ):
        categories = []
        original = owner._batch._read

        def read(buffer, category):
            categories.append(category)
            return original(buffer, category)

        monkeypatch.setattr(owner._batch, "_read", read)
        before = owner.diagnostics()["batch"]
        for tick in range(1, 4):
            categories.clear()
            ticket = owner.submit(control)
            assert categories == []
            assert owner.diagnostics()["pending"]
            assert owner.diagnostics()["batch"]["completed_steps"] == tick - 1
            receipt = owner.wait(ticket)
            assert receipt.accepted and receipt.tick == tick
            assert owner.wait(ticket) is receipt  # no second event/physical step
            assert categories == ["status", "tree_status"]
            assert owner.diagnostics()["batch"]["synchronizations"] == before["synchronizations"]
            frame = owner.snapshot()
            expected = direct.advance({17: control}).frames[17]
            for field in FIELDS:
                assert getattr(frame, field).tobytes() == getattr(expected, field).tobytes()
            assert frame.tick == expected.tick == receipt.tick
            assert frame.time_s == expected.time_s == tick * float(np.float32(0.001))
            assert receipt.requested_dt_s == 0.001
            assert receipt.effective_dt_s == float(np.float32(0.001))
            # snapshot itself is allowed to synchronize; use the new baseline.
            before = owner.diagnostics()["batch"]
        stats = owner.diagnostics()
        assert stats["submissions"] == stats["event_waits"] == 3
        assert stats["batch"]["completed_steps"] == 3


@pytest.mark.tyx
def test_pending_owner_ticket_busy_and_generation(tyx_mode, tmp_path):
    _cuda(tyx_mode)
    model, control = _model(tmp_path)
    other_model, other_control = _model(tmp_path, world=42)
    with _owner(model, tmp_path) as owner, _owner(other_model, tmp_path) as other:
        with pytest.raises(ValueError, match="model|layout"):
            owner.submit(other_control)
        ticket = owner.submit(control)
        for operation in (
            lambda: owner.submit(control),
            owner.snapshot,
            owner.reset,
            owner.close,
            lambda: owner.read_fields(),
        ):
            with pytest.raises(AsyncDeviceBusy):
                operation()
        with pytest.raises(ValueError, match="foreign|stale"):
            owner.wait(replace(ticket))
        with pytest.raises(ValueError, match="foreign|stale"):
            other.wait(ticket)
        assert owner.wait(ticket).accepted
        owner.reset()
        assert owner.snapshot().generation == 1
        assert owner.snapshot().tick == 0
        with pytest.raises(ValueError, match="foreign|stale"):
            owner.wait(ticket)
        assert owner.wait(owner.submit(control)).tick == 1


@pytest.mark.tyx
def test_resident_lease_real_consumer_copy_readonly_and_explicit_host_snapshot(tyx_mode, tmp_path):
    _cuda(tyx_mode)
    import tyx as tx

    model, control = _model(tmp_path)
    with _owner(model, tmp_path) as owner:
        owner.wait(owner.submit(control))
        stream = tx.cuda_stream(device=owner.device_ordinal)
        output = tx.cuda_empty((1,), np.float32, device=owner.device_ordinal)
        try:
            before = owner.diagnostics()["batch"]
            lease = owner.read_fields(FIELDS, stream=stream)
            view = lease["q"]
            interface = view.__cuda_array_interface__
            assert interface["data"][1] is True
            assert interface["shape"] == (1,) and interface["strides"] == (28,)
            assert lease.metadata["tick"] == 1
            interface["shape"] = (99,)
            assert view.__cuda_array_interface__["shape"] == (1,)
            for operation in (
                lambda: owner.submit(control),
                owner.reset,
                owner.close,
                owner.snapshot,
            ):
                with pytest.raises(AsyncDeviceBusy):
                    operation()
            # One scalar field is contiguous. This real device copy consumes the
            # public address on the declared stream; no state D2H precedes it.
            borrowed = tx.CudaArray.from_external(
                interface["data"][0], (1,), np.float32, owner=lease, device=owner.device_ordinal
            )
            try:
                output.copy_from_device(borrowed, stream=stream)
                lease.close()  # event proves that the consumer has completed
            finally:
                borrowed.free()
            with pytest.raises(RuntimeError, match="closed"):
                _ = view.__cuda_array_interface__
            after = owner.diagnostics()["batch"]
            for field in (
                "tree_state_reads",
                "tree_state_downloaded_bytes",
                "snapshot_downloaded_bytes",
            ):
                assert after[field] == before[field]
            host = owner.read_fields(("q", "qd"), copy_to_host=True)
            np.testing.assert_array_equal(output.to_numpy(), host["q"])
            assert not host["q"].flags.writeable
            header = host["q"]
            header.shape = (1, 1)
            assert host["q"].shape == (1,)
            with pytest.raises(ValueError):
                host["q"][0] = 9
            assert owner.diagnostics()["batch"]["tree_state_reads"] > after["tree_state_reads"]
        finally:
            output.free()
            stream.destroy()


@pytest.mark.tyx
def test_numerical_rejection_is_completed_and_retryable_without_state_read(tyx_mode, tmp_path):
    _cuda(tyx_mode)
    model, control = _model(tmp_path)
    control.set_joint_targets(model.instances[0].handle, q=[0], feedforward=[100])
    with _owner(model, tmp_path, h=16.0) as owner:
        before = owner.snapshot()
        result = owner.wait(owner.submit(control))
        assert not result.accepted and result.tick == 0 and result.time_s == 0
        assert not owner.needs_reset
        after = owner.snapshot()
        assert all(
            getattr(before, field).tobytes() == getattr(after, field).tobytes() for field in FIELDS
        )
        assert owner.wait(owner.submit(model.control())).accepted


@pytest.mark.tyx
@pytest.mark.parametrize("failure", ["event", "status", "launch"])
def test_unknown_fault_retains_input_bank_requires_reset_and_releases_safely(
    tyx_mode, tmp_path, monkeypatch, failure
):
    _cuda(tyx_mode)
    model, control = _model(tmp_path)
    with _owner(model, tmp_path) as owner:
        bank = owner.diagnostics()["batch"]["current_buffer"]

        def broken(*args, **kwargs):
            raise RuntimeError("injected post-admission failure")

        with monkeypatch.context() as patch:
            if failure == "launch":
                original = owner._batch._stage_step_candidate

                def launched(*args, **kwargs):
                    original(*args, **kwargs)
                    broken()

                patch.setattr(owner._batch, "_stage_step_candidate", launched)
                with pytest.raises(RuntimeError, match="post-admission"):
                    owner.submit(control)
            else:
                ticket = owner.submit(control)
                if failure == "event":
                    patch.setattr(owner._lane.event, "synchronize", broken)
                else:
                    patch.setattr(owner._batch, "_read_status", broken)
                with pytest.raises(RuntimeError, match="post-admission"):
                    owner.wait(ticket)
        assert owner.needs_reset
        assert owner.diagnostics()["batch"]["current_buffer"] == bank
        for operation in (
            owner.snapshot,
            lambda: owner.submit(control),
            lambda: owner.read_fields(),
        ):
            with pytest.raises(RuntimeError, match="reset"):
                operation()
        owner.reset()
        assert not owner.needs_reset and owner.snapshot().tick == 0
        assert owner.wait(owner.submit(control)).accepted


@pytest.mark.tyx
def test_lease_wait_failure_keeps_bank_pinned_until_successful_drain(
    tyx_mode, tmp_path, monkeypatch
):
    _cuda(tyx_mode)
    import tyx as tx

    model, _ = _model(tmp_path)
    with _owner(model, tmp_path) as owner:
        stream = tx.cuda_stream(device=owner.device_ordinal)
        try:
            lease = owner.read_fields(stream=stream)
            with monkeypatch.context() as patch:

                def broken():
                    raise RuntimeError("consumer wait failed")

                patch.setattr(lease._event, "synchronize", broken)
                with pytest.raises(RuntimeError, match="consumer wait"):
                    lease.close()
                assert owner.needs_reset
                for operation in (owner.reset, owner.close):
                    with pytest.raises(AsyncDeviceBusy):
                        operation()
            lease.close()
            owner.reset()
            assert not owner.needs_reset
        finally:
            stream.destroy()


@pytest.mark.tyx
def test_two_callers_cannot_admit_two_steps_to_one_owner(tyx_mode, tmp_path):
    _cuda(tyx_mode)
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    model, control = _model(tmp_path)
    with _owner(model, tmp_path) as owner:
        barrier = Barrier(2)

        def submit():
            barrier.wait(timeout=10)
            try:
                return owner.submit(control)
            except AsyncDeviceBusy:
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(submit), pool.submit(submit)]
            tickets = [future.result(timeout=120) for future in futures]
        assert sum(ticket is not None for ticket in tickets) == 1
        receipt = owner.wait(next(ticket for ticket in tickets if ticket is not None))
        assert receipt.accepted and receipt.tick == 1
        assert owner.diagnostics()["batch"]["completed_steps"] == 1


@pytest.mark.tyx
@pytest.mark.parametrize("resource", ["event", "stream"])
def test_retryable_native_release_retains_batch_until_lane_closes(
    tyx_mode, tmp_path, monkeypatch, resource
):
    _cuda(tyx_mode)
    from phymeo.backends._resident_cleanup import RetryableReleaseError

    model, control = _model(tmp_path)
    owner = _owner(model, tmp_path)
    try:
        owner.wait(owner.submit(control))
        batch = owner._batch
        with monkeypatch.context() as patch:

            def blocked():
                raise RetryableReleaseError("native release has not started")

            patch.setattr(getattr(owner._lane, resource), "destroy", blocked)
            with pytest.raises(RetryableReleaseError, match="not started"):
                owner.close()
            assert owner.needs_reset and not batch._closed
            assert owner._lane is not None and owner._batch is batch
        owner.close()
        assert batch._closed
        owner.close()
    finally:
        owner.close()


@pytest.mark.tyx
def test_borrowed_external_stream_remains_usable_after_owner_close(tyx_mode, tmp_path):
    _cuda(tyx_mode)
    import tyx as tx

    model, control = _model(tmp_path)
    native = tx.cuda_stream(device=0)
    wrapper = tx.CudaStream.from_external(int(native.handle), owner=native, device=0)
    try:
        with _owner(model, tmp_path) as owner:
            owner.wait(owner.submit(control))
            with owner.read_fields(("q",), stream=wrapper) as lease:
                assert lease["q"].__cuda_array_interface__["data"][1]
        wrapper.synchronize()
        wrapper.destroy()
        native.synchronize()
    finally:
        wrapper.destroy()
        native.destroy()


@pytest.mark.tyx
def test_event_allocation_failure_releases_created_stream_and_batch(
    tyx_mode, tmp_path, monkeypatch
):
    _cuda(tyx_mode)
    import tyx as tx

    import phymeo.sim._async_device as module

    model, _ = _model(tmp_path)
    streams, batches = [], []
    make_stream, make_batch = tx.cuda_stream, module.TyxWorldBatch

    def track_stream(*args, **kwargs):
        stream = make_stream(*args, **kwargs)
        streams.append(stream)
        return stream

    def track_batch(*args, **kwargs):
        batch = make_batch(*args, **kwargs)
        batches.append(batch)
        return batch

    def fail_event(**kwargs):
        raise RuntimeError("cannot allocate completion event")

    monkeypatch.setattr(module, "TyxWorldBatch", track_batch)
    monkeypatch.setattr(tx, "cuda_stream", track_stream)
    monkeypatch.setattr(tx, "cuda_event", fail_event)
    with pytest.raises(RuntimeError, match="cannot allocate completion event"):
        _owner(model, tmp_path)
    assert len(batches) == len(streams) == 1
    assert batches[0]._closed and batches[0]._counts["device_owned_bytes"] == 0
    with pytest.raises(Exception, match="already been destroyed"):
        streams[0].synchronize()
