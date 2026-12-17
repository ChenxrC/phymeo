"""Public candidate field updates and managed scalar commands on actual CUDA."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from native_assets.test_native_assembly import urdf as urdf_fixture
from test_phycore_runtime import payload as payload_fixture

from phymeo import compile_phymeo_native
from phymeo.builders.native_assembly import NativeAssetInstance, NativeJointInput

urdf = urdf_fixture
payload = payload_fixture


def template(path):
    row = NativeJointInput(
        "slide", position=.125, velocity=.25, target_position=.375, target_velocity=.125,
        applied_force=15, kp=2, kd=.5, effort_limit=0,
    )
    asset = NativeAssetInstance("arm", path, position=(1., 2., 3.), joints=(row,), drive_mode="scalar_pd")
    return compile_phymeo_native(
        assets=(asset,), timestep=.002, gravity=(0, -9.81, 0), integrator="euler",
        static_shapes=(), rigid_shapes=(),
    )


@pytest.mark.parametrize("driver_limit", [0., .25])
def test_mimic_speed_bounds_follow_the_mapping_not_the_driver_clamp(tmp_path, driver_limit):
    pytest.importorskip("tyx")
    from native_assets.test_native_mimic import asset

    # The follower sees -2 times the original request, even for a zero driver limit.
    arm = replace(asset(tmp_path), prepare_follower_drives=True, joints=(
        NativeJointInput("driver", kp=0., kd=1., target_velocity=.8, velocity_limit=driver_limit),
        NativeJointInput("follower", kp=0., kd=1., velocity_limit=1.),
    ))
    model = compile_phymeo_native(
        assets=(arm,), timestep=.001, gravity=(0., 0., 0.), integrator="euler",
        static_shapes=(), rigid_shapes=(),
    )
    with closing(model.bind(1).create_cpu_runtime()) as rt:
        # The low-level CPU fixture bypasses the solver owner that binds this layout.
        rt._bind_layout(model)
        binding = rt.storage_binding()
        for sign in (1., -1.):
            if sign < 0:
                ticket = rt.begin_execution()
                binding.borrow("target_velocity", rt.writable_bank, write=True).assign(
                    np.array([[-.8]], np.float32), stream=binding.stream)
                rt.enqueue_update(ticket, compose_controls=True)
                rt.commit_execution(ticket)
            np.testing.assert_allclose(binding.borrow("ctrl", rt.active_bank).numpy(),
                                       [[sign * driver_limit, -sign]], atol=1.e-6)
            sample = rt.read_scalar_joint("arm::follower")
            assert sample["target_velocity"] == pytest.approx(-1.6 * sign)
            assert sample["effective_target_velocity"] == pytest.approx(-sign)


def test_substep_servo_bounds_only_the_velocity_request(urdf):
    pytest.importorskip("tyx")
    row = NativeJointInput("slide", velocity=.5, target_velocity=8., applied_force=5.,
                           kp=0., kd=0., damping=0., frictionloss=0., armature=0.)
    asset = NativeAssetInstance("arm", urdf, joints=(row,), drive_mode="scalar_pd")
    model = compile_phymeo_native(assets=(asset,), timestep=.001, gravity=(0., 0., 0.),
                                   integrator="euler", static_shapes=(), rigid_shapes=())
    pd = {"arm::slide": {"kp": 0., "kd": 1., "effort_limit": 3.}}
    with closing(model.bind(1).create_cpu_runtime(substep_pd=pd)) as rt:
        ticket = rt.begin_execution()
        rt.enqueue_step(ticket)
        rt.commit_execution(ticket)
        storage = rt.storage_binding()

        def read(name):
            return storage.borrow(name, rt.active_bank).numpy().item()

        assert read("target_velocity") == 8.
        assert read("qfrc_applied") == 5.
        assert read("ctrl") == pytest.approx(1.5)  # kd * (min(8, 2) - 0.5)
        assert read("qvel") == pytest.approx(.5 + .001 * (5. + 1.5) / 2.)


@pytest.mark.cuda
@pytest.mark.parametrize("nworld", [1, 8, 64])
def test_command_update_state_forward_and_masked_reset(urdf, payload, nworld, monkeypatch):
    compiled = template(urdf)
    assert compiled.scalar_controls == (("arm::slide", 0, 2, 0.5, 0.375, 0.125),)
    with compiled.bind(nworld).create_runtime(payload=payload) as runtime:
        storage = runtime.storage_binding()
        before = runtime.snapshot()
        targets = np.linspace(0.2, 0.4, nworld, dtype=np.float32)[:, None]
        velocities = np.resize(np.array([3., -3., .3], np.float32), (nworld, 1))
        old_bank = runtime.active_bank
        ticket = runtime.begin_execution()
        bank = runtime.writable_bank
        storage.borrow("target_position", bank, write=True).assign(targets, stream=storage.stream)
        storage.borrow("target_velocity", bank, write=True).assign(
            velocities, stream=storage.stream
        )
        with pytest.raises(RuntimeError, match="candidate"):
            storage.borrow("ctrl", bank, write=True)

        def forbidden(*args):
            raise AssertionError("commands must not run forward")

        with monkeypatch.context() as patch:
            patch.setattr(runtime._native, "_forward_runtime", forbidden)
            runtime.enqueue_update(ticket, compose_controls=True)
            runtime.complete_execution(ticket)
        assert runtime.active_bank == old_bank
        runtime.accept_execution(ticket)
        after = runtime.snapshot()
        for name in before:
            if name != "ctrl":
                np.testing.assert_array_equal(after[name], before[name])
        np.testing.assert_allclose(after["ctrl"], 2 * targets + 0.5 * np.clip(velocities, -2., 2.),
                                   atol=1e-6, rtol=0)
        np.testing.assert_array_equal(storage.borrow("target_velocity", runtime.active_bank).numpy(), velocities)
        with pytest.raises(ValueError, match="managed"):
            runtime.step(ctrl=targets)
        runtime.step()
        stepped = runtime.snapshot()
        mask = np.arange(nworld) % 2 == 0
        runtime.reset(mask)
        reset = runtime.snapshot()
        for name in before:
            np.testing.assert_array_equal(reset[name][~mask], stepped[name][~mask])
        target_read = storage.borrow("target_position", runtime.active_bank).numpy()
        np.testing.assert_array_equal(target_read[mask], 0.375)
        np.testing.assert_array_equal(target_read[~mask], targets[~mask])
        ticket = runtime.begin_execution()
        bank = runtime.writable_bank
        storage.borrow("qpos", bank, write=True).assign(
            np.full((nworld, 1), 0.2, np.float32), stream=storage.stream
        )
        forward = runtime._native._forward_runtime
        calls = []

        def counted(handle):
            calls.append(handle)
            return forward(handle)

        with monkeypatch.context() as patch:
            patch.setattr(runtime._native, "_forward_runtime", counted)
            runtime.enqueue_update(ticket, refresh_state=True)
            runtime.complete_execution(ticket)
            runtime.accept_execution(ticket)
        assert len(calls) == 1
        final = runtime.snapshot()
        np.testing.assert_array_equal(final["qpos"], np.float32(0.2))
        np.testing.assert_array_equal(final["time"], reset["time"])


@pytest.mark.cuda
def test_failed_composition_retains_accepted_control_and_recovers(urdf, payload):
    with template(urdf).bind(1).create_runtime(payload=payload) as runtime:
        storage = runtime.storage_binding()
        before = runtime.snapshot()
        bank = runtime.active_bank
        ticket = runtime.begin_execution()
        storage.borrow("target_position", runtime.writable_bank, write=True).assign(
            np.full((1, 1), np.finfo(np.float32).max, np.float32), stream=storage.stream
        )
        runtime.enqueue_update(ticket, compose_controls=True)
        with pytest.raises(RuntimeError, match="finite"):
            runtime.complete_execution(ticket)
        assert runtime.active_bank == bank
        runtime.discard_execution(ticket)
        for name, value in runtime.snapshot().items():
            np.testing.assert_array_equal(value, before[name])
        runtime.step()


@pytest.mark.cuda
def test_command_update_recovers_after_discarded_capacity_failure(urdf, payload):
    with template(urdf).bind(1).create_runtime(payload=payload) as runtime:
        before = runtime.snapshot()
        stream = runtime.storage_binding().stream
        ticket = runtime.begin_execution()
        bank = runtime._banks[runtime.writable_bank]
        # Inject a completed failing candidate; do not run a native kernel with
        # deliberately invalid counters. All three counts must be restored.
        for name, limit in (
            ("nacon", bank.naconmax),
            ("ncollision", bank.naconmax),
            ("nefc", bank.njmax),
        ):
            array = getattr(bank, name)
            array.assign(np.full(array.shape, limit + 1, np.int32), stream=stream)
        runtime._validation.enqueue(runtime.writable_bank, stream)
        runtime._pending["phase"] = "enqueued"
        with pytest.raises(RuntimeError, match="capacity"):
            runtime.complete_execution(ticket)
        runtime.discard_execution(ticket)
        ticket = runtime.begin_execution()
        runtime.enqueue_update(ticket, compose_controls=True)
        runtime.complete_execution(ticket)
        runtime.accept_execution(ticket)
        for name, value in runtime.snapshot().items():
            np.testing.assert_allclose(value, before[name], atol=1e-6, rtol=0)
