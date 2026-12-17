"""Predeclared C2b native device action cases; parent owns all execution."""

from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import fields, is_dataclass

import numpy as np
import pytest

from phymeo.backends.mujoco_runtime import MuJoCoControl, MuJoCoInitialState, MuJoCoRuntime
from phymeo.backends.mujoco_task_workspace import MuJoCoTyxTaskSpec
from phymeo.builders.mujoco_compiler import compile_mujoco_xml
from phymeo.training.resident_stepper import PhysicsStepFailure

MODES = ("interpret", pytest.param("cuda", marks=pytest.mark.cuda))
KEYS = (5, 41)
H = 0.002
INERTIAL = '<inertial pos=".02 -.01 .03" mass="1.2" fullinertia=".04 .05 .06 .001 -.001 .001"/>'
VISUAL = '<geom type="sphere" size=".04" contype="0" conaffinity="0"/>'
CHILD = f"""<body pos=".2 0 .1"><joint name="a" type="hinge" axis="0 1 0"
 damping=".03" armature=".02"/>{INERTIAL}{VISUAL}
 <body pos=".1 .1 0"><joint name="b" type="slide" axis="1 0 0"
 damping=".03" stiffness=".4" springref=".04"/>{INERTIAL}{VISUAL}</body></body>"""


def engine(case, mode, keys=KEYS):
    assert pytest.importorskip("mujoco").__version__ == "3.3.7"
    body = CHILD
    if case != "fixed":
        shape = '<geom type="sphere" size=".1"/>' if case == "mixed" else VISUAL
        body = f'<body pos="0 0 .099"><freejoint/>{INERTIAL}{shape}{CHILD}</body>'
    if case == "mixed":
        body = body.replace('name="a"', 'name="a" limited="true" range="-.5 .5"')
    ground = '<geom type="plane" size="2 2 .1"/>' if case == "mixed" else ""
    actuator = (
        ""
        if case == "mixed"
        else """<actuator><general joint="a"
      gaintype="fixed" gainprm="1.2" biastype="affine" biasprm="0 -.2 -.04"
      ctrllimited="true" ctrlrange="-.05 .05" forcelimited="true"
      forcerange="-.08 .08"/></actuator>"""
    )
    source = compile_mujoco_xml(
        f"""<mujoco><compiler angle="radian" autolimits="true"/>
      <option timestep=".002" gravity="0 0 -9.81" integrator="Euler" cone="pyramidal"
      iterations="128" tolerance="1e-10"/><default><geom condim="3" friction=".6 .02 .003"
      solref=".02 1"/></default><worldbody>{ground}{body}</worldbody>{actuator}</mujoco>""",
        require_asset=False,
    )
    model = source.fresh_native_model()
    initial = {}
    for key in keys:
        q, v = model.qpos0.copy(), np.full(model.nv, 0.015)
        if case != "fixed":
            orientation = np.array([1.0, 0.01, -0.015, 0.02])
            q[3:7] = orientation / np.linalg.norm(orientation)
            v[:6] = [0.025, -0.03, -0.01, 0.08, -0.05, 0.03]
        q[-1], v[-1] = (0.03, 0.02) if key == 5 else (0.04, 0.08)
        if case == "mixed":
            q[-2] = 0.501
        initial[key] = MuJoCoInitialState(q, v)
    return MuJoCoRuntime(
        source,
        mode=mode,
        world_keys=keys,
        initial_states=initial,
        contact_capacity=16,
        constraint_capacity=64,
    )


def exact(value):
    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, value.tobytes())
    if is_dataclass(value):
        return (
            type(value).__name__,
            tuple((f.name, exact(getattr(value, f.name))) for f in fields(value)),
        )
    if isinstance(value, Mapping):
        return tuple((k, exact(v)) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(exact(v) for v in value)
    return value


def state(e):
    return exact(e.snapshot())


def channels(e):
    model = e._model
    ctrl = None if model.nu == 0 else np.array([[0.12], [-0.11]], np.float32)
    force = np.full((2, model.nv), 0.017, np.float32)
    force[1] *= -1
    wrench = np.zeros((2, model.nbody, 6), np.float32)
    wrench[:, -1] = [0.03, -0.02, 0.04, 0.005, -0.004, 0.003]
    return (ctrl, force, wrench)


def device_values(stack, mode, values):
    tx = pytest.importorskip("tyx", exc_type=ModuleNotFoundError)

    result = []
    for value in values:
        if value is None:
            result.append(None)
        elif mode == "interpret":
            result.append(value.copy())
        else:
            item = tx.CudaArray(value)
            stack.callback(item.free)
            result.append(item)
    return tuple(result)


def submit(e, values, **kwargs):
    return e.set_controls_from_device(
        values[0],
        qfrc_applied=values[1],
        xfrc_applied=values[2],
        expected_revision=e.checkpoint_revision,
        **kwargs,
    )


def host_submit(e, values):
    e.set_controls(
        {
            key: MuJoCoControl(
                [] if values[0] is None else values[0][i],
                qfrc_applied=None if values[1] is None else values[1][i],
                xfrc_applied=None if values[2] is None else values[2][i],
            )
            for i, key in enumerate(e.world_keys)
        }
    )


@pytest.mark.parametrize("mode", MODES)
def test_real_task_policy_actions_and_complete_host_equivalence(mode):
    tx = pytest.importorskip("tyx", exc_type=ModuleNotFoundError)
    from _mujoco_io_test_kernels import policy

    with engine("fixed", mode) as e, engine("fixed", mode) as ref, ExitStack() as stack:
        spec = MuJoCoTyxTaskSpec((0,), (1,), scale=[1.2, -0.7], bias=[0.1, 0.2])
        with e.prepare_task_workspace(spec) as ws:
            frame = ws.refresh(expected_revision=e.checkpoint_revision)
            values = device_values(
                stack,
                mode,
                (np.zeros((2, 2), np.float32), np.zeros(2, np.float32), np.zeros(2, np.int32)),
            )
            runtime = tx.Runtime(backend="cuda" if mode == "cuda" else "cpu")
            stack.callback(runtime.close)
            stream = None
            if mode == "cuda":
                stream = tx.CudaStream()
                stack.callback(stream.close)
            ws.copy_to(frame, *values, stream=stream)
            actions = device_values(stack, mode, tuple(np.zeros_like(x) for x in channels(e)))
            with tx.use_runtime(runtime):
                options = dict(mode=mode)
                if stream is not None:
                    options["stream"] = stream
                policy(2, e._model.nu, e._model.nv, e._model.nbody, values[0], *actions, **options)
                runtime.sync()
            expected = tuple(
                x.copy() if mode == "interpret" else x.to_numpy(stream=stream) for x in actions
            )
            if stream is not None:
                stream.synchronize()
            revision = e.checkpoint_revision
            receipt = submit(e, actions, producer_stream=stream)
            assert receipt.source_revision == revision and receipt.revision == revision + 1
            assert receipt.binding["world_keys"] == KEYS
            with pytest.raises(ValueError):
                ws.readback(frame)
            host_submit(ref, expected)
            uploaded = e.counters["uploaded_bytes"]
            for _ in range(3):
                e.step(H)
                ref.step(H)
                assert state(e) == state(ref)
            assert e.counters["uploaded_bytes"] == uploaded
            assert e.counters["control_audit_downloaded_bytes"] == (
                sum(x.nbytes for x in expected) if mode == "cuda" else 0
            )
            assert e.counters["device_control_submissions"] == 1


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", ("fixed", "free", "mixed"))
def test_native_channels_clipping_coupling_and_omitted_channels(case, mode):
    with engine(case, mode) as e, engine(case, mode) as ref, ExitStack() as stack:
        original = channels(e)
        values = device_values(stack, mode, original)
        receipt = submit(e, values)
        host_submit(ref, original)
        for _ in range(3):
            e.step(H)
            ref.step(H)
            assert state(e) == state(ref)
        for key in KEYS:
            np.testing.assert_array_equal(
                e.snapshot()[key].last_step.stored_control.qfrc_applied,
                receipt.controls[key].qfrc_applied,
            )
        submit(e, (values[0], None, None))
        host_submit(ref, (original[0], None, None))
        e.step(H)
        ref.step(H)
        assert state(e) == state(ref)
        assert all(
            not np.any(s.held_control.qfrc_applied) and not np.any(s.held_control.xfrc_applied)
            for s in e.snapshot().values()
        )
        if case == "mixed":
            assert any(s.last_step.constraints for s in e.snapshot().values())


@pytest.mark.parametrize("mode", MODES)
def test_caller_lifetime_and_explicit_world_permutation(mode):
    with (
        engine("free", mode) as e,
        engine("free", mode, KEYS[::-1]) as permuted,
        ExitStack() as stack,
    ):
        original = channels(e)
        values = device_values(stack, mode, original)
        swapped = device_values(stack, mode, tuple(x[::-1].copy() for x in original))
        submit(e, values)
        submit(permuted, swapped)
        for value in values:
            if mode == "interpret":
                value.fill(17)
            else:
                value.free()
        e.step(H)
        permuted.step(H)
        for key in KEYS:
            assert exact(e.snapshot()[key]) == exact(permuted.snapshot()[key])
        # Row labels are a caller declaration, never inferred from numeric values.
        assert e._control_packet.binding["world_keys"] == KEYS
        assert permuted._control_packet.binding["world_keys"] == KEYS[::-1]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "bad", ("nan", "inf", "subnormal", "negative_subnormal", "shape", "dtype", "noncontiguous")
)
def test_bad_values_metadata_preserve_complete_previous_state(mode, bad):
    with engine("fixed", mode) as e, ExitStack() as stack:
        original = channels(e)
        values = device_values(stack, mode, original)
        submit(e, values)
        before, revision, old = state(e), e.checkpoint_revision, e._control_packet
        wrong = original[0].copy()
        if bad in ("nan", "inf", "subnormal", "negative_subnormal"):
            bits = {
                "nan": 0x7FC00001,
                "inf": 0x7F800000,
                "subnormal": 1,
                "negative_subnormal": 0x80000001,
            }[bad]
            wrong.view(np.uint32)[0, 0] = bits
        elif bad == "shape":
            wrong = np.zeros((2, 2), np.float32)
        elif bad == "dtype":
            wrong = wrong.astype(np.float64)
        else:
            if mode == "cuda":
                # Public TYX arrays are contiguous; an arbitrary strided HOST input is refused.
                wrong = np.zeros((2, 2), np.float32)[:, ::2]
            else:
                wrong = np.zeros((2, 2), np.float32)[:, ::2]
        invalid = wrong if bad == "noncontiguous" else device_values(stack, mode, (wrong,))[0]
        with pytest.raises((ValueError, TypeError)):
            submit(e, (invalid, values[1], values[2]))
        assert state(e) == before and e.checkpoint_revision == revision and e._control_packet is old
        e.step(H)  # The old accepted packet remains usable after a raw-bit rejection.


@pytest.mark.parametrize("mode", MODES)
def test_negative_zero_is_preserved_in_device_audit_and_physics_receipt(mode):
    with engine("fixed", mode) as e, ExitStack() as stack:
        original = channels(e)
        for value in original:
            value.view(np.uint32).flat[0] = 0x80000000
        values = device_values(stack, mode, original)
        receipt = submit(e, values)
        for value in (
            receipt.controls[KEYS[0]].ctrl,
            receipt.controls[KEYS[0]].qfrc_applied,
            receipt.controls[KEYS[0]].xfrc_applied,
        ):
            assert value.astype(np.float32).view(np.uint32).flat[0] == 0x80000000
        e.step(H)
        stored = e.snapshot()[KEYS[0]].last_step.stored_control
        for value in (stored.ctrl, stored.qfrc_applied, stored.xfrc_applied):
            assert value.astype(np.float32).view(np.uint32).flat[0] == 0x80000000


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("stage", ("copy", "audit", "pack"))
def test_late_submission_failure_never_publishes(mode, stage, monkeypatch):
    from phymeo.backends.mujoco_device_controls import _DeviceControlPacket

    with engine("fixed", mode) as e, ExitStack() as stack:
        values = device_values(stack, mode, channels(e))
        submit(e, values)
        before, revision, old = state(e), e.checkpoint_revision, e._control_packet
        name = {"copy": "_copy_native", "audit": "_audit", "pack": "_pack"}[stage]
        method = getattr(_DeviceControlPacket, name)

        def fail(self, *args, **kwargs):
            method(self, *args, **kwargs)
            raise RuntimeError("authored " + stage + " failure")

        with monkeypatch.context() as patch:
            patch.setattr(_DeviceControlPacket, name, fail)
            with pytest.raises(RuntimeError, match="authored"):
                submit(e, values)
        assert state(e) == before and e.checkpoint_revision == revision and e._control_packet is old
        e.step(H)


@pytest.mark.parametrize("mode", MODES)
def test_stale_alias_wrong_owner_and_closed_inputs(mode, monkeypatch):
    tx = pytest.importorskip("tyx", exc_type=ModuleNotFoundError)

    with engine("fixed", mode) as e, engine("fixed", mode) as other, ExitStack() as stack:
        values = device_values(stack, mode, channels(e))
        submit(e, values)
        before, revision = state(e), e.checkpoint_revision
        with pytest.raises(ValueError, match="revision"):
            e.set_controls_from_device(values[0], expected_revision=revision - 1)
        with pytest.raises(ValueError, match="owner"):
            e._control_packet.inputs(other)
        with pytest.raises(ValueError, match="alias"):
            submit(e, (e._device.controls, values[1], values[2]))
        with monkeypatch.context() as patch:
            patch.setattr(e, "_control_epoch", e._control_epoch + 1)
            with pytest.raises(ValueError, match="epoch"):
                e._control_packet.inputs(e)
        if mode == "cuda":
            freed = tx.CudaArray(np.zeros((2, 1), np.float32))
            freed.free()
            with pytest.raises(Exception):
                submit(e, (freed, values[1], values[2]))
            dead = tx.CudaStream()
            dead.close()
            with pytest.raises(Exception):
                submit(e, values, producer_stream=dead)
            with monkeypatch.context() as patch:
                patch.setattr(values[0], "device_ordinal", 1)
                with pytest.raises(ValueError, match="device"):
                    submit(e, values)
            with monkeypatch.context() as patch:
                live = tx.CudaStream()
                stack.callback(live.close)
                patch.setattr(live, "device_ordinal", 1)
                with pytest.raises(ValueError, match="stream"):
                    submit(e, values, producer_stream=live)
        assert state(e) == before and e.checkpoint_revision == revision


@pytest.mark.parametrize("mode", MODES)
def test_channel_overlap_refused(mode):
    tx = pytest.importorskip("tyx", exc_type=ModuleNotFoundError)

    with engine("fixed", mode) as e, ExitStack() as stack:
        values = device_values(stack, mode, channels(e))
        if mode == "interpret":
            overlapping = values[1][:, :1]
        else:
            overlapping = tx.CudaArray.from_external(
                int(values[1].device_ptr), (2, 1), np.float32, owner=values[1]
            )
            stack.callback(overlapping.free)
        with pytest.raises(ValueError, match="overlap|storage"):
            submit(e, (overlapping, values[1], values[2]))


@pytest.mark.parametrize("mode", MODES)
def test_physics_failure_reset_restore_and_host_supersession(mode, monkeypatch):
    with engine("free", mode) as e, ExitStack() as stack:
        values = device_values(stack, mode, channels(e))
        submit(e, values)
        held, revision = exact(e._controls), e.checkpoint_revision
        before = state(e)
        advance = e._device.advance

        def rejected(*args):
            advance(*args)
            raise RuntimeError("authored physics fault")

        with monkeypatch.context() as patch:
            patch.setattr(e._device, "advance", rejected)
            with pytest.raises(PhysicsStepFailure):
                e.step(H)
        assert (
            state(e) == before and exact(e._controls) == held and e.checkpoint_revision == revision
        )
        e.step(H)
        cp = e.checkpoint()
        old_packet, before_restore = e._control_packet, state(e)

        def fail_restore(*args, **kwargs):
            raise RuntimeError("authored restore allocation")

        with monkeypatch.context() as patch:
            patch.setattr(e, "_build_device", fail_restore)
            with pytest.raises(RuntimeError, match="authored restore"):
                e.restore(cp, expected_revision=e.checkpoint_revision)
        assert e._control_packet is old_packet and state(e) == before_restore
        e.step(H)
        expected = state(e)
        e.restore(cp, expected_revision=e.checkpoint_revision)
        assert e._control_packet is None
        e.step(H)
        assert state(e) == expected
        submit(e, values)
        keep = exact(e._controls[KEYS[1]])
        e.reset(keys=(KEYS[0],))
        assert e._control_packet is None and exact(e._controls[KEYS[1]]) == keep
        assert not np.any(e._controls[KEYS[0]].ctrl)
        submit(e, values)
        host_submit(e, channels(e))
        assert e._control_packet is None
        e.step(H)


@pytest.mark.parametrize("mode", MODES)
def test_post_commit_cleanup_failure_is_retained_and_close_attempts_all(mode, monkeypatch):
    e = engine("fixed", mode)
    try:
        with ExitStack() as stack:
            values = device_values(stack, mode, channels(e))
            submit(e, values)
            first = e._control_packet
            first_close = first.close
            attempts = []

            def fail_first():
                attempts.append("first")
                raise RuntimeError("authored cleanup")

            with monkeypatch.context() as patch:
                patch.setattr(first, "close", fail_first)
                receipt = submit(e, values)
                second = e._control_packet
                assert receipt.revision == e.checkpoint_revision
                assert first in e._control_retired
                assert e.control_cleanup_errors
                second_close = second.close

                def fail_second():
                    attempts.append("second")
                    raise RuntimeError("second cleanup")

                patch.setattr(second, "close", fail_second)
                attempts.clear()
                with pytest.raises(ExceptionGroup):
                    e.close()
                assert attempts == ["first", "second"]
                assert first in e._control_retired and second in e._control_retired
            first_close()
            second_close()
            e.close()
            assert not e._control_retired
    finally:
        e.close()


@pytest.mark.parametrize("mode", MODES)
def test_action_receipt_remains_immutable_after_runtime_close(mode):
    with ExitStack() as stack:
        e = engine("fixed", mode)
        stack.callback(e.close)
        receipt = submit(e, device_values(stack, mode, channels(e)))
        saved = exact(receipt)
        with pytest.raises(TypeError):
            receipt.controls[KEYS[0]] = MuJoCoControl([0.0])
        with pytest.raises(ValueError):
            receipt.controls[KEYS[0]].ctrl[0] = 2
        e.close()
        assert exact(receipt) == saved


@pytest.mark.slow
@pytest.mark.parametrize("mode", MODES)
def test_native_width_boundary_free_root_twenty_nine_actuators(mode):
    """Independent inline nq36/nv35/nu29 positive-mass articulated batch."""
    assert pytest.importorskip("mujoco").__version__ == "3.3.7"
    branches, motors = [], []
    axes = ("1 0 0", "0 1 0", "0 0 1")
    for joint in range(29):
        kind = "slide" if joint % 4 == 0 else "hinge"
        position = f"{0.04 * (joint % 5)} {0.03 * (joint // 5)} .05"
        branches.append(f"""<body name="branch{joint}" pos="{position}">
          <joint name="joint{joint}" type="{kind}" axis="{axes[joint % 3]}"
          damping=".03" armature=".02"/>
          <inertial pos=".01 -.005 .007" mass=".2" diaginertia=".004 .005 .006"/>
          <geom type="sphere" size=".025" contype="0" conaffinity="0"/></body>""")
        motors.append(f"""<motor name="motor{joint}" joint="joint{joint}" gear="1"
          ctrllimited="true" ctrlrange="-.3 .3"/>""")
    xml = f"""<mujoco model="device-action-capacity"><compiler angle="radian"/>
      <option timestep=".002" gravity="0 0 -9.81" integrator="Euler"/>
      <worldbody><body name="root" pos=".1 -.05 1.2"><freejoint/>
      <inertial pos=".02 -.01 .03" mass="3" fullinertia=".4 .5 .6 .01 -.01 .01"/>
      <geom type="box" size=".07 .06 .05" contype="0" conaffinity="0"/>
      {"".join(branches)}</body></worldbody><actuator>{"".join(motors)}</actuator></mujoco>"""
    compilation = compile_mujoco_xml(xml, require_asset=False)
    model = compilation.fresh_native_model()
    assert (model.nq, model.nv, model.nu, model.nbody) == (36, 35, 29, 31)
    initial = {}
    for world, key in enumerate(KEYS):
        sign = 1 if world == 0 else -1
        q, v = model.qpos0.copy(), np.zeros(35)
        orientation = np.array([1.0, 0.02, -0.03, 0.01])
        q[3:7] = orientation / np.linalg.norm(orientation)
        q[0] = q[0] + world * 0.01
        q[7:] = [sign * 0.001 * (joint + 1) for joint in range(29)]
        v[:6] = np.array([0.02, -0.01, 0.03, 0.04, -0.03, 0.02]) * sign
        v[6:] = [sign * 0.005 * (joint + 1) for joint in range(29)]
        initial[key] = MuJoCoInitialState(q, v)
    ctrl = np.array(
        [[sign * 0.01 * (joint + 1) for joint in range(29)] for sign in (1, -1)], np.float32
    )
    qfrc = np.array(
        [[sign * 0.0005 * (dof + 1) for dof in range(35)] for sign in (1, -1)], np.float32
    )
    xfrc = np.zeros((2, 31, 6), np.float32)
    for world, sign in enumerate((1, -1)):
        for body in range(1, 31):
            xfrc[world, body] = [sign * 0.0002 * body * (axis + 1) for axis in range(6)]
    assert np.all(ctrl != 0) and np.all(qfrc != 0) and np.all(xfrc[:, 1:] != 0)
    declarations = dict(
        world_keys=KEYS,
        initial_states=initial,
        mode=mode,
        contact_capacity=16,
        constraint_capacity=64,
    )
    with (
        MuJoCoRuntime(compilation, **declarations) as e,
        MuJoCoRuntime(compilation, **declarations) as reference,
        ExitStack() as stack,
    ):
        assert e.capabilities["domain"] == "free-root-hinge-slide-no-contact-v1"
        assert (e.capabilities["nq"], e.capabilities["nv"], e.capabilities["nu"]) == (36, 35, 29)
        values = device_values(stack, mode, (ctrl, qfrc, xfrc))
        receipt = submit(e, values)
        assert receipt.binding["native_layout"] == (36, 35, 29, 31)
        assert receipt.binding["world_keys"] == KEYS
        host_submit(reference, (ctrl, qfrc, xfrc))
        for tick in range(1, 4):
            assert all(e.step(H).values()) and all(reference.step(H).values())
            assert state(e) == state(reference)
            for key in KEYS:
                published = e.snapshot()[key]
                assert published.tick == tick
                assert published.q.shape == (36,) and published.v.shape == (35,)
                assert published.last_step.dynamics.mass_matrix.shape == (35, 35)
                assert published.last_step.control.ctrl.shape == (29,)
                assert exact(published.last_step.stored_control) == exact(receipt.controls[key])


@pytest.mark.parametrize("mode", MODES)
def test_action_packets_borrow_live_runtime_and_reuse_compilation(mode, monkeypatch):
    pytest.importorskip("tyx", exc_type=ModuleNotFoundError)

    from phymeo.backends.mujoco_device_controls import _DeviceControlPacket
    from phymeo.backends.mujoco_tyx._control_kernels import pack

    with engine("fixed", mode) as e, engine("fixed", mode) as reference, ExitStack() as stack:
        runtime = e._device.runtime
        original_pack = _DeviceControlPacket._pack
        compiled, packets = [], []

        def inspect_pack(packet):
            assert packet.runtime is runtime and not runtime.closed
            assert len(packet.buffers) == 5
            assert all(
                getattr(close, "__self__", None) is not runtime for close in packet.resources
            )
            previous = e._control_packet
            for i, current in enumerate(packet.buffers):
                others = packet.buffers[:i]
                if previous is not None:
                    assert not previous.closed
                    others = [*others, *previous.buffers]
                for other in others:
                    assert current is not other
                    if mode == "interpret":
                        assert not np.shares_memory(current, other)
                    else:
                        a, b = int(current.device_ptr), int(other.device_ptr)
                        assert a + current.nbytes <= b or b + other.nbytes <= a
            if previous is not None and mode == "cuda":
                assert packet.stream is not previous.stream
            original_pack(packet)
            if mode == "cuda":
                entries = [
                    entry[2] for entry in runtime._gpu_execution_cache.values() if entry[0] is pack
                ]
                assert entries and all(value is entries[0] for value in entries)
                if compiled:
                    assert all(value is compiled[0] for value in entries)
                else:
                    compiled.append(entries[0])
            packets.append(packet)

        with monkeypatch.context() as patch:
            patch.setattr(_DeviceControlPacket, "_pack", inspect_pack)
            for scale in (1.0, 0.5, -0.5):
                raw = tuple(value * np.float32(scale) for value in channels(e))
                inputs = device_values(stack, mode, raw)
                submit(e, inputs)
                host_submit(reference, raw)
                assert e._device.runtime is runtime and not runtime.closed
                for retired in packets[:-1]:
                    assert retired.closed
                    retired.close()  # Idempotent packet cleanup cannot close its borrowed Runtime.
                    assert not runtime.closed
                e.step(H)
                reference.step(H)
                assert state(e) == state(reference)
        assert len(packets) == 3
        assert e.counters["device_control_submissions"] == 3
        assert e.counters["control_pack_kernels"] == 3
        if mode == "cuda":
            assert len(compiled) == 1
            assert e.counters["control_audit_downloaded_bytes"] == 3 * sum(
                value.nbytes for value in channels(e)
            )
    assert runtime.closed  # The physical owner, rather than any packet, closes it.


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("stage", ("audit", "pack"))
def test_failed_staging_keeps_borrowed_runtime_and_previous_action(mode, stage, monkeypatch):
    from phymeo.backends.mujoco_device_controls import _DeviceControlPacket

    with engine("fixed", mode) as e, engine("fixed", mode) as reference, ExitStack() as stack:
        raw = channels(e)
        inputs = device_values(stack, mode, raw)
        submit(e, inputs)
        host_submit(reference, raw)
        runtime, accepted = e._device.runtime, e._control_packet
        before, revision = state(e), e.checkpoint_revision
        captured = []
        if stage == "audit":
            invalid = tuple(value.copy() for value in raw)
            invalid[0].view(np.uint32)[0, 0] = 0x7FC00001
            candidate = device_values(stack, mode, invalid)
            name, error, message = "_audit", ValueError, "finite"
        else:
            candidate = device_values(stack, mode, tuple(value.copy() for value in raw))
            name, error, message = "_pack", RuntimeError, "authored pack failure"
        original = getattr(_DeviceControlPacket, name)

        def fail(packet, *args, **kwargs):
            captured.append(packet)
            assert packet.runtime is runtime
            result = original(packet, *args, **kwargs)
            if stage == "pack":
                raise RuntimeError("authored pack failure after actual completed pack")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(_DeviceControlPacket, name, fail)
            with pytest.raises(error, match=message):
                submit(e, candidate)
        assert len(captured) == 1 and captured[0].closed and not captured[0].resources
        assert e._device.runtime is runtime and not runtime.closed
        assert e._control_packet is accepted and e.checkpoint_revision == revision
        assert state(e) == before
        e.step(H)
        reference.step(H)
        assert state(e) == state(reference)
        # Fresh source arrays after failed packet retirement still reach the cached kernel.
        fresh = device_values(stack, mode, tuple(value.copy() for value in raw))
        submit(e, fresh)
        host_submit(reference, raw)
        assert e._control_packet.runtime is runtime and not runtime.closed
        e.step(H)
        reference.step(H)
        assert state(e) == state(reference)


@pytest.mark.parametrize("mode", MODES)
def test_retired_packet_cleanup_retry_does_not_close_borrowed_runtime(mode):
    with engine("fixed", mode) as e, engine("fixed", mode) as reference, ExitStack() as stack:
        raw = channels(e)
        inputs = device_values(stack, mode, raw)
        submit(e, inputs)
        first, runtime = e._control_packet, e._device.runtime
        assert first.runtime is runtime
        attempts = []
        close_stream = first.resources[0] if mode == "cuda" else None

        def fail_once():
            attempts.append("cleanup")
            assert not runtime.closed
            if len(attempts) == 1:
                raise RuntimeError("authored retryable packet cleanup")
            if close_stream is not None:
                close_stream()

        if mode == "cuda":
            # The packet registers its own stream before allocating its buffers.
            # A failed stream remains live until this retained closer succeeds.
            first.resources[0] = fail_once
        else:
            first.resources.append(fail_once)
        revision = e.checkpoint_revision
        receipt = submit(e, device_values(stack, mode, tuple(value.copy() for value in raw)))
        second = e._control_packet
        assert receipt.revision == revision + 1 == e.checkpoint_revision
        assert first.closed and first in e._control_retired and e.control_cleanup_errors
        assert second.runtime is runtime and not runtime.closed
        host_submit(reference, raw)
        e.step(H)
        reference.step(H)
        assert state(e) == state(reference)
        first.close()
        assert attempts == ["cleanup", "cleanup"] and not first.resources
        assert not runtime.closed
        submit(e, device_values(stack, mode, tuple(value.copy() for value in raw)))
        assert not e._control_retired and not e.control_cleanup_errors
        assert second.closed and not runtime.closed
        host_submit(reference, raw)
        e.step(H)
        reference.step(H)
        assert state(e) == state(reference)


@pytest.mark.parametrize("mode", MODES)
def test_borrowed_runtime_follows_reset_restore_owner_replacement(mode, monkeypatch):
    with engine("free", mode) as e, ExitStack() as stack:
        raw = channels(e)
        inputs = device_values(stack, mode, raw)
        submit(e, inputs)
        first, runtime = e._control_packet, e._device.runtime
        assert first.runtime is runtime
        e.step(H)
        checkpoint = e.checkpoint()
        before, revision = state(e), e.checkpoint_revision

        def reject_replacement(*args, **kwargs):
            raise RuntimeError("authored replacement allocation")

        with monkeypatch.context() as patch:
            patch.setattr(e, "_build_device", reject_replacement)
            with pytest.raises(RuntimeError, match="authored replacement"):
                e.restore(checkpoint, expected_revision=revision)
        assert state(e) == before and e.checkpoint_revision == revision
        assert e._control_packet is first and e._device.runtime is runtime and not runtime.closed
        e.step(H)
        expected = state(e)
        stale_revision = e.checkpoint_revision
        e.restore(checkpoint, expected_revision=stale_revision)
        replacement = e._device.runtime
        assert replacement is not runtime and runtime.closed and not replacement.closed
        assert first.closed and e._control_packet is None
        with pytest.raises(ValueError, match="owner"):
            first.inputs(e)
        with pytest.raises(ValueError, match="revision"):
            e.set_controls_from_device(inputs[0], expected_revision=stale_revision)
        submit(e, device_values(stack, mode, tuple(value.copy() for value in raw)))
        second = e._control_packet
        assert second.runtime is replacement
        e.step(H)
        assert state(e) == expected
        kept = exact(e._controls[KEYS[1]])
        e.reset(keys=(KEYS[0],))
        reset_runtime = e._device.runtime
        assert reset_runtime is not replacement and replacement.closed and not reset_runtime.closed
        assert second.closed and e._control_packet is None
        assert exact(e._controls[KEYS[1]]) == kept
        with pytest.raises(ValueError, match="owner"):
            second.inputs(e)
        submit(e, device_values(stack, mode, tuple(value.copy() for value in raw)))
        assert e._control_packet.runtime is reset_runtime
        assert all(e.step(H).values())


@pytest.mark.parametrize("mode", MODES)
def test_buffer_cleanup_retry_after_stream_closed_keeps_physical_runtime(mode):
    with engine("fixed", mode) as e, engine("fixed", mode) as reference, ExitStack() as stack:
        raw = channels(e)
        inputs = device_values(stack, mode, raw)
        submit(e, inputs)
        first, runtime = e._control_packet, e._device.runtime
        attempts = []
        close_buffer = None
        if mode == "cuda":
            target = first.native[0]
            slots = [
                i
                for i, close in enumerate(first.resources)
                if getattr(close, "__self__", None) is target
            ]
            assert len(slots) == 1
            close_buffer = first.resources[slots[0]]

        def fail_buffer_once():
            attempts.append("buffer")
            assert not runtime.closed
            if len(attempts) == 1:
                raise RuntimeError("authored buffer cleanup before actual free")
            if close_buffer is not None:
                close_buffer()

        if mode == "cuda":
            first.resources[slots[0]] = fail_buffer_once
        else:
            first.resources.append(fail_buffer_once)
        revision = e.checkpoint_revision
        receipt = submit(e, device_values(stack, mode, tuple(value.copy() for value in raw)))
        assert receipt.revision == e.checkpoint_revision == revision + 1
        assert first in e._control_retired and e.control_cleanup_errors
        assert first.closed and first.stream is None
        assert first.resources == [fail_buffer_once] and attempts == ["buffer"]
        assert e._control_packet.runtime is runtime and not runtime.closed
        first.close()
        assert attempts == ["buffer", "buffer"] and not first.resources
        assert first.stream is None and not runtime.closed
        submit(e, device_values(stack, mode, tuple(value.copy() for value in raw)))
        assert not e._control_retired and not e.control_cleanup_errors
        host_submit(reference, raw)
        e.step(H)
        reference.step(H)
        assert state(e) == state(reference)


@pytest.mark.cuda
def test_deferred_cuda_action_is_validated_now_and_readable_after_retirement():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA Torch")
    with engine("fixed", "cuda") as e, ExitStack() as stack:
        values = channels(e)
        values[0][1, 0] = np.float32(-0.0)
        external = device_values(stack, "cuda", values)
        receipt = submit(e, external, defer_host_copy=True)
        # Neither submission nor retirement may construct all host control records.
        assert e.counters["control_audit_downloaded_bytes"] == 0
        assert e.counters["control_audit_status_downloaded_bytes"] == 12
        revision = e.checkpoint_revision
        invalid = values[1].copy()
        invalid[0, 0] = np.nextafter(np.float32(0), np.float32(-1))
        external[1].copy_from(invalid)
        with pytest.raises(ValueError, match="normal-or-zero"):
            submit(e, external, defer_host_copy=True)
        assert e.checkpoint_revision == revision
        invalid[0, 0] = np.nan
        external[1].copy_from(invalid)
        with pytest.raises(ValueError, match="finite"):
            submit(e, external, defer_host_copy=True)
        assert e.checkpoint_revision == revision
        external[1].copy_from(values[1])
        submit(e, external, defer_host_copy=True)
    # Both the producer allocations and runtime have been closed.
    assert tuple(receipt.controls) == KEYS
    for i, key in enumerate(KEYS):
        row = receipt.controls[key]
        for expected, actual in zip(
            values, (row.ctrl, row.qfrc_applied, row.xfrc_applied), strict=True
        ):
            assert actual.tobytes() == expected[i].astype(np.float64).tobytes()
            assert not actual.flags.writeable
