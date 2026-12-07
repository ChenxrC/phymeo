"""PR06: device publication boundaries plus an independent scalar dynamics oracle."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from phymeo import sim
from phymeo.backends._resident_tree_world import TreeWorldCheckpoint
from phymeo.sim import _device_tyx
from phymeo.sim._device_tyx import DeviceTyx
from phymeo.sim._publication import KnownRejection
from phymeo.training.resident_stepper import PhysicsStepFailure

SLIDER = """<robot name="scalar"><link name="base"/><link name="mass">
<inertial><mass value="2"/><inertia ixx="0.25" iyy="0.25" izz="0.25"
ixy="0" ixz="0" iyz="0"/></inertial></link>
<joint name="slide" type="prismatic"><parent link="base"/><child link="mass"/>
<axis xyz="0 0 1"/><limit lower="-2" upper="2" effort="100" velocity="20"/>
</joint></robot>"""


def model_and_control(tmp_path, *, q=0.0, driven=True):
    path = tmp_path / "scalar.urdf"
    path.write_text(SLIDER, encoding="utf-8")
    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, 0))
    arm = builder.add_urdf(path, actuated_joints=None if driven else ())
    builder.set_initial_state(arm, q=[q], qd=[0])
    model = builder.finalize()
    control = model.control()
    if driven:
        control.set_joint_targets(arm, q=[q], feedforward=[1])
    return model, control


class BoundaryScene:
    """Protocol fault injection only: this fake is never used as a physics oracle."""

    def __init__(self, declaration):
        self.world = declaration.worlds[0]
        self.q = self.world.initial_state.q.astype(np.float32)
        self.v = self.world.initial_state.v.astype(np.float32)
        self.tick, self.time = 0, 0.0
        self.needs_reset = False
        self.closed = False
        self.calls = 0
        self.uploads = 0

    def snapshot(self, keys):
        raw = TreeWorldCheckpoint(17, (), self.tick, tuple(self.q), tuple(self.v),
                                  (0.0,), (), (), (0.0,))
        return {17: SimpleNamespace(raw=raw, tick=self.tick, time_s=self.time)}

    def set_controls(self, controls):
        self.uploads += 1

    def step(self, dt):
        self.calls += 1
        self.tick += 1
        self.time += float(np.float32(dt))
        return {17: True}

    def stats(self):
        return {"batch": {"completed_steps": self.calls}}

    def close(self):
        self.closed = True


@pytest.fixture
def boundary(tmp_path, monkeypatch):
    model, control = model_and_control(tmp_path, q=0.1)
    scenes = []

    def compile_boundary(declaration, **kwargs):
        scene = BoundaryScene(declaration)
        scenes.append(scene)
        return scene

    monkeypatch.setattr(_device_tyx, "compile_scene", compile_boundary)
    with DeviceTyx(model, mode="interpret", joint_limits="metadata_only") as device:
        yield device, model, control, scenes


@pytest.mark.parametrize("options", [
    {"mode": "musa"}, {"mode": "cpu_cpp"}, {"mode": "host"},
    {"precision": "float64"}, {"joint_limits": "enforce"},
    {"contact_mode": "device_patch"}, {"precompile": True},
])
def test_unsupported_contract_fails_before_runtime_allocation(tmp_path, monkeypatch, options):
    model, _ = model_and_control(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("unsupported contract reached compiler")

    monkeypatch.setattr(_device_tyx, "compile_scene", forbidden)
    selected = {"mode": "interpret", "joint_limits": "metadata_only", **options}
    with pytest.raises(ValueError):
        DeviceTyx(model, **selected)


def test_native_initial_rounding_and_header_isolation(boundary):
    device, model, _, _ = boundary
    frame = device.read_frame()
    assert frame.q.dtype == frame.qd.dtype == np.float32
    assert frame.precision == "float32"
    assert frame.q[0] == np.float32(0.1)
    assert float(frame.q[0]) != model.initial_q[0]
    assert frame.requested_dt_s is frame.effective_dt_s is None
    for name in ("q", "qd", "drive_effort", "generalized_applied"):
        value = getattr(frame, name)
        with pytest.raises(ValueError):
            value.setflags(write=True)
        value.shape = (1, 1)
        value.dtype = np.uint8
        assert getattr(frame, name).shape == (1,)
        assert getattr(frame, name).dtype == np.float32


@pytest.mark.parametrize("dt", [0, -1, True, np.nan, np.inf, 1e-50, 1e50])
def test_invalid_dt_never_uploads_or_steps(boundary, dt):
    device, _, control, scenes = boundary
    with pytest.raises(ValueError):
        device.advance(control.freeze(), dt)
    assert scenes[0].calls == scenes[0].uploads == 0
    assert not device.needs_reset


def test_wrong_packet_and_dynamic_cap_are_rejected_before_upload(boundary):
    device, _, control, scenes = boundary
    packet = control.freeze()
    for invalid in (replace(packet, world_keys=(3,)),
                    replace(packet, _limit=np.array([50.], dtype=np.float64).tobytes())):
        with pytest.raises(ValueError):
            device.advance(invalid, 0.001)
    assert scenes[0].calls == scenes[0].uploads == 0
    assert not device.needs_reset


def test_single_step_rounds_clock_and_reset_rebuilds_generation(boundary):
    device, model, control, scenes = boundary
    before = device.read_frame()
    frame = device.advance(control.freeze(), 0.001)
    assert frame.tick == scenes[0].calls == 1
    assert frame.requested_dt_s == 0.001
    assert frame.effective_dt_s == float(np.float32(0.001))
    assert frame.time_s == frame.effective_dt_s
    assert before.tick == 0
    reset = device.reset()
    assert scenes[0].closed and len(scenes) == 2
    assert reset.runtime_id == before.runtime_id
    assert reset.model_id == model.model_id
    assert reset.generation == before.generation + 1
    assert reset.tick == 0 and reset.time_s == 0
    device.close()
    device.close()
    with pytest.raises(RuntimeError, match="closed"):
        device.advance(control.freeze(), 0.001)


def test_known_rejection_needs_complete_unchanged_readback(boundary, monkeypatch):
    device, _, control, scenes = boundary
    scene = scenes[0]
    before = device.read_frame()
    error = PhysicsStepFailure("candidate rejected", accepted_worlds={17: False})

    def rejected(dt):
        raise error

    monkeypatch.setattr(scene, "step", rejected)
    with pytest.raises(KnownRejection) as caught:
        device.advance(control.freeze(), 0.001)
    assert caught.value.__cause__ is error
    assert not device.needs_reset and device.read_frame() == before


@pytest.mark.parametrize("fault", ["unknown", "changed", "readback", "wrong_clock", "bad_mask"])
def test_ambiguous_or_committed_readback_failure_poison_owner(boundary, monkeypatch, fault):
    device, _, control, scenes = boundary
    scene = scenes[0]
    before = device.read_frame()
    step = scene.step

    def failing(dt):
        if fault == "unknown":
            raise RuntimeError("device launch unknown")
        result = step(dt)
        if fault == "changed":
            raise PhysicsStepFailure("false rejection", accepted_worlds={17: False})
        if fault == "readback":
            monkeypatch.setattr(scene, "snapshot", lambda keys: {})
        if fault == "wrong_clock":
            scene.time += 1
        return {18: True} if fault == "bad_mask" else result

    monkeypatch.setattr(scene, "step", failing)
    with pytest.raises(PhysicsStepFailure) as caught:
        device.advance(control.freeze(), 0.001)
    assert not isinstance(caught.value, KnownRejection)
    assert device.needs_reset and device.read_frame() == before
    if fault in ("readback", "wrong_clock"):
        assert caught.value.acceptance_known
        assert dict(caught.value.accepted_worlds) == {17: True}
    else:
        assert not caught.value.acceptance_known
    with pytest.raises(RuntimeError, match="reset"):
        device.advance(control.freeze(), 0.001)
    assert device.reset().generation == 1
    assert not device.needs_reset


def test_reentrant_advance_is_blocked(boundary, monkeypatch):
    device, _, control, scenes = boundary
    original = scenes[0].set_controls

    def upload(controls):
        with pytest.raises(RuntimeError, match="flight"):
            device.advance(control.freeze(), 0.001)
        return original(controls)

    monkeypatch.setattr(scenes[0], "set_controls", upload)
    assert device.advance(control.freeze(), 0.001).tick == 1


def test_failed_reset_preserves_confirmed_generation_and_requires_recovery(boundary, monkeypatch):
    device, _, control, scenes = boundary
    before = device.advance(control.freeze(), 0.001)
    compile_again = device._compile

    def failing_compile():
        raise RuntimeError("injected rebuild failure")

    monkeypatch.setattr(device, "_compile", failing_compile)
    with pytest.raises(RuntimeError, match="rebuild"):
        device.reset()
    assert scenes[0].closed
    assert device.needs_reset and device.read_frame() == before
    monkeypatch.setattr(device, "_compile", compile_again)
    assert device.reset().generation == before.generation + 1
    assert not device.needs_reset


def test_bad_initial_readback_closes_allocated_runtime(tmp_path, monkeypatch):
    model, _ = model_and_control(tmp_path)
    allocated = []

    def bad_compile(declaration, **kwargs):
        scene = BoundaryScene(declaration)
        scene.tick = 1
        allocated.append(scene)
        return scene

    monkeypatch.setattr(_device_tyx, "compile_scene", bad_compile)
    with pytest.raises(ValueError, match="step zero"):
        DeviceTyx(model, mode="interpret", joint_limits="metadata_only")
    assert allocated[0].closed


@pytest.mark.tyx
def test_device_scalar_force_oracle_and_real_reset(tmp_path, tyx_mode, monkeypatch):
    """Mass=2 kg, force=1 N: v_k=k*h/2; q_k=k*(k+1)*h**2/4."""
    model, control = model_and_control(tmp_path)
    with DeviceTyx(model, mode=tyx_mode, joint_limits="metadata_only",
                   cache_root=tmp_path / "cache") as device:
        original = device._scene.step
        calls = []

        def counted(dt, **kwargs):
            calls.append(dt)
            return original(dt, **kwargs)

        monkeypatch.setattr(device._scene, "step", counted)
        h = 1 / 128
        for k in range(1, 5):
            frame = device.advance(control.freeze(), h)
            assert frame.tick == len(calls) == k
            assert frame.time_s == k * h
            assert frame.q.dtype == np.float32
            np.testing.assert_allclose(frame.q, [k * (k + 1) * h*h / 4], rtol=3e-5, atol=2e-7)
            np.testing.assert_allclose(frame.qd, [k * h / 2], rtol=3e-5, atol=2e-7)
            np.testing.assert_allclose(frame.drive_effort, [1], rtol=3e-5, atol=2e-7)
            # The fixed-tree checkpoint includes motor effort in total generalized load.
            np.testing.assert_array_equal(frame.generalized_applied, [1])
        assert device.stats()["compiled_scene"]["batch"]["completed_steps"] == 4
        reset = device.reset()
        assert reset.generation == 1 and reset.tick == 0
        np.testing.assert_array_equal(reset.q, [0])
        np.testing.assert_array_equal(reset.qd, [0])
        # Default command is zero force; rebuilding must not retain the prior feedforward.
        rest = device.advance(model.control().freeze(), h)
        np.testing.assert_array_equal(rest.q, [0])
        np.testing.assert_array_equal(rest.qd, [0])


@pytest.mark.tyx
def test_device_passive_joint_is_not_driven(tmp_path, tyx_mode):
    model, control = model_and_control(tmp_path, driven=False)
    assert model.nd == 0
    with DeviceTyx(model, mode=tyx_mode, joint_limits="metadata_only",
                   cache_root=tmp_path / "cache") as device:
        frame = device.advance(control.freeze(), 1 / 128)
        np.testing.assert_array_equal(frame.q, [0])
        np.testing.assert_array_equal(frame.drive_effort, [0])


@pytest.mark.tyx
def test_real_two_joint_smoke_records_complete_measurement_scope(tmp_path, tyx_mode):
    from phymeo.sim._device_smoke import run

    result = run(mode=tyx_mode, steps=2, warmup=1, cache_root=tmp_path / "cache",
                 compare_host=True)
    assert result["status"] == "passed" and result["mode"] == tyx_mode
    assert result["final"]["tick"] == 3
    assert result["reset"]["generation"] == 1
    assert len(result["timings_s"]["later_advances"]) == 2
    assert result["counter_delta_measured_steps"]["completed_steps"] == 2
    assert result["host_comparison"]["dt"] == "same effective dt"
    assert result["tyx"]["version"]
