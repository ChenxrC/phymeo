"""Native MuJoCo-TYX binding; never counts as a Phymeo Model/contact-law conversion."""

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from phymeo import sim
from phymeo.backends.mujoco_runtime import MuJoCoControl, MuJoCoInitialState
from phymeo.backends.mujoco_tyx_state import MuJoCoTyxIntegrationState
from phymeo.builders.mujoco_compiler import MuJoCoCompilation, MuJoCoSource
from phymeo.sim import _device_mujoco
from phymeo.sim._device_mujoco import DeviceMuJoCo
from phymeo.sim._host_batch import HostBatch
from phymeo.sim._publication import KnownRejection
from phymeo.training.resident_stepper import PhysicsStepFailure

H = 1 / 128


def native_xml(*, contact=False):
    plane = '<geom name="floor" type="plane" size="1 1 .1" condim="1" friction="0 0 0"/>' if contact else ""
    collision = 'condim="1" friction="0 0 0"' if contact else 'contype="0" conaffinity="0"'
    return f'''<mujoco><option timestep="{H}" gravity="0 0 0" integrator="Euler"/>
    <worldbody>{plane}<body name="mass" pos="0 0 .09375">
    <joint name="slide" type="slide" axis="0 0 1" limited="false"/>
    <inertial pos="0 0 0" mass="2" diaginertia=".25 .25 .25"/>
    <geom name="ball" type="sphere" size=".125" {collision}/></body></worldbody>
    <actuator><motor name="motor" joint="slide" gear="1"/></actuator></mujoco>'''


def dummy_compilation():
    source = MuJoCoSource("<xml>", b"xml", sha256(b"xml").hexdigest(), "xml",
                          b"archive", sha256(b"archive").hexdigest(),
                          b"model", sha256(b"model").hexdigest(), "protocol-only")
    return MuJoCoCompilation(None, None, None, None, source, None, None,
                             np.zeros(1), np.zeros(1), (), ())


class BoundaryRuntime:
    """Fault injection only; positive physical expectations use real marked tests."""

    def __init__(self, compilation, *, mode, world_keys, **kwargs):
        self.key, self.mode = world_keys[0], mode
        self.capabilities = dict(nq=1, nv=1, nu=1, nbody=2, backend=f"mujoco-tyx-{mode}")
        self.timestep = H
        self.actuator_names = ("motor",)
        self.tick, self.time = 0, 0.0
        self.q = np.zeros(1)
        self.control = MuJoCoControl([0.0])
        self.receipt = None
        self.closed = False
        self.calls = self.uploads = 0

    def integration_snapshot(self, keys):
        return {self.key: MuJoCoTyxIntegrationState(
            self.key, self.q.copy(), np.zeros(1), np.zeros(0), np.zeros(1),
            self.time, self.tick, np.zeros(1), np.zeros((2, 6)), self.control, self.receipt,
        )}

    def set_controls(self, mapping):
        self.uploads += 1
        self.control = mapping[self.key]

    def step(self, h):
        self.calls += 1
        start = self.time
        self.time += h
        self.tick += 1
        self.receipt = SimpleNamespace(world=self.key, tick=self.tick, input_time=start,
                                       output_time=self.time, h=h, backend=f"mujoco-tyx-{self.mode}",
                                       contact_phase="tyx-euler-input-constraint-evaluation")
        return {self.key: True}

    @property
    def counters(self):
        return {"completed_steps": self.calls}

    def close(self):
        self.closed = True


@pytest.fixture
def boundary(monkeypatch):
    monkeypatch.setattr(_device_mujoco, "MuJoCoRuntime", BoundaryRuntime)
    with DeviceMuJoCo(dummy_compilation(), mode="interpret", world_key=17) as device:
        yield device


@pytest.mark.parametrize("mode", ["cpu", "warp", "musa", "cpu_cpp"])
def test_unsupported_native_mode_fails_before_optional_compiler(monkeypatch, mode):
    def forbidden(*args, **kwargs):
        pytest.fail("unsupported mode reached optional compiler")

    monkeypatch.setattr(_device_mujoco, "compile_mujoco_xml", forbidden)
    with pytest.raises(ValueError):
        DeviceMuJoCo.from_xml(native_xml(), mode=mode)


def test_model_is_not_silently_reinterpreted_as_native():
    with pytest.raises(TypeError, match="not sim.Model"):
        DeviceMuJoCo(object(), mode="interpret")


def test_source_digest_mismatch_fails_before_runtime(monkeypatch):
    record = dummy_compilation()
    record = replace(record, source=replace(record.source, model_binary=b"changed"))

    def forbidden(*args, **kwargs):
        pytest.fail("changed compiled bytes reached runtime")

    monkeypatch.setattr(_device_mujoco, "MuJoCoRuntime", forbidden)
    with pytest.raises(ValueError, match="digest"):
        DeviceMuJoCo(record, mode="interpret")


def test_preflight_native_control_and_fixed_timestep(boundary):
    with pytest.raises(TypeError, match="MuJoCoControl"):
        boundary.advance(object())
    for packet, h in ((MuJoCoControl([0, 0]), H), (MuJoCoControl([0]), H / 2),
                      (MuJoCoControl([0]), True), (MuJoCoControl([0]), np.nan)):
        with pytest.raises(ValueError):
            boundary.advance(packet, h)
    assert boundary._runtime.calls == boundary._runtime.uploads == 0
    assert not boundary.needs_reset


def test_native_frame_headers_and_reset_are_owned(boundary):
    frame = boundary.advance(MuJoCoControl([1]))
    assert frame.tick == 1 and frame.qpos.dtype == np.float32
    view = frame.qpos
    with pytest.raises(ValueError):
        view.setflags(write=True)
    view.shape = (1, 1)
    assert frame.qpos.shape == (1,)
    native = frame.native
    native.q.shape = (1, 1)
    assert frame.native.q.shape == (1,)
    owner = boundary._runtime
    reset = boundary.reset()
    assert owner.closed and reset.generation == 1 and reset.tick == 0
    assert reset.runtime_id == frame.runtime_id


def test_native_known_rejection_proves_unchanged_frame(boundary, monkeypatch):
    error = PhysicsStepFailure("candidate refused", accepted_worlds={17: False})

    def rejected(h):
        raise error

    monkeypatch.setattr(boundary._runtime, "step", rejected)
    with pytest.raises(KnownRejection) as caught:
        boundary.advance(MuJoCoControl([0]))
    assert caught.value.__cause__ is error and not boundary.needs_reset


@pytest.mark.parametrize("fault", ["unknown", "receipt", "false_after_change"])
def test_native_ambiguous_or_committed_failure_is_not_rolled_back(boundary, monkeypatch, fault):
    before = boundary.read_frame()
    original = boundary._runtime.step

    def failing(h):
        if fault == "unknown":
            raise RuntimeError("unknown launch")
        accepted = original(h)
        if fault == "false_after_change":
            raise PhysicsStepFailure("false no-commit", accepted_worlds={17: False})
        boundary._runtime.receipt.tick += 1
        return accepted

    monkeypatch.setattr(boundary._runtime, "step", failing)
    with pytest.raises(PhysicsStepFailure) as caught:
        boundary.advance(MuJoCoControl([0]))
    assert boundary.needs_reset and boundary.read_frame() is before
    assert caught.value.acceptance_known == (fault == "receipt")
    if fault == "receipt":
        assert dict(caught.value.accepted_worlds) == {17: True}


@pytest.mark.tyx
def test_native_slider_real_tyx_once_without_cpu_step(tmp_path, tyx_mode, monkeypatch):
    import mujoco

    with DeviceMuJoCo.from_xml(native_xml(), mode=tyx_mode, world_key=17,
                               cache_root=tmp_path / "native") as device:
        original = device._runtime.step
        calls = []

        def counted(h):
            calls.append(h)
            return original(h)

        monkeypatch.setattr(device._runtime, "step", counted)

        def forbidden(*args, **kwargs):
            pytest.fail("native TYX advance attempted CPU physics or endpoint observation")

        with monkeypatch.context() as scope:
            scope.setattr(mujoco, "mj_step", forbidden)
            scope.setattr(mujoco, "mj_forward", forbidden)
            scope.setattr(device._runtime, "snapshot", forbidden)
            for k in range(1, 5):
                frame = device.advance(MuJoCoControl([1]))
                assert frame.tick == len(calls) == k and frame.time_s == k * H
                np.testing.assert_allclose(frame.qpos, [k*(k+1)*H*H/4], rtol=3e-5, atol=2e-7)
                np.testing.assert_allclose(frame.qvel, [k*H/2], rtol=3e-5, atol=2e-7)
                assert frame.receipt.backend == f"mujoco-tyx-{tyx_mode}"
                assert frame.receipt.contact_phase == "tyx-euler-input-constraint-evaluation"
        assert device.reset().tick == 0


@pytest.mark.tyx
def test_native_contact_uses_its_own_constraint_law(tmp_path, tyx_mode):
    import mujoco

    xml = native_xml(contact=True)
    cpu_model = mujoco.MjModel.from_xml_string(xml)
    cpu = mujoco.MjData(cpu_model)
    with DeviceMuJoCo.from_xml(xml, mode=tyx_mode, cache_root=tmp_path / "contact") as device:
        for _ in range(3):
            frame = device.advance(MuJoCoControl([1]))
            cpu.ctrl[:] = 1
            mujoco.mj_step(cpu_model, cpu)
            np.testing.assert_allclose(frame.qpos, cpu.qpos, rtol=3e-4, atol=8e-5)
            np.testing.assert_allclose(frame.qvel, cpu.qvel, rtol=3e-4, atol=8e-5)
        assert frame.receipt.contacts
        assert frame.receipt.contact_time == frame.receipt.input_time
        assert frame.receipt.contact_law != "phymeo-compliant-velocity-friction"


@pytest.mark.tyx
def test_same_self_contained_mjcf_undriven_slide_cross_entry(tmp_path, tyx_mode):
    """Same exact source bytes, explicit scalar mapping and zero drive in both APIs.

    The legacy importer does not accept native timestep/actuator elements. This
    source therefore uses MuJoCo's declared default timestep, read from the
    compiled runtime, and no actuator. It does not enable a generic conversion.
    """
    xml = '''<mujoco model="shared-undriven-slide"><compiler angle="radian"/>
    <option gravity="0 0 0"/><worldbody><body name="base" pos=".25 -.5 .125">
    <body name="mass" pos=".5 0 0"><joint name="slide" type="slide" axis="0 0 1"
    limited="true" range="-2 2"/>
    <inertial pos="0 0 0" mass="2" diaginertia=".25 .25 .25"/>
    <geom name="display" type="sphere" size=".125" contype="0" conaffinity="0"/>
    </body></body></worldbody></mujoco>'''
    path = tmp_path / "same-source.xml"
    path.write_bytes(xml.encode("utf-8"))
    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, 0))
    arm = builder.add_mjcf(path)
    builder.set_initial_state(arm, q=[.25], qd=[.125])
    builder.set_drive(arm, kp=[0], kd=[0], effort_limit=[0])
    model = builder.finalize()
    host = HostBatch(model)
    try:
        with DeviceMuJoCo.from_xml(
            xml, mode=tyx_mode, world_key=17,
            initial_state=MuJoCoInitialState([.25], [.125]), cache_root=tmp_path / "cross",
        ) as native:
            source = native._compilation
            record = model.instances[0].record
            assert record.source_sha256 == source.source.primary_sha256 == sha256(xml.encode()).hexdigest()
            assert record.dependencies == () and record.drive_q_indices == record.drive_v_indices == (0,)
            assert source.mapping is not None and source.asset is not None
            assert record.asset.joint_names == source.asset.joint_names == ("slide",)
            address = source.mapping.joints[0]
            assert (address.qpos_address, address.dof_address, address.reference) == (0, 0, 0)
            for field in ("parents", "joint_position", "joint_orientation", "joint_axis",
                          "mass", "com", "inertia_diagonal", "gravity"):
                np.testing.assert_allclose(getattr(record.asset.model, field),
                                           getattr(source.asset.model, field), rtol=0, atol=1e-13)
            np.testing.assert_array_equal(record.asset.model.mass, [2])
            assert native.actuator_names == () and native.capabilities["nu"] == 0
            kernel_h = float(np.float32(native.timestep))
            for k in range(1, 5):
                # Two explicit control contracts: zero-cap Phymeo PD vs empty
                # native actuator vector. No packet is translated implicitly.
                actual = native.advance(MuJoCoControl(np.empty(0)))
                baseline = host.advance(model.control().freeze(), kernel_h)
                expected = [.25 + k * kernel_h / 8]
                np.testing.assert_allclose(actual.qpos, expected, rtol=3e-5, atol=2e-7)
                np.testing.assert_allclose(actual.qvel, [.125], rtol=3e-5, atol=2e-7)
                np.testing.assert_allclose(actual.qpos, baseline.q, rtol=3e-5, atol=2e-7)
                np.testing.assert_allclose(actual.qvel, baseline.qd, rtol=3e-5, atol=2e-7)
                np.testing.assert_array_equal(actual.receipt.qfrc_actuator, [0])
                np.testing.assert_array_equal(baseline.drive_effort, [0])
    finally:
        host.close()
