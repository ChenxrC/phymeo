"""Same authored robot and bounded PD; native TYX physics, never CPU fallback."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from phymeo import sim
from phymeo.sim import _mujoco_model as lowering
from phymeo.sim import _mujoco_model_runtime as runtime

ARM = Path(sim.__file__).with_name("arm.urdf")


def arm_model(
    *,
    drives=None,
    q=(0, 0),
    qd=(0, 0),
    kp=10,
    kd=1,
    gravity=(0, 0, -9.81),
    placement=False,
    path=ARM,
):
    builder = sim.ModelBuilder(world_key=17, gravity=gravity)
    placement_args = (
        {"base_position": (0.25, -0.125, 0.5), "base_orientation": (0, 0, 1, 0)}
        if placement
        else {}
    )
    arm = builder.add_urdf(path, actuated_joints=drives, **placement_args)
    builder.set_initial_state(arm, q=q, qd=qd)
    names = ("yaw", "slide") if drives is None else drives
    builder.set_drive(
        arm, kp=kp, kd=kd, effort_limit=[{"yaw": 12, "slide": 8}[name] for name in names]
    )
    return builder.finalize(), arm


def forbidden(*args, **kwargs):
    pytest.fail("unexpected optional compiler or CPU physics execution")


@pytest.mark.parametrize("mode", ["cpu", "musa", "warp", "auto"])
def test_device_selection_is_explicit_before_compilation(monkeypatch, mode):
    monkeypatch.setattr(runtime, "bind_model", forbidden)
    with pytest.raises(ValueError, match="E_DEVICE"):
        sim.solvers.SolverMuJoCo(object(), mode=mode)


@pytest.mark.parametrize(
    "options",
    [
        sim.SolverOptions(),
        sim.SolverOptions(precision="float32", contact_mode="internal"),
        sim.SolverOptions(precision="float32", contact_mode="external"),
        sim.SolverOptions(precision="float32", require_all=True),
    ],
)
def test_unsupported_capabilities_do_not_allocate(monkeypatch, options):
    monkeypatch.setattr(runtime, "bind_model", forbidden)
    with pytest.raises(ValueError, match="E_CAPABILITY"):
        sim.solvers.SolverMuJoCo(object(), mode="interpret", options=options)


@pytest.mark.parametrize("step", [0, -1, 1e-50, 1e-40, 1e40, np.inf, np.nan])
def test_unrepresentable_time_is_rejected_before_compilation(monkeypatch, step):
    model, _ = arm_model()
    monkeypatch.setattr(lowering, "compile_mujoco_xml", forbidden)
    with pytest.raises(ValueError):
        lowering.bind_model(model, timestep=step)


@pytest.mark.parametrize("q,qd", [((0.1, 0), (0, 0)), ((0, 0), (0.1, 0))])
def test_nonexact_initial_coordinates_fail_closed(monkeypatch, q, qd):
    model, _ = arm_model(q=q, qd=qd)
    monkeypatch.setattr(lowering, "compile_mujoco_xml", forbidden)
    with pytest.raises(ValueError, match="E_INITIAL_PRECISION"):
        lowering.bind_model(model, timestep=0.001)


def test_millisecond_source_and_effective_steps_are_distinct():
    requested, effective = lowering.source_timestep(0.001)
    assert requested == 0.001 and effective == float(np.float32(0.001))
    assert requested != effective


def test_fp32_held_effort_cannot_round_outside_dynamic_cap():
    caps = np.array([0.1, 0.3, 1e-46, 0])
    result = runtime._native_effort(np.array([0.1, -0.3, 1e-46, 0]), caps)
    assert np.all(np.abs(result) <= caps)
    np.testing.assert_array_equal(result, result.astype(np.float32))
    assert result[0] > 0 and result[1] < 0


def test_lowering_uses_frozen_physics_after_source_disappears(tmp_path):
    pytest.importorskip("mujoco")
    source = tmp_path / "arm.urdf"
    source.write_bytes(ARM.read_bytes())
    model, _ = arm_model(path=source, placement=True)
    identity = model.physical_fingerprint
    source.unlink()
    bound = lowering.bind_model(model, timestep=0.001)
    assert model.physical_fingerprint == identity
    assert bound.spec.asset.joint_names == ("yaw", "slide")
    assert bound.qpos_indices == bound.dof_indices == (0, 1)
    # Native motors are sorted by name: slide, yaw. Public D remains yaw, slide.
    assert bound.drive_actuator_indices == (1, 0)
    assert bound.compilation.source.primary_xml.startswith(b"<mujoco")


def test_compiled_mass_mismatch_is_rejected_before_runtime(monkeypatch):
    pytest.importorskip("mujoco")
    model, _ = arm_model()
    compile_xml = lowering.compile_mujoco_xml

    def altered(xml, **kwargs):
        root = ET.fromstring(xml)
        inertia = root.find(".//inertial")
        inertia.set("mass", str(float(inertia.get("mass")) * 2))
        return compile_xml(ET.tostring(root, encoding="unicode"), **kwargs)

    monkeypatch.setattr(lowering, "compile_mujoco_xml", altered)
    with pytest.raises(ValueError, match="E_MUJOCO_MAPPING.*mass"):
        lowering.bind_model(model, timestep=0.001)


@pytest.mark.tyx
@pytest.mark.parametrize("drives", [None, ("slide", "yaw"), ("slide",)])
def test_same_driven_model_host_and_native_physical_steps(tmp_path, tyx_mode, monkeypatch, drives):
    import mujoco

    model, arm = arm_model(drives=drives, q=(0.125, -0.03125), qd=(0.0625, 0.125), placement=True)
    names = ("yaw", "slide") if drives is None else drives
    control = model.control()
    control.set_joint_targets(
        arm,
        q=[{"yaw": 0.25, "slide": 0.0625}[n] for n in names],
        qd=[{"yaw": -0.125, "slide": 0.25}[n] for n in names],
        feedforward=[{"yaw": 0.125, "slide": -0.0625}[n] for n in names],
        effort_limit=[{"yaw": 0.3, "slide": 0.1}[n] for n in names],
    )
    a, out, ha, hout = (model.state() for _ in range(4))
    with (
        sim.solvers.SolverArticulation(model, adapter="host_robot") as host,
        sim.solvers.SolverMuJoCo(
            model, mode=tyx_mode, timestep=0.001, cache_root=tmp_path / "native"
        ) as device,
    ):
        native = device._backend._runtime
        counts = {"advance": 0, "commit": 0}
        advance, commit = native._device.advance, native._commit_step_draft_locked

        def counted_advance(*args, **kwargs):
            counts["advance"] += 1
            return advance(*args, **kwargs)

        def counted_commit(draft):
            counts["commit"] += 1
            return commit(draft)

        monkeypatch.setattr(native._device, "advance", counted_advance)
        monkeypatch.setattr(native, "_commit_step_draft_locked", counted_commit)
        monkeypatch.setattr(native, "snapshot", forbidden)
        monkeypatch.setattr(mujoco, "mj_step", forbidden)
        monkeypatch.setattr(mujoco, "mj_forward", forbidden)
        effective = device.diagnostics["effective_dt_s"]
        for k in range(1, 9):
            actual = device.step(a, out, control, dt=0.001)
            baseline = host.step(ha, hout, control, dt=effective)
            assert actual.accepted == baseline.accepted == (True,)
            assert actual.worlds == (17,) and actual.epoch == (k,)
            assert counts == {"advance": k, "commit": k}
            a, out, ha, hout = out, a, hout, ha
            np.testing.assert_allclose(a.joint_q, ha.joint_q, rtol=5e-4, atol=3e-6)
            np.testing.assert_allclose(a.joint_qd, ha.joint_qd, rtol=5e-4, atol=3e-6)
            np.testing.assert_allclose(a.drive_effort, ha.drive_effort, rtol=5e-4, atol=3e-6)
            np.testing.assert_array_equal(a.contact_effort, [0, 0])
            if drives == ("slide",):
                assert a.drive_effort[0] == 0
        info = device.diagnostics
        assert (
            info["physics_precision"] == "float32" and info["state_storage_precision"] == "float64"
        )
        assert info["last_step"]["public_time_s"] == a.time[0]
        assert info["last_step"]["native_time_s"] == native.integration_snapshot((17,))[17].time
        assert info["last_step"]["native_time_s"] != a.time[0]
        assert np.any(a.joint_q != model.initial_q)


@pytest.mark.tyx
def test_interval_publishes_once_then_resumes_native_step(tmp_path, tyx_mode):
    model, arm = arm_model(gravity=(0, 0, 0))
    a, out, control = model.state(), model.state(), model.control()
    control.set_joint_targets(arm, feedforward=[0.125, 0.25])
    with sim.solvers.SolverMuJoCo(model, mode=tyx_mode, cache_root=tmp_path) as solver:
        h = solver.timestep
        with pytest.raises(ValueError, match="multiple"):
            solver.step_interval(a, out, control, dt=1.5 * h)
        result = solver.step_interval(a, out, control, dt=2 * h)
        assert result.status is sim.StepStatus.ACCEPTED
        assert result.progress[0].completed_substeps == 2
        assert out.time == (2 * h,) and out.stamps[0].tick == 1
        assert solver.step(out, a, control).status is sim.StepStatus.ACCEPTED
        assert a.time == (3 * h,) and a.stamps[0].tick == 2
        assert solver._backend._runtime.integration_snapshot((17,))[17].tick == 3


@pytest.mark.tyx
@pytest.mark.parametrize("domain", ["position", "velocity"])
def test_limit_rejection_discards_candidate_and_can_retry(tmp_path, tyx_mode, domain):
    q, qd, h = ((0, 0.25), (0, 0.125), 1 / 32) if domain == "position" else ((0, 0), (0, 1), 0.001)
    model, arm = arm_model(q=q, qd=qd, gravity=(0, 0, 0), kp=0, kd=0)
    control, a, out = model.control(), model.state(), model.state()
    control.set_joint_targets(arm, feedforward=[0, 0 if domain == "position" else 8])
    with sim.solvers.SolverMuJoCo(model, mode=tyx_mode, timestep=h, cache_root=tmp_path) as solver:
        native = solver._backend._runtime
        bank, old_controls = native._device.active, native._controls
        before = solver.observe()
        receipt = solver.step(a, out, control, dt=h)
        assert receipt.status is sim.StepStatus.REJECTED and receipt.acceptance_known
        assert domain in receipt.reason and receipt.reset_required == (False,)
        assert native._device.active == bank and native.integration_snapshot((17,))[17].tick == 0
        np.testing.assert_array_equal(native._controls[17].ctrl, old_controls[17].ctrl)
        np.testing.assert_array_equal(solver.observe().joint_q, before.joint_q)
        assert out.stamps == ()
        control.set_joint_targets(arm, feedforward=[0, -8])
        accepted = solver.step(a, out, control, dt=h)
        assert accepted.accepted == (True,) and out.stamps[0].tick == 1
        assert native.integration_snapshot((17,))[17].tick == 1


@pytest.mark.tyx
def test_postcommit_fault_is_unknown_and_reset_recovers(tmp_path, tyx_mode, monkeypatch):
    model, arm = arm_model(gravity=(0, 0, 0))
    a, out, control = model.state(), model.state(), model.control()
    control.set_joint_targets(arm, feedforward=[0.125, 0.25])
    with sim.solvers.SolverMuJoCo(model, mode=tyx_mode, cache_root=tmp_path) as solver:
        native = solver._backend._runtime
        original = native._commit_step_draft_locked

        def committed_then_failed(draft):
            original(draft)
            raise RuntimeError("injected postcommit failure")

        monkeypatch.setattr(native, "_commit_step_draft_locked", committed_then_failed)
        receipt = solver.step(a, out, control, dt=0.001)
        assert receipt.status is sim.StepStatus.UNKNOWN and receipt.reset_required == (True,)
        assert native.integration_snapshot((17,))[17].tick == 1
        assert solver.observe().stamps[0].tick == 0 and out.stamps == ()
        with pytest.raises(RuntimeError, match="recovery"):
            solver.step(a, out, control, dt=0.001)
        a = solver.reset()
        out = model.state()
        assert a.stamps[0].generation == 1 and a.stamps[0].tick == 0
        assert solver.step(a, out, control, dt=0.001).accepted == (True,)


@pytest.mark.tyx
def test_wrong_dt_rejects_without_poisoning_or_native_work(tmp_path, tyx_mode):
    model, _ = arm_model()
    a, out, control = model.state(), model.state(), model.control()
    with sim.solvers.SolverMuJoCo(model, mode=tyx_mode, cache_root=tmp_path) as solver:
        with pytest.raises(ValueError, match="E_TIMESTEP"):
            solver.step(a, out, control, dt=0.002)
        with pytest.raises(ValueError, match="E_CONTACT_MODE"):
            solver.step(a, out, control, dt=0.001, contacts=object())
        assert solver.diagnostics["attempted_steps"] == 0 and a.stamps == ()
        assert solver.step(a, out, control, dt=0.001).accepted == (True,)


@pytest.mark.tyx
def test_branched_tree_maps_nonidentity_qv_and_subset_drives_by_name(tmp_path, tyx_mode):
    # URDF's breadth-first order is A,B,C; native MJCF traversal is A,C,B.
    root = ET.Element("robot", name="branch")
    for name, mass in (("base", 1), ("A", 1), ("B", 2), ("C", 3)):
        link = ET.SubElement(root, "link", name=name)
        inertia = ET.SubElement(link, "inertial")
        ET.SubElement(inertia, "mass", value=str(mass))
        ET.SubElement(
            inertia, "inertia", ixx=".25", ixy="0", ixz="0", iyy=".25", iyz="0", izz=".25"
        )
    for parent, child, axis in (
        ("base", "A", "1 0 0"),
        ("base", "B", "0 1 0"),
        ("A", "C", "1 0 0"),
    ):
        joint = ET.SubElement(root, "joint", name=child, type="prismatic")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=child)
        ET.SubElement(joint, "axis", xyz=axis)
        ET.SubElement(joint, "limit", lower="-2", upper="2", effort="4", velocity="2")
    path = tmp_path / "branch.urdf"
    path.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, 0))
    arm = builder.add_urdf(path, actuated_joints=("C", "A"))
    builder.set_initial_state(arm, q=[0.125, -0.25, 0.375], qd=[0.0625, -0.125, 0.25])
    builder.set_drive(arm, kp=[2, 3], kd=[1, 2], effort_limit=[2, 3])
    model = builder.finalize()
    control = model.control()
    control.set_joint_targets(arm, q=[0.25, 0], qd=[-0.125, 0.25], feedforward=[0.25, -0.125])
    a, out, ha, hout = (model.state() for _ in range(4))
    h = 1 / 512
    with (
        sim.solvers.SolverArticulation(model, adapter="host_batch") as host,
        sim.solvers.SolverMuJoCo(
            model, mode=tyx_mode, timestep=h, cache_root=tmp_path / "cache"
        ) as device,
    ):
        assert device.diagnostics["joint_names"] == ("A", "B", "C")
        assert device.diagnostics["qpos_indices"] == device.diagnostics["dof_indices"] == (0, 2, 1)
        assert device.diagnostics["drive_actuator_indices"] == (1, 0)
        for _ in range(4):
            assert host.step(ha, hout, control, dt=h).accepted == (True,)
            assert device.step(a, out, control, dt=h).accepted == (True,)
            a, out, ha, hout = out, a, hout, ha
            np.testing.assert_allclose(a.joint_q, ha.joint_q, rtol=5e-4, atol=3e-6)
            np.testing.assert_allclose(a.joint_qd, ha.joint_qd, rtol=5e-4, atol=3e-6)
            np.testing.assert_allclose(a.drive_effort, ha.drive_effort, rtol=5e-4, atol=3e-6)
            assert a.drive_effort[1] == 0
