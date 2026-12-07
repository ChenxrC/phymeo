"""CUDA is a frozen target, with retained geometry and no silent fallback."""

from dataclasses import replace
import importlib.util
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from phymeo import sim
from phymeo.sim import _mujoco_model as lowering
from phymeo.sim import _mujoco_model_runtime as runtime


ARM = Path(sim.__file__).with_name("arm.urdf")


def builder_for(path=ARM, *, placement=False, drives=None):
    builder = sim.ModelBuilder(world_key=17)
    pose = {"base_position": (.25, -.125, .5), "base_orientation": (0, 0, 1, 0)} if placement else {}
    arm = builder.add_urdf(path, actuated_joints=drives, **pose)
    builder.set_initial_state(arm, q=[0, 0], qd=[0, 0])
    names = ("yaw", "slide") if drives is None else drives
    builder.set_drive(arm, kp=10, kd=1, effort_limit=[{"yaw": 12, "slide": 8}[n] for n in names])
    return builder, arm


def forbidden(*args, **kwargs):
    pytest.fail("unexpected compiler, runtime allocation, or HOST physics")


def test_target_freeze_is_pure_and_separates_physics_from_build(monkeypatch):
    builder, arm = builder_for()
    cpu = builder.finalize()
    monkeypatch.setattr(lowering, "compile_mujoco_xml", forbidden)
    monkeypatch.setattr(runtime, "MuJoCoRuntime", forbidden)
    cuda = builder.finalize(device="cuda")
    assert cuda.device == "cuda" and cuda.precision == "float64"
    assert cpu.physical_fingerprint == cuda.physical_fingerprint
    assert cpu.build_key != cuda.build_key and cpu.model_id != cuda.model_id
    assert cuda.lookup(arm, "collider", "tool/marker").local_index == 0
    assert len(cuda.instance(arm).record.asset.collisions) == 1
    np.testing.assert_array_equal(cpu.initial_q, cuda.initial_q)
    assert replace(cpu, device="cuda").build_key == cuda.build_key


@pytest.mark.parametrize("options,message", [
    ({"device": "cuda"}, "E_DEVICE"),
    ({"device": "musa"}, "E_DEVICE"),
    ({"device": "auto"}, "E_DEVICE"),
    ({"device": "cuda", "precision": "float32"}, "E_PRECISION"),
    ({"device": "cuda", "precompile": True}, "E_PRECOMPILE"),
])
def test_empty_or_invalid_target_keeps_early_errors(options, message):
    with pytest.raises(ValueError, match=message):
        sim.ModelBuilder().finalize(**options)


def test_nonexact_initial_state_rejected_without_freezing_builder():
    builder, arm = builder_for()
    builder.set_initial_state(arm, q=[.1, 0], qd=[0, 0])
    cpu = builder.finalize()
    with pytest.raises(ValueError, match="E_INITIAL_PRECISION"):
        builder.finalize(device="cuda")
    builder.set_initial_state(arm, q=[.125, 0], qd=[0, 0])
    assert builder.finalize(device="cuda").initial_q[0] == .125
    assert cpu.initial_q[0] == .1


def test_direct_model_cannot_bypass_single_world_cuda_scope():
    builder, _ = builder_for()
    with pytest.raises(ValueError, match="E_DEVICE"):
        replace(builder.finalize(), world_keys=(17, 99), device="cuda")


def test_second_physical_collider_is_rejected_even_if_currently_distant(tmp_path, monkeypatch):
    root = ET.parse(ARM).getroot()
    link = root.find("./link[@name='base']")
    collider = ET.SubElement(link, "collision", name="other")
    ET.SubElement(collider, "origin", xyz="100 0 0")
    ET.SubElement(ET.SubElement(collider, "geometry"), "sphere", radius=".03125")
    path = tmp_path / "two.urdf"
    path.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    builder, _ = builder_for(path)
    monkeypatch.setattr(lowering, "compile_mujoco_xml", forbidden)
    with pytest.raises(ValueError, match="E_CONTACT_CAPABILITY"):
        builder.finalize(device="cuda")
    assert len(builder.finalize().instances[0].record.asset.collisions) == 2


def test_unsupported_physical_geometry_is_not_dropped(tmp_path, monkeypatch):
    path = tmp_path / "box.urdf"
    path.write_text(ARM.read_text().replace('<sphere radius="0.03125"/>', '<box size=".1 .1 .1"/>'), encoding="utf-8")
    builder, _ = builder_for(path)
    monkeypatch.setattr(lowering, "compile_mujoco_xml", forbidden)
    with pytest.raises(ValueError, match="E_GEOMETRY"):
        builder.finalize(device="cuda")


@pytest.mark.parametrize("mode", ["interpret", "cpu", "musa", "auto"])
def test_cuda_target_cannot_select_other_execution_modes(monkeypatch, mode):
    builder, _ = builder_for()
    model = builder.finalize(device="cuda")
    monkeypatch.setattr(runtime, "bind_model", forbidden)
    with pytest.raises(ValueError, match="E_DEVICE"):
        sim.solvers.SolverMuJoCo(model, mode=mode)


def test_cpu_source_still_requires_explicit_mode(monkeypatch):
    builder, _ = builder_for()
    monkeypatch.setattr(runtime, "bind_model", forbidden)
    with pytest.raises(ValueError, match="E_DEVICE"):
        sim.solvers.SolverMuJoCo(builder.finalize())


@pytest.mark.parametrize("options", [
    sim.SolverOptions(), sim.SolverOptions(precision="float32"),
    sim.SolverOptions(precision="float32", contact_mode="external"),
    sim.SolverOptions(precision="float32", contact_mode="internal", require_all=True),
])
def test_cuda_target_cannot_drop_geometry_or_change_precision(monkeypatch, options):
    builder, _ = builder_for()
    model = builder.finalize(device="cuda")
    monkeypatch.setattr(runtime, "bind_model", forbidden)
    with pytest.raises(ValueError, match="E_CAPABILITY"):
        sim.solvers.SolverMuJoCo(model, options=options)


def test_other_adapters_reject_cuda_target_before_allocation():
    from phymeo.sim._device_graph import DeviceGraphBatch
    from phymeo.sim._host_batch import HostBatch
    from phymeo.sim._host_robot import HostRobot

    builder, _ = builder_for()
    model = builder.finalize(device="cuda")
    for factory in (HostRobot, HostBatch):
        with pytest.raises(ValueError, match="E_DEVICE"):
            factory(model)
    with pytest.raises(ValueError, match="CPU"):
        sim.solvers.SolverArticulation(model)
    with pytest.raises(ValueError, match="E_DEVICE"):
        sim.DeviceTyx(model, mode="cuda", joint_limits="metadata_only")
    with pytest.raises(ValueError, match="E_DEVICE"):
        DeviceGraphBatch((model,), timestep=.001, joint_limits="metadata_only")


def test_visual_only_source_has_no_invented_physical_geometry(tmp_path):
    pytest.importorskip("mujoco")
    root = ET.parse(ARM).getroot()
    tool = root.find("./link[@name='tool']")
    tool.remove(tool.find("collision"))
    path = tmp_path / "visual_only.urdf"
    path.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    builder, _ = builder_for(path)
    model = builder.finalize(device="cuda")
    assert "tool/display" in model.instances[0].record.names["visual"]
    bound = lowering.bind_model(model, timestep=.001, contact_mode="internal")
    assert bound.geometry_evidence == () and bound.compilation.fresh_native_model().ngeom == 0


@pytest.mark.parametrize("placement,root_sphere", [(False, False), (True, False), (True, True)])
def test_native_geometry_retains_source_pose_radius_owner_and_mass(tmp_path, placement, root_sphere):
    mj = pytest.importorskip("mujoco")
    root = ET.parse(ARM).getroot()
    if root_sphere:
        tool = root.find("./link[@name='tool']")
        collider = tool.find("collision")
        tool.remove(collider)
        root.find("./link[@name='base']").append(collider)
    path = tmp_path / "arm.urdf"
    path.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    builder, _ = builder_for(path, placement=placement)
    model = builder.finalize(device="cuda")
    path.unlink()  # Binding must use the frozen bytes/physical declaration.
    bound = lowering.bind_model(model, timestep=.001, contact_mode="internal")
    native = bound.compilation.fresh_native_model()
    assert native.ngeom == 1 and native.npair == 0
    geometry = bound.geometry_evidence[0]
    name = "base/marker" if root_sphere else "tool/marker"
    assert geometry["source_name"] == name and geometry["radius_m"] == .03125
    gid = mj.mj_name2id(native, mj.mjtObj.mjOBJ_GEOM, name)
    assert native.geom_type[gid] == mj.mjtGeom.mjGEOM_SPHERE
    assert native.geom_contype[gid] == 1 and native.geom_conaffinity[gid] == 2**31 - 1
    expected = (.125, -.0625, .53125) if root_sphere else (.125, -.0625, .03125)
    np.testing.assert_array_equal(native.geom_pos[gid], expected)
    assert geometry["moving_body_mass_kg"] == (None if root_sphere else .5)
    for name, mass in (("boom", 1), ("tool", .5)):
        body = mj.mj_name2id(native, mj.mjtObj.mjOBJ_BODY, name)
        assert native.body_mass[body] == mass


@pytest.mark.parametrize("field,value", [("size", ".0625"), ("pos", "0 0 0"), ("contype", "0")])
def test_compiled_geometry_mismatch_is_rejected(monkeypatch, field, value):
    pytest.importorskip("mujoco")
    builder, _ = builder_for()
    model = builder.finalize(device="cuda")
    compiler = lowering.compile_mujoco_xml

    def altered(xml, **kwargs):
        root = ET.fromstring(xml)
        root.find(".//geom").set(field, value)
        return compiler(ET.tostring(root, encoding="unicode"), **kwargs)

    monkeypatch.setattr(lowering, "compile_mujoco_xml", altered)
    with pytest.raises(ValueError, match="E_MUJOCO_MAPPING"):
        lowering.bind_model(model, timestep=.001, contact_mode="internal")


@pytest.mark.tyx
@pytest.mark.parametrize("drives", [None, ("slide", "yaw"), ("slide",)])
def test_default_target_executes_cuda_once_with_internal_geometry(tmp_path, tyx_mode, monkeypatch, drives):
    if tyx_mode != "cuda":
        pytest.skip("CUDA target evidence requires actual CUDA; interpret is not a substitute")
    import mujoco

    builder, arm = builder_for(drives=drives)
    cpu, cuda = builder.finalize(), builder.finalize(device="cuda")
    control, baseline_control = cuda.control(), cpu.control()
    names = ("yaw", "slide") if drives is None else drives
    for packet in (control, baseline_control):
        packet.set_joint_targets(arm, feedforward=[{"yaw": .1, "slide": .2}[n] for n in names])
    a, out, ha, hout = cuda.state(), cuda.state(), cpu.state(), cpu.state()
    with (sim.solvers.SolverMuJoCo(cuda, cache_root=tmp_path) as device,
          sim.solvers.SolverArticulation(cpu) as host):
        native = device._backend._runtime
        assert native.capabilities["backend"] == "mujoco-tyx-cuda"
        assert native.capabilities["possible_contact_pairs"] == 0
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
        monkeypatch.setattr(mujoco, "mj_step", forbidden)
        monkeypatch.setattr(mujoco, "mj_forward", forbidden)
        monkeypatch.setattr(native, "snapshot", forbidden)
        h = device.diagnostics["effective_dt_s"]
        for k in range(1, 9):
            assert device.step(a, out, control, dt=.001).accepted == (True,)
            assert host.step(ha, hout, baseline_control, dt=h).accepted == (True,)
            assert counts == {"advance": k, "commit": k}
            a, out, ha, hout = out, a, hout, ha
            np.testing.assert_allclose(a.joint_q, ha.joint_q, rtol=5e-4, atol=3e-6)
            np.testing.assert_allclose(a.joint_qd, ha.joint_qd, rtol=5e-4, atol=3e-6)
            np.testing.assert_allclose(a.drive_effort, ha.drive_effort, rtol=5e-4, atol=3e-6)
            np.testing.assert_array_equal(a.contact_effort, [0, 0])
        evidence = device.diagnostics
        assert evidence["contact_mode"] == "internal" and evidence["native_geometry_count"] == 1
        assert evidence["geometry"][0]["source_name"] == "tool/marker"
        assert evidence["last_step"]["backend"] == "mujoco-tyx-cuda"
        assert evidence["physics_precision"] == "float32" and evidence["state_storage_precision"] == "float64"
        assert evidence["last_step"]["native_time_s"] != a.time[0]
    assert device.diagnostics == evidence
    detached = device.diagnostics
    detached["geometry"][0]["radius_m"] = 99
    assert device.diagnostics["geometry"][0]["radius_m"] == .03125


@pytest.mark.tyx
def test_verbatim_original_device_fragment_1000_steps(tyx_mode):
    if tyx_mode != "cuda":
        pytest.skip("original device example requires actual CUDA")
    path = Path(__file__).with_name("h01") / "run_original.py"
    spec = importlib.util.spec_from_file_location("h01_original_device", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run_original_device()
    assert result["tick"] == 1000 and result["accepted"] == [True]
    assert result["world_keys"] == [17]
    assert result["evidence"]["backend"] == "mujoco-tyx-cuda"
    assert np.isfinite(result["joint_q"]).all() and np.isfinite(result["joint_qd"]).all()
