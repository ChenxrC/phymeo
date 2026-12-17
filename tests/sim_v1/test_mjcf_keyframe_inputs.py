"""Verify physical integration inputs and restored clocks on the actual backend banks."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from phymeo import sim


@pytest.mark.parametrize("key", ["default", "running", "prefix"])
@pytest.mark.parametrize("device,use_tyx", [("cpu", True), ("cuda:0", True), ("cuda:0", False)])
def test_mjcf_integration_keyframe(key, device, use_tyx, record_property):
    tyx = pytest.importorskip("tyx")
    from tyx.compat import warp as wp
    if device != "cpu" and not tyx.cuda.is_available():
        pytest.skip("requires CUDA")
    if not use_tyx and not os.environ.get("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("requires native PhyCore payload")
    path = Path(__file__).resolve().parents[1] / "reference_newton/robot/keyframe_inputs.xml"
    oracle = json.loads(path.with_suffix(".json").read_text())
    assert oracle["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    builder = sim.ModelBuilder()
    builder.add_mjcf(path, name="robot", keyframe=None if key == "default" else key)
    model = builder.finalize(device=device)
    fk = model.kinematics("robot")
    with wp.use_cpu_mode("cpu_llvm"), sim.solvers.SolverPhyCore(model, use_mujoco_tyx=use_tyx) as solver:
        assert solver.backend == ("mujoco_tyx" if use_tyx else "phycore_cuda")
        state = model.state()
        for i, ref in enumerate(oracle[key]):
            if i == 2:
                state = solver.reset()
            elif i % 2:
                out = model.state()
                receipt = solver.step(state, out, model.control(), dt=.001)
                assert receipt.status is sim.StepStatus.ACCEPTED, receipt.reason
                state = out
            assert state.time == (ref["time"],)
            for field in ("time", "qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat"):
                value = solver._owner.read(field)[0]
                np.testing.assert_allclose(value, ref[field], atol=3e-7, rtol=1e-6, err_msg=field)
            np.testing.assert_allclose(state.joint_q, ref["qpos"], atol=1e-7)
            np.testing.assert_allclose(state.joint_qd, ref["qvel"], atol=2e-7)
            pose = fk.published_transforms(state, 0)["target"]
            np.testing.assert_allclose(pose[:3, 3], ref["target_xyz"], atol=2e-7)
            np.testing.assert_allclose(solver._owner.read("qfrc_actuator")[0], ref["solve_torque"], atol=3e-7)
            target_id = dict(model.multibody_template.body_bindings)["robot::target"]
            for field, expected in (("xpos", "target_xyz"), ("xquat", "target_quat")):
                np.testing.assert_allclose(solver._owner.read(field)[0, target_id], ref[expected], atol=2e-7)
            record_property(f"{key}-{i}", json.dumps(dict(time=state.time[0], act=solver._owner.read("act")[0].tolist(),
                            q=state.joint_q.tolist(), v=state.joint_qd.tolist())))


@pytest.mark.parametrize("device,use_tyx", [("cpu", True), ("cuda:0", True), ("cuda:0", False)])
def test_selected_keyframe_resets_only_one_world(device, use_tyx):
    tyx = pytest.importorskip("tyx")
    from tyx.compat import warp as wp
    if device != "cpu" and not tyx.cuda.is_available():
        pytest.skip("requires CUDA")
    if not use_tyx and not os.environ.get("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("requires native PhyCore payload")
    path = Path(__file__).resolve().parents[1] / "reference_newton/robot/keyframe_inputs.xml"
    frames = json.loads(path.with_suffix(".json").read_text())["running"]
    unit = sim.ModelBuilder()
    unit.add_mjcf(path, name="robot", keyframe="running")
    builder = sim.ModelBuilder()
    builder.replicate(unit, copy_count=2)
    model = builder.finalize(device=device)
    ctrl = model.control()
    ctrl.set_joint_targets(model.find_instance("robot", world=1), feedforward=[-2.])
    with wp.use_cpu_mode("cpu_llvm"), sim.solvers.SolverPhyCore(model, use_mujoco_tyx=use_tyx) as solver:
        out = model.state()
        assert solver.step(model.state(), out, ctrl, dt=.001).status is sim.StepStatus.ACCEPTED
        keep = {k: solver._owner.read(k)[1].copy() for k in ("time", "ctrl", "act", "qpos", "qvel",
                                                              "mocap_pos", "mocap_quat")}
        assert keep["ctrl"][0] == -1.0
        state = solver.reset(worlds=[0])
        assert state.time == (1.25, 1.251)
        for field, expected in keep.items():
            current = solver._owner.read(field)
            np.testing.assert_array_equal(current[1], expected)
            np.testing.assert_allclose(current[0], frames[0][field], atol=3e-7)
        out = model.state()
        assert solver.step(state, out, ctrl, dt=.001).status is sim.StepStatus.ACCEPTED
        for field in keep:
            np.testing.assert_allclose(solver._owner.read(field)[0], frames[1][field], atol=3e-7)


def test_keyframe_mocap_placement_and_independent_actuator_slots():
    path = Path(__file__).resolve().parents[1] / "reference_newton/robot/keyframe_inputs.xml"
    builder = sim.ModelBuilder()
    for i in range(2):
        builder.add_mjcf(path, name=f"arm{i}", keyframe="running", articulation=sim.ArticulationOptions(),
                         base_position=(i, 0, 0), base_orientation=(0, 0, 1, 0))
    template = builder.finalize(device="cpu").multibody_template
    compiled = template.compilation
    reset = compiled.keyframe_reset
    commands = {row.name: dict(reset.ctrl)[column] for column, row in
                enumerate(compiled.imported_actuators, compiled.imported_actuator_offset)}
    for i in range(2):
        assert commands[f"arm{i}::slide_motor"] == 6.5
        assert commands[f"arm{i}::yaw_filter"] == .8
    assert dict(reset.act) == {0: .3, 1: .3}
    for i, (slot, xyz, wxyz) in enumerate(reset.mocap):
        assert slot == i
        np.testing.assert_allclose(xyz, [i - .4, -.2, .7])
        np.testing.assert_allclose(wxyz, [-2**-.5, 0., 0., 2**-.5])


def test_keyframe_requires_one_shared_clock():
    path = Path(__file__).resolve().parents[1] / "reference_newton/robot/keyframe_inputs.xml"
    builder = sim.ModelBuilder()
    for key in ("running", "prefix"):
        builder.add_mjcf(path, name=key, keyframe=key, articulation=sim.ArticulationOptions())
    with pytest.raises(ValueError, match="same initial time"):
        builder.finalize(device="cpu")


def test_unrepresentable_clock_increment_rejects_before_advance(tmp_path):
    from tyx.compat import warp as wp
    path = Path(__file__).resolve().parents[1] / "reference_newton/robot/keyframe_inputs.xml"
    asset = tmp_path / "clock.xml"
    asset.write_text(path.read_text().replace('time="1.25"', 'time="1e8"'))
    builder = sim.ModelBuilder()
    builder.add_mjcf(asset, keyframe="running")
    model = builder.finalize(device="cpu")
    with wp.use_cpu_mode("cpu_llvm"), sim.solvers.SolverPhyCore(model, use_mujoco_tyx=True) as solver:
        fields = ("time", "qpos", "qvel", "act")
        before = {name: solver._owner.read(name).copy() for name in fields}
        receipt = solver.step(model.state(), model.state(), model.control(), dt=.001)
        assert receipt.status == sim.StepStatus.REJECTED
        for name in fields:
            np.testing.assert_array_equal(solver._owner.read(name), before[name])
