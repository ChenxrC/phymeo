"""Original anonymous MJCF assets through the public model, step and pose interfaces."""
import hashlib
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from phymeo import sim
from phymeo.builders._mjcf_declarations import assign_anonymous_names

ROOT = Path(__file__).resolve().parents[2]
REF = json.loads((ROOT / "tests/reference_newton/robot/anonymous_mjcf_reference.json").read_text())


def test_anonymous_names_preserve_declarations_and_references():
    text = """<mujoco><worldbody><body><joint/><body name="__phymeo_body_0"><joint name="__phymeo_joint_0"/>
    </body></body><body name="base"><freejoint/></body></worldbody>
    <tendon><fixed><joint joint="__phymeo_joint_0" coef="1"/></fixed><fixed name="hold"/></tendon>
    <actuator><motor tendon="hold"/><motor name="__phymeo_actuator_0" joint="__phymeo_joint_0"/></actuator>
    <equality><joint joint1="__phymeo_joint_0_"/></equality></mujoco>"""
    source = ET.fromstring(text)
    cold = ET.fromstring(text)
    for root in (source, cold):
        assign_anonymous_names(root)
        once = ET.tostring(root)
        assign_anonymous_names(root)
        assert ET.tostring(root) == once
    assert ET.tostring(source) == ET.tostring(cold)
    assert [b.get("name") for b in source.findall("worldbody//body")] == [
        "__phymeo_body_0_", "__phymeo_body_0", "base"]
    assert [j.get("name") for j in source.findall("worldbody//joint")] == ["__phymeo_joint_0__", "__phymeo_joint_0"]
    assert source.find("worldbody//freejoint").get("name") == "base_free"
    assert [x.get("name") for x in source.findall("actuator/*")] == ["__phymeo_actuator_0_", "__phymeo_actuator_0"]
    assert [x.get("name") for x in source.findall("tendon/*")] == ["__phymeo_tendon_0", "hold"]
    assert source.find("tendon/fixed/joint").attrib == {"joint": "__phymeo_joint_0", "coef": "1"}
    assert source.find("equality/joint").attrib == {"joint1": "__phymeo_joint_0_"}
    assert source.find("actuator/motor").get("tendon") == "hold"


@pytest.mark.parametrize("name", REF)
@pytest.mark.parametrize("device,use_tyx", [("cpu", True), ("cuda:0", True), ("cuda:0", False)])
def test_original_anonymous_mjcf(name, device, use_tyx, record_property):
    tyx = pytest.importorskip("tyx")
    from tyx.compat import warp as wp
    if device != "cpu" and not tyx.cuda.is_available():
        pytest.skip("requires CUDA")
    if not use_tyx and not os.environ.get("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("requires native CUDA payload")
    path = ROOT / "src/mujoco_tyx/test_data" / name
    ref = REF[name]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ref["sha256"]
    builder = sim.ModelBuilder()
    builder.add_mjcf(path, name="asset")
    model = builder.finalize(device=device)
    with wp.use_cpu_mode("cpu_llvm"), sim.solvers.SolverPhyCore(model, use_mujoco_tyx=use_tyx) as solver:
        assert solver.backend == ("mujoco_tyx" if use_tyx else "phycore_cuda")
        out = model.state()
        receipt = solver.step(model.state(), out, model.control(), dt=.001)
        assert receipt.status == sim.StepStatus.ACCEPTED, receipt.reason
        assert out.time == (.001,)
        transforms = model.kinematics("asset").published_transforms(out, 0)
        bodies = ET.parse(path).findall("worldbody//body")
        keys = [b.get("name", f"__phymeo_body_{i}") for i, b in enumerate(bodies)]
        assert set(transforms) == set(keys)
        poses = np.stack([transforms[k] for k in keys])
        for field, actual in (("q", out.joint_q), ("v", out.joint_qd),
                              ("xyz", poses[:, :3, 3]), ("rotation", poses[:, :3, :3])):
            error = float(np.max(np.abs(actual - np.asarray(ref[field]))))
            record_property(field, error)
            np.testing.assert_allclose(actual, ref[field], atol=2e-6, rtol=2e-5, err_msg=field)


def test_anonymous_portable_and_multibody_names_agree(tmp_path):
    path = tmp_path / "portable.xml"
    path.write_text("""<mujoco><worldbody><body><body pos="0 0 .5"><joint type="hinge" axis="0 1 0" range="-90 90"/>
        <inertial mass="1" pos="0 0 .25" diaginertia=".1 .1 .1"/></body></body></worldbody></mujoco>""")
    names = sim.read_mjcf(path, gravity=(0, 0, -9.81)).names
    assert names["joint"] == ("__phymeo_joint_0",)
    assert names["link"] == ("__phymeo_body_0", "__phymeo_body_1")
    for options in ({}, {"articulation": sim.ArticulationOptions()}):
        b = sim.ModelBuilder()
        b.add_mjcf(path, name="instance", **options)
        model = b.finalize(device="cpu")
        assert model.joint_descriptions()["instance"].joint_names == names["joint"]
        assert {n for n, _ in model.multibody_template.body_bindings} == {
            "instance::" + n for n in names["link"]}


def test_anonymous_actuator_keyframe_uses_compiled_slot():
    path = ROOT / "src/mujoco_tyx/test_data/actuation/muscle.xml"
    b = sim.ModelBuilder()
    b.add_mjcf(path, name="asset", keyframe=0)
    model = b.finalize(device="cpu")
    compilation = model.multibody_template.compilation
    assert compilation.imported_actuators[0].name == "asset::__phymeo_actuator_0"
    assert compilation.keyframe_reset.ctrl == ((compilation.imported_actuator_offset, .123),)
    assert compilation.keyframe_reset.act == ((0, .456),)
