"""Two-file MJCF assembly through the same public model and solver as a flat arm."""
import hashlib
import json
import os
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from phymeo import sim
from phymeo.builders._mjcf_include import expand_includes

ASSETS = Path(__file__).resolve().parents[1] / "reference_newton/robot"
SPLIT = ASSETS / "include_arm/arm.xml"


@pytest.mark.tyx
@pytest.mark.parametrize("device,tyx", [
    ("cpu", True),
    pytest.param("cuda:0", True, marks=pytest.mark.cuda),
    pytest.param("cuda:0", False, marks=pytest.mark.cuda),
])
def test_equivalent_arm(device, tyx, tmp_path, record_property):
    tx = pytest.importorskip("tyx")
    from tyx.compat import warp as wp
    if device != "cpu" and not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    if not tyx and not os.environ.get("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("requires native payload")
    # The flat reference uses the existing, independently authored two-joint arm.
    flat = tmp_path / "flat.xml"
    root = ET.parse(ASSETS / "arm.mjcf.xml")
    ET.SubElement(ET.SubElement(root.getroot(), "actuator"), "motor",
                  name="yaw_motor", joint="yaw", gear="1", ctrlrange="-5 5")
    ET.SubElement(ET.SubElement(root.getroot(), "keyframe"), "key", name="push", ctrl="2")
    root.write(flat)
    results = []
    for path in (flat, SPLIT):
        builder = sim.ModelBuilder(gravity=(0, 0, 0))
        arm = builder.add_mjcf(path, name="arm", keyframe="push")
        model = builder.finalize(device=device)
        desc = model.joint_descriptions()["arm"]
        assert desc.joint_names == ("yaw", "slide") and desc.dimensions == ((1, 1), (1, 1))
        assert desc.drive_q == desc.drive_v == (0, 1)
        np.testing.assert_allclose([j[1:3] for j in desc.limits], [[-np.pi/2, 2*np.pi/3], [-.1, .25]])
        t = model.multibody_template
        motor, = t.compilation.imported_actuators
        assert (motor.name, motor.target) == ("arm::yaw_motor", "arm::yaw")
        shape, = t.contact_shapes
        assert (shape.name, shape.body_name) == ("arm::marker", "arm::tool")
        geom, = t.compilation.geom_rows
        assert geom[2:5] == ("sphere", (.03125,), (.125, -.0625, .03125))
        with wp.use_cpu_mode("cpu_llvm"), sim.solvers.SolverPhyCore(model, use_mujoco_tyx=tyx) as solver:
            assert solver.backend == ("mujoco_tyx" if tyx else "phycore_cuda")
            out = model.state()
            receipt = solver.step(model.state(), out, model.control(), dt=.001)
            assert receipt.status == sim.StepStatus.ACCEPTED, receipt.reason
            assert out.time == (.001,)
            np.testing.assert_allclose(solver._owner.read("qfrc_actuator")[0], [2., 0.], atol=1e-6)
            pose = model.kinematics(arm.name).published_transforms(out, 0)["tool"]
            results.append((out.joint_q.copy(), out.joint_qd.copy(), pose.copy()))
    for actual, expected in zip(results[1], results[0], strict=True):
        np.testing.assert_array_equal(actual, expected)
    q, v, pose = results[1]
    assert v[0] > 0 and v[1] < 0
    record_property("step", json.dumps(dict(q=q.tolist(), v=v.tolist(), xyz=pose[:3, 3].tolist())))


def test_fragment_edit_invalidates_cache_and_frozen_model_owns_inputs(tmp_path):
    shutil.copytree(SPLIT.parent, tmp_path / "source")
    path = tmp_path / "source/arm.xml"
    frag = path.parent / "parts/links.xml"
    # Exercise the portable reader and its cache separately from the actuator path.
    root = ET.parse(path)
    for tag in ("actuator", "keyframe"):
        root.getroot().remove(root.find(tag))
    root.write(path)
    cache = {}
    def read():
        return sim.read_mjcf(path, gravity=(0, 0, 0), _cache=cache)
    before = read()
    builder = sim.ModelBuilder()
    builder.add_mjcf(path, name="p")
    assert before.dependencies == ((frag.resolve().as_posix(), hashlib.sha256(frag.read_bytes()).hexdigest()),)
    frag.write_text(frag.read_text().replace('name="slide"', 'name="replacement"'))
    after = read()
    assert before.source_sha256 == after.source_sha256 and before.dependencies != after.dependencies
    assert after.names["joint"] == ("yaw", "replacement")
    path.unlink()
    frag.unlink()
    assert builder.finalize(device="cpu").joint_descriptions()["p"].joint_names == ("yaw", "slide")


def test_nested_paths_and_order(tmp_path):
    part = tmp_path / "sub"
    part.mkdir()
    (part / "a.xml").write_text('<fragment><one/><include file="b.xml"/><four/></fragment>')
    (part / "b.xml").write_text('<fragment><two/><three/></fragment>')
    def expand():
        root = ET.fromstring('<mujoco><include file="sub/a.xml"/></mujoco>')
        expand_includes(root, tmp_path / "main.xml")
        return [child.tag for child in root]
    assert expand() == ["one", "two", "three", "four"]
    (tmp_path / "b.xml").write_text('<fragment><from_main/></fragment>')
    assert expand() == ["one", "from_main", "four"]


@pytest.mark.parametrize("payload,error", [(None,"cannot load"), ("<bad","cannot load"),
    ("<empty/>","no child"), ('<x><include file="part.xml"/></x>',"cyclic")])
def test_bad_include_does_not_register_asset(tmp_path, payload, error):
    path = tmp_path / "main.xml"
    path.write_text('<mujoco><worldbody><include file="part.xml"/></worldbody></mujoco>')
    if payload is not None:
        (tmp_path / "part.xml").write_text(payload)
    b = sim.ModelBuilder()
    with pytest.raises(ValueError, match=error):
        b.add_mjcf(path, name="arm")
    b.add_mjcf(SPLIT, name="arm")

@pytest.mark.mesh_compiler
def test_top_level_fragment_merges_sections_and_resolves_local_mesh(tmp_path):
    assets = ASSETS / "mesh_assets"
    path = tmp_path / "mesh_arm.xml"
    document = ET.parse(assets / "mesh_arm.xml")
    root = document.getroot()
    meshes = root.find("asset")
    fragment = ET.Element("fragment")
    contributed = ET.SubElement(fragment, "asset")
    bracket = meshes.findall("mesh")[1]
    meshes.remove(bracket)
    contributed.append(bracket)
    root.insert(2, ET.Element("include", file="parts/bracket.xml"))
    document.write(path)
    parts = tmp_path / "parts"
    parts.mkdir()
    models = tmp_path / "models"
    models.mkdir()
    shutil.copy(assets / "models/tetra.obj", models)
    shutil.copy(assets / "models/bracket.obj", parts)
    ET.ElementTree(fragment).write(parts / "bracket.xml")
    builder = sim.ModelBuilder()
    builder.add_mjcf(path, name="mesh")
    shutil.rmtree(parts)
    shutil.rmtree(models)
    assert {g.name for g in builder.finalize(device="cpu").multibody_template.contact_shapes} == {
        "mesh::root_marker", "mesh::bracket"}


def test_unknown_joint_in_fragment_reference_is_rejected(tmp_path):
    shutil.copytree(SPLIT.parent, tmp_path / "source")
    path = tmp_path / "source/arm.xml"
    path.write_text(path.read_text().replace('joint="yaw"', 'joint="absent"'))
    with pytest.raises(ValueError, match="absent"):
        sim.ModelBuilder().add_mjcf(path)


def test_repeated_fragment_alias_is_rejected(tmp_path):
    (tmp_path / "part.xml").write_text("<x><body/></x>")
    root = ET.fromstring('<mujoco><include file="part.xml"/><include file="./part.xml"/></mujoco>')
    with pytest.raises(ValueError, match="repeated"):
        expand_includes(root, tmp_path / "main.xml")


def test_explicit_articulation_owns_fragment_before_finalize(tmp_path):
    shutil.copytree(SPLIT.parent, tmp_path / "robot")
    path = tmp_path / "robot/arm.xml"
    fragment = path.parent / "parts/links.xml"
    digest = hashlib.sha256(fragment.read_bytes()).hexdigest()
    builder = sim.ModelBuilder()
    builder.add_mjcf(path, name="p", articulation=sim.ArticulationOptions())
    fragment.unlink()
    model = builder.finalize(device="cpu")
    assert model.joint_descriptions()["p"].joint_names == ("yaw", "slide")
    assert model.instances[0].record.dependencies == ((fragment.resolve().as_posix(), digest),)
