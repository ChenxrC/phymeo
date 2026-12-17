"""MJCF contact declarations must reach narrowphase through the public solver."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from phymeo import sim

ASSETS = Path(__file__).resolve().parents[1] / "reference_newton/robot/mjcf_contact"


def scene(case):
    return (ASSETS / f"{case}.xml").read_text(encoding="utf-8")


@pytest.mark.parametrize("case", ["pair", "terrain"])
@pytest.mark.parametrize("device,tyx", [("cpu", True), ("cuda:0", True), ("cuda:0", False)])
def test_public_contacts(case, device, tyx, record_property):
    tx = pytest.importorskip("tyx")
    from tyx.compat import warp as wp
    if device != "cpu" and not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    if not tyx and not os.environ.get("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("requires native payload")
    path = ASSETS / f"{case}.xml"
    platform = device.split(":")[0]
    reference = json.loads((ASSETS / f"warp38_{platform}.json").read_text())["cases"][case]
    assert reference["xml_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    b = sim.ModelBuilder(gravity=(0, 0, -9.81))
    b.add_mjcf(path, name="robot")
    model = b.finalize(device=device)
    if case == "pair":
        row, = model.multibody_template.compilation.contact_pairs
        assert dict(row[2])["condim"] == 1
        assert dict(row[2])["margin"] == .001
        assert dict(row[2])["friction"] == (.7, .3, .2, .1, .1)
    with wp.use_cpu_mode("cpu_llvm"), sim.solvers.SolverPhyCore(
            model, use_mujoco_tyx=tyx, contact_observations=True) as solver:
        assert solver.backend == ("mujoco_tyx" if tyx else "phycore_cuda")
        out = model.state()
        receipt = solver.step(model.state(), out, model.control(), dt=.001)
        assert receipt.status == sim.StepStatus.ACCEPTED, receipt.reason
        contacts = solver.observe_constraints(out, world=0).contacts
        heights, loads = {}, {}
        for contact in contacts:
            names = {v.name.rsplit("::", 1)[-1] for v in (contact.first, contact.second)}
            surface = "floor" if case == "pair" else "hill_shape"
            assert surface in names, names
            ball, = names - {surface}
            assert ball not in heights
            heights[ball] = contact.position_m[2]
            f = np.asarray(contact.force_n)
            if contact.first.name.endswith(ball):
                f = -f
            assert f[2] > 9.81 and np.linalg.norm(f[:2]) < .02 * f[2]
            oracle = reference["contacts"][ball]
            assert oracle["surface"] == surface
            np.testing.assert_allclose(f, oracle["force"], rtol=2e-5, atol=2e-5)
            np.testing.assert_allclose(contact.position_m, oracle["position"], atol=1e-6, rtol=0.)
            loads[ball] = float(f[2])
        expected = {"low_ball": -.001}
        if case == "terrain":
            expected["high_ball"] = .199
        assert heights.keys() == expected.keys()
        assert heights.keys() == reference["contacts"].keys()
        np.testing.assert_allclose(out.joint_qd, reference["qvel"], rtol=2e-5, atol=2e-8)
        np.testing.assert_allclose(list(heights.values()), [expected[k] for k in heights], atol=1e-4)
        assert np.all(out.joint_qd > 0)
        record_property("heights_m", str(heights))
        record_property("force_N", str(loads))
        record_property("velocities", out.joint_qd.tolist())


@pytest.mark.parametrize("ext", ["bin", "png", "rgb", "gray16", "inline"])
def test_asymmetric_heightfield_encoding_and_snapshot(tmp_path, ext):
    from xml.etree import ElementTree as ET
    root = ET.fromstring(scene("terrain"))
    node = root.find("asset/hfield")
    for k in ("elevation", "nrow", "ncol"):
        del node.attrib[k]
    grid = np.array([[1, 2, 4], [2, 5, 6]], dtype=np.uint8)
    if ext == "inline":
        node.attrib.update(nrow="2", ncol="3", elevation="1 2 4 2 5 6")
    else:
        directory = tmp_path / "maps"
        directory.mkdir()
        ET.SubElement(root, "compiler", meshdir="maps")
        raster = directory / ("terrain.bin" if ext == "bin" else "terrain.png")
        if ext == "bin":
            import struct
            raster.write_bytes(struct.pack("<ii", 2, 3) + grid[::-1].astype("<f4").tobytes())
        else:
            image = pytest.importorskip("PIL.Image")
            values = (grid.astype(np.uint16) << 8 if ext == "gray16" else
                      np.stack((grid, grid * 0, grid * 0 + 255), axis=-1) if ext == "rgb" else grid)
            image.fromarray(values).save(raster)
        node.set("file", raster.name)
    path = tmp_path / "robot.xml"
    ET.ElementTree(root).write(path)
    builder = sim.ModelBuilder()
    builder.add_mjcf(path, name="robot")
    if ext != "inline":
        raster.unlink()
    template = builder.finalize(device="cpu").multibody_template
    terrain, = template.compilation.statics
    np.testing.assert_allclose(terrain.heightfield, [[.2, .8, 1.], [0., .2, .6]])
    assert terrain.heightfield_base == .04


def test_terrain_display_uses_the_collision_elevations(tmp_path):
    from phymeo.builders.native_assembly import NativeAssetInstance
    from phymeo.builders.primitive_phycore import compile_phymeo_native
    path = tmp_path / "hill.xml"
    path.write_text(scene("terrain"))
    template = compile_phymeo_native(
        timestep=.001, gravity=(0, 0, -9.81), static_shapes=(), rigid_shapes=(), integrator="euler",
        assets=(NativeAssetInstance("robot", str(path)),), capture_visuals=True, cpu=True)
    terrain, = template.compilation.statics
    surface, = template.visual_scene.meshes
    assert surface.vertices.shape == (16, 3) and surface.triangles.shape == (18, 3)
    np.testing.assert_allclose(surface.vertices[:, 2], terrain.heightfield.ravel() * .2)


@pytest.mark.parametrize("replacement,error", [
    ('geom2="absent"', "unknown shape"), ('geom2="low_ball"', "distinct"),
])
def test_invalid_pair(tmp_path, replacement, error):
    path = tmp_path / "scene.xml"
    path.write_text(scene("pair").replace('geom2="floor"', replacement))
    with pytest.raises(ValueError, match=error):
        builder = sim.ModelBuilder()
        builder.add_mjcf(path)
        builder.finalize()


@pytest.mark.parametrize("device,tyx", [("cpu", True), ("cuda:0", True), ("cuda:0", False)])
def test_original_hfield_asset(device, tyx):
    tx = pytest.importorskip("tyx")
    from tyx.compat import warp as wp
    if device != "cpu" and not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    if not tyx and not os.environ.get("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("requires native payload")
    path = Path(__file__).resolve().parents[2] / "src/mujoco_tyx/test_data/hfield/hfield.xml"
    builder = sim.ModelBuilder()
    builder.add_mjcf(path, name="original")
    model = builder.finalize(device=device)
    with wp.use_cpu_mode("cpu_llvm"), sim.solvers.SolverPhyCore(model, use_mujoco_tyx=tyx) as solver:
        out = model.state()
        receipt = solver.step(model.state(), out, model.control(), dt=.001)
        assert receipt.status == sim.StepStatus.ACCEPTED, receipt.reason
        np.testing.assert_allclose(out.joint_qd[:3], [0., 0., -.00981], atol=1e-6)
