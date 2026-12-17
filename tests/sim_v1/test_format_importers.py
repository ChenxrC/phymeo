"""Frozen format inputs, original source identities and real legacy HOST coverage."""

import hashlib
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from phymeo.builders.floating_urdf import load_floating_urdf
from phymeo.builders.scene_compiler import ArticulationWorld, SceneDeclaration, scene_capabilities
from phymeo.dynamics.floating_robot import FloatingRobotState
from phymeo.runtime._floating_robot_participant import FloatingRobotCommand
from phymeo.runtime.contact_scene import ContactSceneBuilder
from phymeo.runtime.robot_scene import RobotCommand
from phymeo.sim import _format_importers as importer
from phymeo.sim._format_importers import read_floating_urdf, read_mjcf, read_usd
from phymeo.sim._importers import read_urdf

ASSETS = Path(__file__).resolve().parents[1] / "reference_newton" / "robot"
GRAVITY = (0.0, 0.0, -9.81)


def _mesh_asset(tmp_path, suffix):
    folder = tmp_path / "asset"
    (folder / "models").mkdir(parents=True)
    for name in (f"mesh_arm.{suffix}", "models/tetra.obj", "models/bracket.obj"):
        (folder / name).write_bytes((ASSETS / "mesh_assets" / name).read_bytes())
    return folder / f"mesh_arm.{suffix}"


def _assert_same_fixed_physics(actual, expected, *, atol=1e-13):
    assert actual.joint_names == expected.joint_names
    assert actual.link_names == expected.link_names
    assert actual.model.joint_types == expected.model.joint_types
    for field in (
        "parents", "joint_position", "joint_orientation", "joint_axis", "mass",
        "com", "inertia_diagonal", "gravity",
    ):
        np.testing.assert_allclose(
            getattr(actual.model, field), getattr(expected.model, field), rtol=0, atol=atol,
        )
    np.testing.assert_allclose(actual.lower, expected.lower, rtol=0, atol=atol)
    np.testing.assert_allclose(actual.upper, expected.upper, rtol=0, atol=atol)
    assert len(actual.collisions) == len(expected.collisions)
    for a, b in zip(actual.collisions, expected.collisions, strict=True):
        assert (a.link_name, a.name, a.link_index, a.shape.kind) == (
            b.link_name, b.name, b.link_index, b.shape.kind,
        )
        assert a.shape.radius == pytest.approx(b.shape.radius, abs=atol)
        np.testing.assert_allclose(a.local_vertices, b.local_vertices, rtol=0, atol=atol)
        for q in ([0, 0], [np.pi / 2, 0.125], [-np.arctan2(4, 3), -0.0625]):
            np.testing.assert_allclose(
                actual.collision_motion(np.array(q, dtype=float))[a.shape.key].start,
                expected.collision_motion(np.array(q, dtype=float))[b.shape.key].start,
                rtol=0, atol=atol,
            )


def test_real_fixed_mjcf_matches_pr00_urdf_physics_and_retains_absent_ratings():
    record = read_mjcf(ASSETS / "arm.mjcf.xml", gravity=GRAVITY)
    reference = read_urdf(ASSETS / "arm.urdf", gravity=GRAVITY)
    _assert_same_fixed_physics(record.asset, reference.asset)
    assert (record.nq, record.nv, record.nd) == (2, 2, 2)
    assert record.drive_q_indices == record.drive_v_indices == (0, 1)
    assert record.names["joint"] == ("yaw", "slide")
    assert record.names["link"] == ("base", "boom", "tool")
    assert record.names["collider"] == ("tool/marker",)
    assert record.asset.effort_limit == record.asset.velocity_limit == (None, None)
    assert reference.asset.effort_limit == (12.0, 8.0)
    with pytest.raises(ValueError):
        record.asset.model.mass.flags.writeable = True
    with pytest.raises(TypeError):
        record.names["joint"] = ()


@pytest.mark.parametrize("filename", ["arm.usda", "arm_cm_y.usda"])
def test_real_usd_units_axes_physics_and_exact_prim_paths_match_urdf(filename):
    pytest.importorskip("pxr.Usd")
    record = read_usd(ASSETS / filename, gravity=GRAVITY)
    reference = read_urdf(ASSETS / "arm.urdf", gravity=GRAVITY)
    _assert_same_fixed_physics(record.asset, reference.asset, atol=2e-7)
    assert (record.nq, record.nv, record.nd) == (2, 2, 2)
    assert record.dependencies == ()
    assert record.names["joint_path"] == ("/arm/yaw", "/arm/slide")
    assert record.names["link_path"] == ("/arm/base", "/arm/boom", "/arm/tool")
    assert record.names["collider_path"] == ("/arm/tool/marker",)
    assert record.names["authored_joint"] == ("mount", "yaw", "slide")
    assert record.name_to_index["prim_path"]["/arm/tool/marker"] >= 0
    assert record.asset.effort_limit == record.asset.velocity_limit == (None, None)
    assert hasattr(record.asset, "authored_to_model_points")  # Preserve USD anchor semantics.
    with pytest.raises(ValueError):
        record.asset.model.mass.flags.writeable = True


@pytest.mark.parametrize("reader,suffix", [(read_mjcf, "xml"), (read_floating_urdf, "urdf")])
def test_collision_dependencies_are_hashed_and_changed_bytes_invalidate_cache(
    tmp_path, monkeypatch, reader, suffix,
):
    path = _mesh_asset(tmp_path, suffix)
    cache, calls = {}, []
    name = "load_mjcf" if suffix == "xml" else "load_floating_urdf"
    original = getattr(importer, name)

    def parse(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(importer, name, parse)
    first = reader(path, gravity=GRAVITY, _cache=cache)
    same = reader(path.parent / "." / path.name, gravity=np.array(GRAVITY), _cache=cache)
    assert same is first and len(calls) == 1
    assert {Path(name).name for name, _ in first.dependencies} == {"tetra.obj", "bracket.obj"}
    assert first.names["visual"] == ("carrier/display",)
    assert first.names["collider"] == ("base/root_marker", "carrier/bracket")
    for name, digest in first.dependencies:
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
    mesh = path.parent / "models" / "tetra.obj"
    mesh.write_bytes(mesh.read_bytes().replace(b"v 1 0 0", b"v 2 0 0"))
    changed = reader(path, gravity=GRAVITY, _cache=cache)
    assert len(calls) == 2 and changed.identity != first.identity
    assert changed.source_sha256 == first.source_sha256
    assert changed.dependencies != first.dependencies
    assert changed.asset.collisions[0].local_vertices != first.asset.collisions[0].local_vertices
    saved = cache.copy()
    mesh.unlink()
    with pytest.raises(ValueError, match="cannot read collision OBJ"):
        reader(path, gravity=GRAVITY, _cache=cache)
    assert cache == saved


@pytest.mark.parametrize(
    "reader,suffix,options",
    [(read_mjcf, "xml", {}), (read_floating_urdf, "urdf", {}),
     (read_floating_urdf, "urdf", {"collapse_fixed_joints": True})],
)
def test_physical_parsers_use_hashed_source_and_obj_bytes_after_source_deletion(
    tmp_path, monkeypatch, reader, suffix, options,
):
    path = _mesh_asset(tmp_path, suffix)
    source = path.read_bytes()
    resources = {p: p.read_bytes() for p in (path.parent / "models").glob("*.obj")}
    name = "load_mjcf" if suffix == "xml" else "load_floating_urdf"
    original = getattr(importer, name)

    def delete_after_snapshot(*args, **kwargs):
        assert kwargs["source"] == source
        assert kwargs["resource_bytes"] == resources
        path.unlink()
        for resource in resources:
            resource.unlink()
        return original(*args, **kwargs)

    monkeypatch.setattr(importer, name, delete_after_snapshot)
    record = reader(path, gravity=GRAVITY, options=options)
    assert record.source_sha256 == hashlib.sha256(source).hexdigest()
    assert len(record.asset.collisions) == 2
    assert len(record.dependencies) == 2


def test_mjcf_unused_display_mesh_needs_no_file_or_physical_dependency(tmp_path):
    path = _mesh_asset(tmp_path, "xml")
    root = ET.fromstring(path.read_bytes())
    ET.SubElement(root.find("asset"), "mesh", name="only_display")
    root.find(".//geom[@name='display']").set("mesh", "only_display")
    ET.ElementTree(root).write(path, encoding="utf-8")
    record = read_mjcf(path, gravity=GRAVITY)
    assert record.names["visual"] == ("carrier/display",)
    assert len(record.dependencies) == 2


@pytest.mark.parametrize("tag", ["include", "default", "actuator"])
def test_unrepresented_mjcf_configuration_is_rejected_without_cache_entries(tmp_path, tag):
    root = ET.fromstring((ASSETS / "arm.mjcf.xml").read_bytes())
    ET.SubElement(root, tag)
    path = tmp_path / "bad.xml"
    ET.ElementTree(root).write(path, encoding="utf-8")
    cache = {}
    with pytest.raises(ValueError):
        read_mjcf(path, gravity=GRAVITY, _cache=cache)
    assert cache == {}


def test_usd_snapshot_is_parsed_in_anonymous_stage_before_disk_mutation(tmp_path, monkeypatch):
    pytest.importorskip("pxr.Usd")
    path = tmp_path / "arm.usda"
    source = (ASSETS / "arm.usda").read_bytes()
    path.write_bytes(source)
    original = importer.load_usd

    def remove_source(stage, **kwargs):
        assert stage.GetRootLayer().anonymous
        path.unlink()
        return original(stage, **kwargs)

    monkeypatch.setattr(importer, "load_usd", remove_source)
    record = read_usd(path, gravity=GRAVITY)
    assert record.source_sha256 == hashlib.sha256(source).hexdigest()
    assert record.names["collider_path"] == ("/arm/tool/marker",)


def test_usd_changed_source_is_reparsed_and_cache_keeps_distinct_gravity(tmp_path, monkeypatch):
    pytest.importorskip("pxr.Usd")
    path = tmp_path / "arm.usda"
    path.write_bytes((ASSETS / "arm.usda").read_bytes())
    cache, calls = {}, []
    original = importer.load_usd

    def parse(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(importer, "load_usd", parse)
    first = read_usd(path, gravity=GRAVITY, _cache=cache)
    assert read_usd(path, gravity=GRAVITY, _cache=cache) is first
    assert len(calls) == 1
    zero_g = read_usd(path, gravity=(0, 0, 0), _cache=cache)
    assert zero_g.identity != first.identity
    path.write_bytes(path.read_bytes().replace(b"double radius = 0.03125", b"double radius = 0.0625"))
    changed = read_usd(path, gravity=GRAVITY, _cache=cache)
    assert len(calls) == 3 and changed.identity != first.identity
    assert changed.asset.collisions[0].shape.radius == 0.0625
    assert first.asset.collisions[0].shape.radius == 0.03125


@pytest.mark.parametrize("text", [
    '#usda 1.0\n(subLayers = [@other.usda@])\n',
    '#usda 1.0\ndef Xform "x" (references = @other.usda@</rig>) {}\n',
    '#usda 1.0\ndef Xform "x" (payload = @other.usda@</rig>) {}\n',
])
def test_unresolved_usd_composition_is_rejected_without_cache_entry(tmp_path, text):
    path = tmp_path / "external.usda"
    path.write_text(text, encoding="utf-8")
    cache = {}
    with pytest.raises(ValueError, match="E_DEPENDENCY"):
        read_usd(path, gravity=GRAVITY, _cache=cache)
    assert cache == {}


@pytest.mark.parametrize("suffix", ["usdc", "usdz"])
def test_usd_binary_or_package_extension_is_not_silently_treated_as_usda(tmp_path, suffix):
    path = tmp_path / f"arm.{suffix}"
    path.write_bytes((ASSETS / "arm.usda").read_bytes())
    with pytest.raises(ValueError, match="E_FORMAT"):
        read_usd(path, gravity=GRAVITY)


def test_missing_optional_usd_dependency_has_an_explicit_diagnostic(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "pxr", None)
    with pytest.raises(ImportError, match="E_DEPENDENCY.*usd-core"):
        read_usd(ASSETS / "arm.usda", gravity=GRAVITY)


@pytest.mark.parametrize("reader,filename", [
    (read_mjcf, "arm.mjcf.xml"), (read_floating_urdf, "arm.urdf"),
])
def test_source_path_gravity_and_format_options_define_snapshot_identity(tmp_path, reader, filename):
    first, second = tmp_path / filename, tmp_path / ("other-" + filename)
    first.write_bytes((ASSETS / filename).read_bytes())
    second.write_bytes(first.read_bytes())
    cache = {}
    a = reader(first, gravity=GRAVITY, _cache=cache)
    b = reader(second, gravity=GRAVITY, _cache=cache)
    c = reader(first, gravity=(0, 0, 0), _cache=cache)
    assert len({a.identity, b.identity, c.identity}) == 3
    assert a.source_sha256 == b.source_sha256
    with pytest.raises(ValueError, match="unsupported.*options"):
        reader(first, gravity=GRAVITY, options={"silent_fallback": True}, _cache=cache)
    if reader is read_floating_urdf:
        folded = reader(first, gravity=GRAVITY, options={"collapse_fixed_joints": True}, _cache=cache)
        assert folded.identity != a.identity
        with pytest.raises(ValueError, match="must be bool"):
            reader(first, gravity=GRAVITY, options={"collapse_fixed_joints": None})


def test_floating_root_has_distinct_q_v_and_child_drive_maps():
    record = read_floating_urdf(ASSETS / "arm.urdf", gravity=GRAVITY)
    fixed = read_urdf(ASSETS / "arm.urdf", gravity=GRAVITY)
    assert (record.nq, record.nv, record.nd) == (9, 8, 2)
    assert record.drive_q_indices == (7, 8) and record.drive_v_indices == (6, 7)
    assert record.names["joint"] == ("yaw", "slide")
    assert record.names["link"] == ("base", "boom", "tool")
    np.testing.assert_array_equal(record.asset.model.root.inverse_mass, [1.0])
    np.testing.assert_array_equal(record.asset.model.children.mass, fixed.asset.model.mass)
    assert record.asset.model.body_count == 3
    assert fixed.nq == fixed.nv == 2 and record.identity != fixed.identity
    with pytest.raises(ValueError):
        record.asset.model.root.inverse_mass.flags.writeable = True


def test_folded_floating_source_catalog_retains_fixed_links_and_joint_ids(tmp_path):
    root = ET.fromstring((ASSETS / "arm.urdf").read_bytes())
    extension = ET.SubElement(root, "link", name="mount_frame")
    collision = ET.SubElement(extension, "collision", name="marker")
    ET.SubElement(ET.SubElement(collision, "geometry"), "sphere", radius="0.02")
    joint = ET.SubElement(root, "joint", name="fixed_mount", type="fixed")
    ET.SubElement(joint, "parent", link="base")
    ET.SubElement(joint, "child", link="mount_frame")
    ET.SubElement(joint, "origin", xyz="0 0 0.25")
    path = tmp_path / "folded.urdf"
    ET.ElementTree(root).write(path, encoding="utf-8")
    with pytest.raises(ValueError, match="fixed"):
        read_floating_urdf(path, gravity=GRAVITY)
    record = read_floating_urdf(path, gravity=GRAVITY, options={"collapse_fixed_joints": True})
    assert (record.nq, record.nv, record.nd) == (9, 8, 2)
    assert "fixed_mount" in record.names["authored_joint"]
    assert "fixed_mount" not in record.names["joint"]
    assert "mount_frame" in record.names["link"]
    assert record.asset.sites["mount_frame"].body_index == 0
    assert "mount_frame/marker" in record.names["collider"]


def _floating_scene(path, state, *, asset=None):
    builder = ContactSceneBuilder(gravity=GRAVITY)
    n = len(state.v) - 6
    builder.add_floating_urdf(
        1, path, world=17, robot_state=state,
        kp=[1.0] * n, kd=[0.1] * n, effort_limit=[1.0] * n,
        loader=None if asset is None else lambda *args, **kwargs: asset,
    )
    return builder.build(backend="host")


def test_frozen_floating_record_matches_existing_real_host_q_v_and_loads():
    path = ASSETS / "arm.urdf"
    record = read_floating_urdf(path, gravity=GRAVITY)
    initial = FloatingRobotState(
        np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.02]),
        np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.2, 0.01, -0.02]),
    )
    declaration = SceneDeclaration((ArticulationWorld(
        17, record.asset, initial, kp=np.ones(2), kd=np.full(2, 0.1), effort_limit=np.ones(2),
    ),))
    report = scene_capabilities(declaration, "host")
    assert report.supported and "floating_root" in report.features
    command = FloatingRobotCommand(RobotCommand([0.1, 0.02], feedforward=[0.2, -0.1]))
    with _floating_scene(path, initial) as legacy, _floating_scene(
        path, initial, asset=record.asset,
    ) as frozen:
        for tick in range(1, 11):
            a = legacy.step(0.001, actions={1: command})
            b = frozen.step(0.001, actions={1: command})
            assert a.step_number == b.step_number == tick
            assert a.time_s == b.time_s
            a, b = a.robots[17, 1], b.robots[17, 1]
            assert a.q.shape == b.q.shape == (9,) and a.v.shape == b.v.shape == (8,)
            for name in ("q", "v", "applied_effort_full", "contact_effort_full"):
                np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=0, atol=1e-13)


def test_root_only_snapshot_runs_real_host_with_seven_q_six_v_and_zero_drives(tmp_path):
    path = tmp_path / "free.urdf"
    path.write_text(
        '<robot name="free"><link name="base"><inertial><mass value="2"/>'
        '<inertia ixx="0.25" iyy="0.5" izz="0.75" ixy="0" ixz="0" iyz="0"/>'
        '</inertial></link></robot>', encoding="utf-8",
    )
    record = read_floating_urdf(path, gravity=GRAVITY)
    assert (record.nq, record.nv, record.nd) == (7, 6, 0)
    assert record.drive_q_indices == record.drive_v_indices == ()
    assert record.names["joint"] == record.names["authored_joint"] == ()
    assert record.names["link"] == ("base",)
    assert record.asset.model.children is None
    np.testing.assert_array_equal(record.asset.model.root.inverse_mass, [0.5])
    initial = FloatingRobotState(np.array([0, 0, 0, 0, 0, 0, 1.0]), np.zeros(6))
    with _floating_scene(path, initial, asset=record.asset) as scene:
        result = scene.step(0.001, actions={1: FloatingRobotCommand(None)})
        row = result.robots[17, 1]
        np.testing.assert_allclose(row.q, [0, 0, -9.81e-6, 0, 0, 0, 1], rtol=0, atol=1e-14)
        np.testing.assert_allclose(row.v, [0, 0, -9.81e-3, 0, 0, 0], rtol=0, atol=1e-14)


def test_byte_snapshot_does_not_change_legacy_floating_loader_disk_default(tmp_path):
    path = _mesh_asset(tmp_path, "urdf")
    assert len(load_floating_urdf(path).collisions) == 2
    with pytest.raises(ValueError, match="resource byte snapshot"):
        load_floating_urdf(path, source=path.read_bytes(), resource_bytes={})

@pytest.mark.parametrize("representation", ["usd", "usdc", "usdz", "sublayer", "reference"])
def test_composed_usd_articulation_binds_after_its_files_are_removed(tmp_path, representation):
    pytest.importorskip("pxr.UsdUtils")
    from pxr import Sdf, Usd, UsdUtils

    from phymeo import sim

    base = tmp_path / "source.usda"
    base.write_bytes((ASSETS / "arm.usda").read_bytes())
    if representation in {"usd", "usdc"}:
        path = tmp_path / ("model." + representation)
        assert Sdf.Layer.FindOrOpen(str(base)).Export(str(path))
    elif representation == "usdz":
        path = tmp_path / "model.usdz"
        assert UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(base)), str(path))
    elif representation == "sublayer":
        path = tmp_path / "model.usda"
        layer = Sdf.Layer.CreateNew(str(path))
        layer.subLayerPaths = [base.name]
        # Units and axes are root-layer metadata in OpenUSD.
        from pxr import UsdGeom
        stage = Usd.Stage.Open(layer)
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        layer.Save()
    else:
        from pxr import UsdGeom
        path = tmp_path / "model.usda"
        stage = Usd.Stage.CreateNew(str(path))
        stage.DefinePrim("/arm", "Xform").GetReferences().AddReference(base.name, "/arm")
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        stage.GetRootLayer().Save()
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_usd(path, name="arm")
    path.unlink()
    base.unlink()
    model = builder.finalize(device="cpu")
    assert model.find_instance("arm") == arm
    desc = model.joint_descriptions()["arm"]
    assert desc.joint_names == ("yaw", "slide")
    assert model.multibody_template.asset_identities[0].format == "usd"
    np.testing.assert_allclose([row[1:3] for row in desc.limits],
                               [[-np.pi/2, 2*np.pi/3], [-.1, .25]], atol=2e-7)

def test_named_multibody_inputs_preserve_handles_and_world_layout(tmp_path):
    from phymeo import sim
    from phymeo.sim import ArticulationOptions

    path = tmp_path / "arm.xml"
    path.write_bytes((ASSETS / "arm.mjcf.xml").read_bytes())
    b = sim.ModelBuilder(world_keys=(42, 10), gravity=(0, 0, 0))
    handles = []
    for key in b.world_keys:
        handles.append(b.add_mjcf(path, name="arm", world=key, articulation=ArticulationOptions(
            joint_inputs=({"name": "yaw", "position": .2},))))
    path.unlink()
    model = b.finalize()
    for h in handles:
        assert model.find_instance("arm", world=h.world) == h
        np.testing.assert_allclose(model.state().joint_q[model.q_slice(h)], [.2, 0.], atol=2e-7)
    assert model.world_q_starts == (0, 2, 4)
    workspace = model.kinematics("arm")
    first = workspace.published_transforms(model.state(), 42)
    second = workspace.published_transforms(model.state(), 10)
    np.testing.assert_array_equal(first["tool"], second["tool"])


def test_default_mjcf_builder_accepts_authored_equality(tmp_path):
    from phymeo import sim
    xml = ET.fromstring((ASSETS / "arm.mjcf.xml").read_bytes())
    eq = ET.SubElement(xml, "equality")
    ET.SubElement(eq, "joint", name="pin", joint1="yaw", polycoef="0 0 0 0 0")
    path = tmp_path / "with-equality.xml"
    ET.ElementTree(xml).write(path)
    b = sim.ModelBuilder()
    h = b.add_mjcf(path, name="arm")
    path.unlink()
    model = b.finalize()
    assert model.lookup(h, "joint", "yaw").local_index == 0
    assert model.multibody_template.compilation.imported_equalities.joints


@pytest.mark.parametrize("suffix", ["urdf", "xml"])
def test_multibody_owns_external_mesh_at_asset_import(tmp_path, suffix):
    from phymeo import sim
    path = _mesh_asset(tmp_path, suffix)
    builder = sim.ModelBuilder()
    add = builder.add_urdf if suffix == "urdf" else builder.add_mjcf
    handle = add(path, name="arm")
    path.unlink()
    for obj in path.parent.rglob("*.obj"):
        obj.unlink()
    model = builder.finalize()
    assert model.find_instance("arm") == handle
    assert len(model.multibody_template.shape_bindings) >= 1

def test_urdf_builder_publishes_floating_base_on_the_shared_model():
    from phymeo import sim
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    handle = builder.add_urdf(ASSETS / "arm.urdf", fixed_base=False, name="arm", base_position=(1., 2., 3.))
    model = builder.finalize()
    desc = model.joint_descriptions()["arm"]
    assert desc.joint_names == ("free", "yaw", "slide")
    assert desc.dimensions == ((7, 6), (1, 1), (1, 1))
    assert model.find_instance("arm") == handle
    np.testing.assert_array_equal(model.state().joint_q[:3], [1., 2., 3.])
    assert (model.nq, model.nv, model.nd) == (9, 8, 2)
    np.testing.assert_allclose(model.state().joint_q, desc.initial_q)
