"""URDF authoring snapshots and caches, without constructing or stepping a solver."""

import hashlib
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from phymeo import sim
from phymeo.builders.urdf import load_urdf
from phymeo.sim import AssetRecord, read_urdf
from phymeo.sim import _importers as importer

ASSETS = Path(__file__).resolve().parents[1] / "reference_newton" / "robot"
ARM = ASSETS / "arm.urdf"
GRAVITY = (0.0, 0.0, -9.81)


@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("kind", ["revolute", "prismatic", "continuous"])
@pytest.mark.parametrize("dynamics", ["", '<dynamics damping=".05"/>'])
def test_point_limit_does_not_replace_initial_pose(tmp_path, fixed, kind, dynamics):
    path = tmp_path / "stop.urdf"
    mass = ('<inertial><mass value="1"/><inertia ixx=".1" iyy=".1" izz=".1" '
            'ixy="0" ixz="0" iyz="0"/></inertial>')
    path.write_text(f"""<robot name="probe"><link name="base">{mass}</link>
      <link name="tip">{mass}</link><joint name="axis" type="{kind}">
      <parent link="base"/><child link="tip"/><axis xyz="1 0 0"/>
      <limit lower=".25" upper="0.250" effort="3" velocity=".2"/>{dynamics}</joint></robot>""")
    b = sim.ModelBuilder()
    arm = b.add_urdf(path, name="arm", fixed_base=fixed, base_position=(1., 2., 3.))
    model = b.finalize(device="cpu")
    desc = model.joint_descriptions()["arm"]
    bounds = (None, None) if kind == "continuous" else (.25, .25)
    assert desc.limits[-1] == ("axis", *bounds, .2, 3.)
    assert desc.drive_names == ("axis",)
    assert desc.dimensions == (((1, 1),) if fixed else ((7, 6), (1, 1)))
    state = model.state()
    assert state.joint_q[-1] == 0.
    if not fixed:
        np.testing.assert_array_equal(state.joint_q[:7], [1., 2., 3., 0., 0., 0., 1.])
    q = state.joint_q.copy()
    q[-1] = .25
    b.set_initial_state(arm, q=q, qd=state.joint_qd)
    assert b.finalize(device="cpu").state().joint_q[-1] == .25


@pytest.mark.parametrize("extra, expected", [
    ('velocity=".2"', (.2, 0.)), ('effort="3"', (None, 3.)), ("", (None, 0.)),
])
def test_continuous_joint_ignores_position_only(tmp_path, extra, expected):
    path = tmp_path / "wheel.urdf"
    path.write_text(f"""<robot name="r"><link name="base"/><link name="tip"><inertial>
      <mass value="1"/><inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/>
      </inertial></link><joint name="wheel" type="continuous">
      <parent link="base"/><child link="tip"/><limit lower="1" upper="-1" {extra}/>
      </joint></robot>""")
    b = sim.ModelBuilder()
    b.add_urdf(path, name="arm")
    desc = b.finalize(device="cpu").joint_descriptions()["arm"]
    assert desc.limits == (("wheel", None, None, *expected),)


def _mesh_asset(tmp_path):
    folder = tmp_path / "asset"
    (folder / "models").mkdir(parents=True)
    for file in ("mesh_arm.urdf", "models/tetra.obj", "models/bracket.obj"):
        (folder / file).write_bytes((ASSETS / "mesh_assets" / file).read_bytes())
    return folder / "mesh_arm.urdf"


def _write_xml(tmp_path, root):
    path = tmp_path / "arm.urdf"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def test_pr00_urdf_import_is_a_frozen_record_with_explicit_name_catalogs():
    result = read_urdf(ARM, gravity=GRAVITY)
    assert type(result) is AssetRecord
    assert (result.nq, result.nv, result.nd) == (2, 2, 2)
    assert result.drive_q_indices == result.drive_v_indices == (0, 1)
    assert result.source_sha256 == hashlib.sha256(ARM.read_bytes()).hexdigest()
    assert result.dependencies == ()
    assert result.options == {"collapse_fixed_joints": None, "depth_first": False}
    assert result.names["joint"] == result.names["authored_joint"] == ("yaw", "slide")
    assert result.names["link"] == ("base", "boom", "tool")
    assert result.name_to_index["link"]["base"] == 0
    assert result.names["collider"] == ("tool/marker",)
    assert result.names["collider:tool"] == ("marker",)
    assert result.names["visual"] == ("tool/display",)
    assert "display" not in result.names["collider:tool"]
    np.testing.assert_array_equal(result.asset.model.gravity, GRAVITY)
    with pytest.raises(ValueError):
        result.asset.model.mass.flags.writeable = True
    with pytest.raises(TypeError):
        result.names["joint"] = ()


def test_folded_frames_fixed_joints_and_link_local_collision_names_remain_distinct():
    result = read_urdf(ASSETS / "fixed_tool_probe.urdf", gravity=GRAVITY)
    assert result.names["joint"] == ("shoulder", "extension")
    assert result.names["authored_joint"] == (
        "mount",
        "shoulder",
        "bracket",
        "extension",
        "mount_collet",
        "install_tip",
    )
    assert result.names["link"] == (
        "base",
        "pedestal",
        "upper",
        "elbow",
        "slide",
        "collet",
        "probe",
    )
    assert result.name_to_index["link"]["collet"] == 5
    assert result.asset.sites["collet"].link_index == 1
    assert result.asset.sites["pedestal"].link_index is None
    assert result.names["collider:elbow"] == result.names["collider:collet"] == ("housing",)
    assert "elbow/housing" in result.names["collider"]
    assert "collet/housing" in result.names["collider"]
    assert result.name_to_index["joint"]["extension"] == 1


def test_root_collision_multiple_local_colliders_and_escaped_original_names(tmp_path):
    root = ET.fromstring(ARM.read_bytes())
    base, _, tool = root.findall("link")
    collision = ET.SubElement(base, "collision", name="marker")
    ET.SubElement(ET.SubElement(collision, "geometry"), "sphere", radius="0.02")
    tool.set("name", "tool/a")
    root.findall("joint")[1].find("child").set("link", "tool/a")
    tool.find("collision").set("name", "marker/b%")
    other = ET.SubElement(tool, "collision")
    ET.SubElement(ET.SubElement(other, "geometry"), "sphere", radius="0.01")
    result = read_urdf(_write_xml(tmp_path, root), gravity=GRAVITY)
    assert result.names["collider"] == (
        "base/marker",
        "tool%2Fa/marker%2Fb%25",
        "tool%2Fa/collision_1",
    )
    assert result.names["collider:tool/a"] == ("marker/b%", "collision_1")
    assert result.asset.collisions[0].link_index == -1
    assert result.name_to_index["collider:tool/a"]["collision_1"] == 1


def test_visual_only_missing_uri_remains_ignored_and_is_not_a_physical_dependency(tmp_path):
    path = _mesh_asset(tmp_path)
    root = ET.fromstring(path.read_bytes())
    root.find("link/visual/geometry/mesh").set("filename", "package://absent/display.stl")
    ET.ElementTree(root).write(path, encoding="utf-8")
    result = read_urdf(path, gravity=GRAVITY)
    assert result.names["visual"] == ("carrier/display",)
    assert {Path(name).name for name, _ in result.dependencies} == {"tetra.obj", "bracket.obj"}


def test_depth_first_changes_coordinate_order_without_changing_authored_joint_catalog(tmp_path):
    root = ET.fromstring(ARM.read_bytes())
    branch = ET.fromstring(ET.tostring(root.find("link[@name='boom']")))
    branch.set("name", "branch")
    root.append(branch)
    joint = ET.fromstring(ET.tostring(root.find("joint[@name='yaw']")))
    joint.set("name", "branch_yaw")
    joint.find("child").set("link", "branch")
    root.append(joint)
    path, cache = _write_xml(tmp_path, root), {}
    breadth = read_urdf(path, gravity=GRAVITY, _cache=cache)
    depth = read_urdf(path, gravity=GRAVITY, options={"depth_first": True}, _cache=cache)
    assert breadth.names["joint"] == ("yaw", "branch_yaw", "slide")
    assert depth.names["joint"] == ("yaw", "slide", "branch_yaw")
    assert breadth.names["authored_joint"] == depth.names["authored_joint"]
    assert breadth.identity != depth.identity


def test_cache_rereads_resources_but_does_not_reparse_unchanged_content(tmp_path, monkeypatch):
    path = _mesh_asset(tmp_path)
    cache, calls = {}, []
    original = importer.load_urdf

    def parse(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(importer, "load_urdf", parse)
    a = read_urdf(path, gravity=GRAVITY, _cache=cache)

    def unexpected_manifest(*args, **kwargs):
        raise AssertionError("unchanged XML was reparsed")

    monkeypatch.setattr(importer, "_manifest", unexpected_manifest)
    b = read_urdf(
        path.parent / "." / path.name,
        gravity=np.array(GRAVITY),
        options={"depth_first": False, "collapse_fixed_joints": None},
        _cache=cache,
    )
    assert b is a
    assert len(calls) == 1
    for name, digest in a.dependencies:
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
    # Same XML and path, but changed physical bytes must force a new parse.
    mesh = path.parent / "models" / "tetra.obj"
    old_stat = mesh.stat()
    mesh.write_bytes(mesh.read_bytes().replace(b"v 1 0 0", b"v 2 0 0"))
    os.utime(mesh, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    changed = read_urdf(path, gravity=GRAVITY, _cache=cache)
    assert len(calls) == 2
    assert changed is not a and changed.identity != a.identity
    assert changed.source_sha256 == a.source_sha256
    assert changed.dependencies != a.dependencies
    assert changed.asset.collisions[0].local_vertices != a.asset.collisions[0].local_vertices


def test_source_gravity_and_parser_options_are_part_of_cache_identity(tmp_path):
    path = tmp_path / "arm.urdf"
    path.write_bytes(ARM.read_bytes())
    cache = {}
    a = read_urdf(path, gravity=GRAVITY, _cache=cache)
    b = read_urdf(path, gravity=(0, 0, 0), _cache=cache)
    c = read_urdf(path, gravity=GRAVITY, options={"collapse_fixed_joints": True}, _cache=cache)
    assert len({a.identity, b.identity, c.identity}) == 3
    np.testing.assert_array_equal(b.asset.model.gravity, [0, 0, 0])
    assert hasattr(c.asset, "sites")
    path.write_bytes(path.read_bytes().replace(b'<mass value="0.5"', b'<mass value="0.75"'))
    changed = read_urdf(path, gravity=GRAVITY, _cache=cache)
    assert changed.source_sha256 != a.source_sha256
    np.testing.assert_array_equal(changed.asset.model.mass, [1.0, 0.75])


def test_same_bytes_at_distinct_canonical_paths_keep_distinct_provenance(tmp_path):
    first, second = tmp_path / "first.urdf", tmp_path / "second.urdf"
    first.write_bytes(ARM.read_bytes())
    second.write_bytes(ARM.read_bytes())
    cache = {}
    a = read_urdf(first, gravity=GRAVITY, _cache=cache)
    b = read_urdf(second, gravity=GRAVITY, _cache=cache)
    assert a.source_sha256 == b.source_sha256
    assert a.source != b.source and a.identity != b.identity


def test_parser_uses_the_exact_hashed_bytes_after_disk_changes(tmp_path, monkeypatch):
    path = _mesh_asset(tmp_path)
    source = path.read_bytes()
    resources = {p: p.read_bytes() for p in (path.parent / "models").glob("*.obj")}
    original = importer.load_urdf

    def mutate_after_snapshot(*args, **kwargs):
        assert kwargs["source"] == source
        assert kwargs["resource_bytes"] == resources
        path.write_text("<invalid", encoding="utf-8")
        for resource in resources:
            resource.unlink()
        return original(*args, **kwargs)

    monkeypatch.setattr(importer, "load_urdf", mutate_after_snapshot)
    result = read_urdf(path, gravity=GRAVITY)
    assert result.source_sha256 == hashlib.sha256(source).hexdigest()
    expected = {
        Path(os.path.normcase(str(p.resolve()))).as_posix(): hashlib.sha256(data).hexdigest()
        for p, data in resources.items()
    }
    assert dict(result.dependencies) == expected
    assert len(result.asset.collisions) == 2


def test_snapshot_loader_requires_every_obj_and_keeps_legacy_disk_default(tmp_path):
    path = _mesh_asset(tmp_path)
    assert len(load_urdf(path).collisions) == 2
    with pytest.raises(ValueError, match="resource byte snapshot"):
        load_urdf(path, source=path.read_bytes(), resource_bytes={})


def test_deleted_dependency_is_not_hidden_by_a_cached_success(tmp_path):
    path = _mesh_asset(tmp_path)
    cache = {}
    read_urdf(path, gravity=GRAVITY, _cache=cache)
    saved = cache.copy()
    (path.parent / "models" / "tetra.obj").unlink()
    with pytest.raises(ValueError, match="cannot read collision OBJ"):
        read_urdf(path, gravity=GRAVITY, _cache=cache)
    assert cache == saved


@pytest.mark.parametrize("reference", ["../outside.obj", "package://pkg/part.obj", "part.stl"])
def test_collision_resource_paths_follow_existing_loader_rules(tmp_path, reference):
    root = ET.fromstring(ARM.read_bytes())
    geometry = root.find("link/collision/geometry")
    geometry.clear()
    ET.SubElement(geometry, "mesh", filename=reference)
    cache = {}
    with pytest.raises(ValueError, match="outside|relative local|OBJ"):
        read_urdf(_write_xml(tmp_path, root), gravity=GRAVITY, _cache=cache)
    assert cache == {}


@pytest.mark.parametrize(
    "options",
    [
        {"floating": True},
        {"depth_first": 1},
        {"collapse_fixed_joints": 1},
        {"source": b"<robot/>"},
        {"meshdir": "other"},
    ],
)
def test_options_reject_unknown_or_ambiguous_parser_settings(options):
    with pytest.raises(ValueError):
        read_urdf(ARM, gravity=GRAVITY, options=options)


def test_failed_import_does_not_publish_cache_entries_and_can_be_retried(tmp_path):
    path, cache = tmp_path / "arm.urdf", {}
    path.write_bytes(b"<invalid")
    with pytest.raises(ValueError, match="Invalid URDF XML"):
        read_urdf(path, gravity=GRAVITY, _cache=cache)
    assert cache == {}
    path.write_bytes(ARM.read_bytes())
    result = read_urdf(path, gravity=GRAVITY, _cache=cache)
    assert result.names["joint"] == ("yaw", "slide")


def test_explicit_no_folding_preserves_loader_rejection():
    with pytest.raises(ValueError, match="fixed"):
        read_urdf(
            ASSETS / "fixed_tool_probe.urdf",
            gravity=GRAVITY,
            options={"collapse_fixed_joints": False},
        )
