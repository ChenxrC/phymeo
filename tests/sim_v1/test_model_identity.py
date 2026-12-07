"""PR01 ownership and layout contracts, without compiling or stepping a solver."""

import hashlib
import json
from dataclasses import FrozenInstanceError, dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from phymeo import load_urdf
from phymeo.sim import AssetHandle, AssetRecord, BuilderIdentity, Model, ModelInstance


def record(**changes):
    values = dict(
        asset={"mass": np.array([2.0]), "geometry": {"radius": 0.1}},
        source="arm.urdf",
        source_sha256="a" * 64,
        nq=2,
        nv=2,
        drive_q_indices=(1,),
        drive_v_indices=(1,),
        dependencies=(("meshes/link.obj", "b" * 64),),
        names={"joint": ("passive", "motor")},
    )
    values.update(changes)
    return AssetRecord(**values)


def instance(builder, *, world=17, index=0, name="arm", asset_record=None, **changes):
    asset_record = record() if asset_record is None else asset_record
    values = dict(
        handle=AssetHandle(builder, world, index, name),
        record=asset_record,
        q=np.arange(asset_record.nq, dtype=np.float64),
        qd=np.arange(asset_record.nv, dtype=np.float64),
        kp=np.full(asset_record.nd, 10.0),
        kd=np.full(asset_record.nd, 1.0),
        effort_limit=np.full(asset_record.nd, 12.0),
    )
    values.update(changes)
    return ModelInstance(**values)


@pytest.fixture
def pr00_record():
    here = Path(__file__).resolve().parent
    spec = json.loads((here / "pr00" / "inputs.json").read_text(encoding="utf-8"))
    path = here.parents[1] / spec["asset"]["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["asset"]["sha256"]
    parsed = load_urdf(path, gravity=spec["gravity_m_s2"])
    return AssetRecord(
        asset=parsed,
        source=spec["asset"]["path"],
        source_sha256=spec["asset"]["sha256"],
        nq=2,
        nv=2,
        drive_q_indices=(1,),
        drive_v_indices=(1,),
        gravity=spec["gravity_m_s2"],
        names={"joint": parsed.joint_names},
    )


@dataclass(frozen=True)
class ParsedAsset:
    mass: np.ndarray
    metadata: dict


def test_asset_owns_nested_physical_data_options_names_and_dependencies():
    mass = np.array([2.0])
    metadata = {"mesh_scale": [1.0, 2.0, 3.0]}
    option_values = np.array([1.0, 2.0])
    options = {"fold": {"enabled": True}, "values": option_values}
    names = {"joint": ["passive", "motor"]}
    dependencies = [["meshes/link.obj", "b" * 64]]
    original = ParsedAsset(mass, metadata)
    owned = record(asset=original, options=options, names=names, dependencies=dependencies)
    identity = owned.identity

    mass[0] = 90.0
    metadata["mesh_scale"][0] = 90.0
    option_values[0] = 90.0
    options["fold"]["enabled"] = False
    names["joint"][1] = "replaced"
    dependencies[0][1] = "c" * 64

    assert owned.asset is not original
    np.testing.assert_array_equal(owned.asset.mass, [2.0])
    assert owned.asset.metadata["mesh_scale"] == (1.0, 2.0, 3.0)
    np.testing.assert_array_equal(owned.options["values"], [1.0, 2.0])
    assert owned.options["fold"]["enabled"] is True
    assert owned.names["joint"] == ("passive", "motor")
    assert owned.dependencies == (("meshes/link.obj", "b" * 64),)
    assert owned.identity == identity
    with pytest.raises(ValueError):
        owned.asset.mass.flags.writeable = True
    with pytest.raises(TypeError):
        owned.asset.metadata["mesh_scale"] = ()
    with pytest.raises(TypeError):
        owned.options["fold"]["enabled"] = False
    with pytest.raises(FrozenInstanceError):
        owned.asset.mass = np.array([3.0])


def test_dependency_identity_is_path_normalized_sorted_and_owned():
    a = record(
        source="./arm.urdf",
        source_sha256="A" * 64,
        dependencies=[("meshes\\sub\\..\\link.obj", "B" * 64), ("mesh2.obj", "c" * 64)],
        options={"selections": [1, 2], "fold": True},
        names={"joint": ["passive", "motor"]},
    )
    b = record(
        dependencies=[("mesh2.obj", "c" * 64), ("meshes/link.obj", "b" * 64)],
        options={"fold": True, "selections": (1, 2)},
    )
    assert a.source == b.source == "arm.urdf"
    assert a.identity == b.identity
    assert a.dependencies == (("mesh2.obj", "c" * 64), ("meshes/link.obj", "b" * 64))


@pytest.mark.parametrize(
    "changes",
    [
        {"asset": {"mass": np.array([3.0]), "geometry": {"radius": 0.1}}},
        {"source_sha256": "c" * 64},
        {"dependencies": (("meshes/link.obj", "c" * 64),)},
        {"gravity": (0.0, -9.81, 0.0)},
        {"units": "millimeters"},
        {"coordinates": "right-handed-y-up"},
        {"options": {"collapse_fixed_joints": True}},
        {"names": {"joint": ("passive", "other")}},
        {"nq": 3},
        {"nv": 3},
        {"drive_q_indices": (0,)},
        {"drive_v_indices": (0,)},
    ],
)
def test_asset_identity_covers_physical_inputs_and_interpretation(changes):
    assert record(**changes).identity != record().identity


def test_original_name_lookup_is_local_and_read_only():
    asset = record()
    assert asset.name_to_index["joint"]["motor"] == 1
    with pytest.raises(KeyError):
        _ = asset.name_to_index["joint"]["unknown"]
    with pytest.raises(TypeError):
        asset.name_to_index["joint"]["motor"] = 0
    with pytest.raises(ValueError, match="duplicate local name"):
        record(names={"joint": ("same", "same")})


@pytest.mark.parametrize("bad", [object(), {"bad": object()}, np.array([object()], dtype=object)])
def test_opaque_physical_data_never_falls_back_to_repr_or_object_identity(bad):
    with pytest.raises(TypeError):
        record(asset=bad)


def test_mutable_dataclass_and_opaque_derived_data_are_rejected():
    @dataclass
    class MutableAsset:
        mass: float

    with pytest.raises(TypeError, match="frozen dataclasses"):
        record(asset=MutableAsset(1.0))
    opaque = ParsedAsset(np.array([2.0]), {})
    object.__setattr__(opaque, "external_physics", object())
    with pytest.raises(TypeError, match="unsupported configuration type"):
        record(asset=opaque)


def test_supported_derived_data_is_owned_preserved_and_part_of_identity():
    source = ParsedAsset(np.array([2.0]), {})
    derived = np.array([[1.0, 2.0], [3.0, 4.0]])
    object.__setattr__(source, "projection", derived)
    saved = record(asset=source)
    identity = saved.identity
    derived[0, 0] = 10.0

    assert type(saved.asset) is ParsedAsset
    np.testing.assert_array_equal(saved.asset.projection, [[1.0, 2.0], [3.0, 4.0]])
    assert saved.identity == identity
    assert record(asset=source).identity != identity
    without_derived = ParsedAsset(np.array([2.0]), {})
    assert record(asset=without_derived).identity != identity


@pytest.mark.parametrize("parser_options", [{}, {"collapse_fixed_joints": True}])
def test_pr00_urdf_parsed_asset_freezes_without_a_solver(parser_options):
    here = Path(__file__).resolve().parent
    spec = json.loads((here / "pr00" / "inputs.json").read_text(encoding="utf-8"))
    path = here.parents[1] / spec["asset"]["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["asset"]["sha256"]
    parsed = load_urdf(path, gravity=spec["gravity_m_s2"], **parser_options)
    original_mass = parsed.model.mass.copy()
    owned = AssetRecord(
        asset=parsed,
        source=spec["asset"]["path"],
        source_sha256=spec["asset"]["sha256"],
        nq=parsed.model.dof_count,
        nv=parsed.model.dof_count,
        drive_q_indices=(0, 1),
        drive_v_indices=(0, 1),
        gravity=spec["gravity_m_s2"],
        options=parser_options,
        dependencies=spec["asset"]["external_files"],
        names={"joint": parsed.joint_names, "link": (parsed.root_link, *parsed.link_names)},
    )
    builder = BuilderIdentity()
    row = ModelInstance(
        AssetHandle(builder, spec["world"], 0, parsed.name),
        owned,
        q=spec["q0"],
        qd=spec["v0"],
        kp=spec["kp"],
        kd=spec["kd"],
        effort_limit=spec["effort_limit"],
    )
    model = Model(builder, (spec["world"],), (row,))

    assert type(owned.asset) is type(parsed)
    assert owned.asset.joint_names == ("yaw", "slide")
    assert owned.asset.model.dof_count == 2
    assert owned.asset.collision_model == parsed.collision_model
    assert owned.asset.collisions == parsed.collisions
    assert owned.asset.collisions[0].shape.rigid
    assert owned.name_to_index["joint"] == {"yaw": 0, "slide": 1}
    assert (model.nq, model.nv, model.nd) == (2, 2, 2)
    assert model.world_slot(17) == 0
    np.testing.assert_array_equal(model.initial_q, spec["q0"])
    np.testing.assert_array_equal(model.initial_target_q, spec["target_q"])
    np.testing.assert_array_equal(model.drive_effort_limit, spec["effort_limit"])
    assert model.drive_position_lower == tuple(parsed.lower)
    assert model.drive_position_upper == tuple(parsed.upper)
    assert model.drive_velocity_limit == tuple(parsed.velocity_limit)
    if parser_options:
        assert set(owned.asset.sites) == {"base", "boom", "tool"}
    identity = owned.identity
    parsed.model.mass.shape = (1, 2)
    parsed.model.mass.dtype = np.uint8
    np.testing.assert_array_equal(owned.asset.model.mass, original_mass)
    assert owned.identity == identity


def _change_public_array_metadata(read):
    expected = read().copy()
    exposed = read()
    assert exposed is not read()
    reshaped = exposed.reshape(1, -1)
    reshaped.dtype = np.uint8
    exposed.shape = (1, exposed.size)
    exposed.dtype = np.uint8
    # Even the base reachable through reshape is only another caller-owned header.
    if isinstance(reshaped.base, np.ndarray):
        reshaped.base.shape = (reshaped.base.size,)
        reshaped.base.dtype = np.uint8
    later = read()
    assert later.shape == expected.shape
    assert later.dtype == expected.dtype
    assert not later.flags.writeable
    np.testing.assert_array_equal(later, expected)


def test_array_shape_dtype_and_reshape_metadata_cannot_change_record_or_model():
    builder = BuilderIdentity()
    physical = ParsedAsset(np.array([2.0, 3.0]), {"basis": np.eye(2)})
    object.__setattr__(physical, "projection", np.eye(2))
    owned = record(asset=physical, options={"weights": np.array([1.0, 2.0])})
    row = instance(builder, asset_record=owned)
    model = Model(builder, (17,), (row,))
    identities = owned.identity, model.fingerprint
    readers = [
        lambda: owned.asset.mass,
        lambda: owned.asset.metadata["basis"],
        lambda: owned.asset.projection,
        lambda: owned.options["weights"],
    ]
    readers.extend(
        lambda name=name: getattr(row, name) for name in ("q", "qd", "kp", "kd", "effort_limit")
    )
    readers.extend(
        lambda name=name: getattr(model, name)
        for name in ("initial_q", "initial_qd", "initial_target_q", "drive_effort_limit")
    )
    for read in readers:
        _change_public_array_metadata(read)
    assert (owned.identity, model.fingerprint) == identities
    assert Model(builder, (17,), (row,)).fingerprint == model.fingerprint
    assert replace(owned).identity == owned.identity


def test_drive_ranges_project_explicit_q_and_v_maps_and_pack_in_world_order(pr00_record):
    builder = BuilderIdentity()
    # Explicit maps can differ; do not infer the velocity/effort map from Q.
    source = replace(pr00_record, drive_v_indices=(0,))
    declared = instance(
        builder, asset_record=source, q=[0.0, 0.2], qd=[2.0, 0.0], effort_limit=[10.0]
    )
    unknown = instance(builder, world=99, effort_limit=[100.0])
    model = Model(builder, (99, 17), (declared, unknown))

    assert model.drive_position_lower == (None, -0.1)
    assert model.drive_position_upper == (None, 0.25)
    assert model.drive_velocity_limit == (None, 3.0)
    np.testing.assert_array_equal(model.drive_effort_limit, [100.0, 10.0])
    np.testing.assert_array_equal(model.initial_target_q, [1.0, 0.2])
    assert model.drive_position_upper[model.drive_slice(declared.handle)] == (0.25,)
    with pytest.raises(FrozenInstanceError):
        model.drive_position_upper = (None, None)


def test_generic_asset_fields_do_not_invent_a_physical_limit_contract():
    builder = BuilderIdentity()
    generic = record(
        asset={
            "lower": [-1.0, -1.0],
            "upper": [1.0, 1.0],
            "velocity_limit": [0.1, 0.1],
            "effort_limit": [0.1, 0.1],
        }
    )
    row = instance(builder, asset_record=generic, q=[100.0, 100.0], effort_limit=[100.0])
    model = Model(builder, (17,), (row,))
    assert model.drive_position_lower == model.drive_position_upper == (None,)
    assert model.drive_velocity_limit == (None,)
    np.testing.assert_array_equal(model.drive_effort_limit, [100.0])


def test_undeclared_robot_velocity_and_effort_limits_remain_undeclared(pr00_record):
    builder = BuilderIdentity()
    asset = replace(pr00_record.asset, velocity_limit=(None, None), effort_limit=(None, None))
    source = replace(pr00_record, asset=asset)
    row = instance(
        builder, asset_record=source, q=[0.0, 0.2], qd=[0.0, 100.0], effort_limit=[100.0]
    )
    model = Model(builder, (17,), (row,))
    assert model.drive_velocity_limit == (None,)
    assert model.drive_position_lower == (-0.1,)
    np.testing.assert_array_equal(model.drive_effort_limit, [100.0])


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"effort_limit": [8.1]}, "configured effort_limit"),
        ({"q": [0.0, 0.26]}, "initial driven position"),
        ({"q": [0.0, -0.11]}, "initial driven position"),
        ({"qd": [0.0, 1.01]}, "initial driven velocity"),
        ({"qd": [0.0, -1.01]}, "initial driven velocity"),
    ],
)
def test_model_rejects_declared_drive_limit_violations(pr00_record, changes, message):
    builder = BuilderIdentity()
    values = dict(q=[0.0, 0.0], qd=[0.0, 0.0], effort_limit=[8.0])
    values.update(changes)
    row = instance(builder, asset_record=pr00_record, **values)
    with pytest.raises(ValueError, match=message):
        Model(builder, (17,), (row,))


@pytest.mark.parametrize(
    "changes",
    [
        {"lower": (0.0, 0.3)},
        {"velocity_limit": (3.0, -1.0)},
        {"effort_limit": (12.0, -1.0)},
        {"velocity_limit": (3.0,)},
    ],
)
def test_model_rejects_malformed_declared_robot_ranges(pr00_record, changes):
    builder = BuilderIdentity()
    source = replace(pr00_record, asset=replace(pr00_record.asset, **changes))
    row = instance(builder, asset_record=source, q=[0.0, 0.0], qd=[0.0, 0.0], effort_limit=[8.0])
    with pytest.raises(ValueError, match="RobotAsset"):
        Model(builder, (17,), (row,))


def test_model_rejects_robot_layout_that_disagrees_with_its_physical_coordinates(pr00_record):
    builder = BuilderIdentity()
    source = replace(pr00_record, nq=3)
    row = instance(
        builder, asset_record=source, q=[0.0, 0.0, 0.0], qd=[0.0, 0.0], effort_limit=[8.0]
    )
    with pytest.raises(ValueError, match="Q/V dimensions"):
        Model(builder, (17,), (row,))


def test_sparse_world_layout_preserves_empty_slots_and_terminal_offsets():
    builder = BuilderIdentity()
    worlds = tuple(range(2000, 1000, -1))
    used_slots = (0, 250, 999)
    rows = tuple(instance(builder, world=worlds[i]) for i in used_slots)
    model = Model(builder, worlds, tuple(reversed(rows)))
    sizes = np.zeros(len(worlds), dtype=int)
    sizes[list(used_slots)] = 1
    expected = np.concatenate(([0], np.cumsum(sizes)))
    assert model.world_drive_starts == tuple(expected)
    assert model.world_q_starts == model.world_v_starts == tuple(2 * expected)
    for i, row in enumerate(rows):
        assert model.drive_slice(row.handle) == slice(i, i + 1)


@pytest.mark.parametrize(
    "changes",
    [
        {"source_sha256": "arm.sha256"},
        {"dependencies": (("mesh.obj", "invalid"),)},
        {"dependencies": (("a/../mesh.obj", "b" * 64), ("mesh.obj", "b" * 64))},
        {"source": "https://example.invalid/arm.urdf"},
        {"source": "."},
        {"asset": {"mass": np.array([np.nan])}},
        {"gravity": (0.0, 0.0, np.inf)},
        {"options": {"opaque": object()}},
    ],
)
def test_invalid_or_ambiguous_asset_identity_is_rejected(changes):
    with pytest.raises((TypeError, ValueError)):
        record(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"nq": True},
        {"nv": np.bool_(False)},
        {"nq": 2.0},
        {"nv": -1},
        {"drive_q_indices": (True,)},
        {"drive_v_indices": (1.0,)},
        {"drive_q_indices": (2,)},
        {"drive_v_indices": (-1,)},
        {"drive_q_indices": (0, 0), "drive_v_indices": (0, 1)},
        {"drive_q_indices": (), "drive_v_indices": (1,)},
    ],
)
def test_coordinate_and_drive_dimensions_validate_without_bool_aliases(changes):
    with pytest.raises(ValueError):
        record(**changes)


@pytest.mark.parametrize(
    "key, value", [("world", True), ("index", np.bool_(True)), ("world", 17.0), ("index", -1)]
)
def test_handle_indices_are_exact_integer_keys(key, value):
    values = dict(builder_id=BuilderIdentity(), world=17, index=0, name="arm")
    values[key] = value
    with pytest.raises(ValueError):
        AssetHandle(**values)


def test_builder_registration_and_world_scope_are_independent():
    builder = BuilderIdentity()
    a = instance(builder)
    b = instance(builder, world=99)
    model = Model(builder, (17, 99), (b, a))
    assert model.world_keys == (17, 99)
    assert model.world_slot(np.int64(17)) == 0
    assert model.world_slot(99) == 1
    assert model.drive_slice(a.handle) == slice(0, 1)
    assert model.drive_slice(b.handle) == slice(1, 2)
    assert a.record.identity == b.record.identity
    assert a.handle != b.handle

    foreign = AssetHandle(BuilderIdentity(), 17, 0, "arm")
    reconstructed = AssetHandle(builder, 17, 0, "arm")
    absent = AssetHandle(builder, 17, 1, "missing")
    for handle in (foreign, reconstructed, absent):
        for accessor in (model.q_slice, model.v_slice, model.drive_slice):
            with pytest.raises(ValueError, match="foreign or unregistered"):
                accessor(handle)
    with pytest.raises(TypeError, match="AssetHandle"):
        model.drive_slice(0)
    for world in (True, np.bool_(True), 17.0, -1, 0):
        with pytest.raises(ValueError):
            model.world_slot(world)


def test_unknown_world_foreign_builder_and_duplicate_instances_reject():
    builder = BuilderIdentity()
    first = instance(builder)
    for other in (instance(builder, index=1), instance(builder, name="other"), first):
        with pytest.raises(ValueError, match="duplicate"):
            Model(builder, (17,), (first, other))
    for other in (instance(BuilderIdentity()), instance(builder, world=99)):
        with pytest.raises(ValueError, match="another builder or unknown world"):
            Model(builder, (17,), (other,))
    for worlds in ((), (17, 17), (True,), (17.0,)):
        with pytest.raises(ValueError):
            Model(builder, worlds, ())


def test_duplicate_assets_are_distinct_instances_with_independent_initial_data():
    builder = BuilderIdentity()
    shared = record()
    a = instance(builder, asset_record=shared, q=[1.0, 2.0])
    b = instance(builder, index=1, name="second", asset_record=shared, q=[3.0, 4.0])
    model = Model(builder, (17,), (b, a))
    assert model.instances == (a, b)
    np.testing.assert_array_equal(model.initial_q[model.q_slice(a.handle)], [1.0, 2.0])
    np.testing.assert_array_equal(model.initial_q[model.q_slice(b.handle)], [3.0, 4.0])
    assert not np.shares_memory(a.q, b.q)
    assert model.drive_slice(a.handle) != model.drive_slice(b.handle)


def test_q_v_and_drive_layouts_do_not_infer_one_dimension_from_another():
    builder = BuilderIdentity()
    floating_layout = record(nq=8, nv=7, drive_q_indices=(7,), drive_v_indices=(6,))
    passive_layout = record(nq=2, nv=2, drive_q_indices=(1,), drive_v_indices=(1,))
    a = instance(builder, asset_record=floating_layout)
    b = instance(builder, world=99, asset_record=passive_layout, q=[20.0, 21.0])
    model = Model(builder, (17, 44, 99), (b, a))

    assert (model.nq, model.nv, model.nd) == (10, 9, 2)
    assert model.world_q_starts == (0, 8, 8, 10)
    assert model.world_v_starts == (0, 7, 7, 9)
    assert model.world_drive_starts == (0, 1, 1, 2)
    assert model.q_slice(b.handle) == slice(8, 10)
    assert model.v_slice(b.handle) == slice(7, 9)
    assert model.drive_slice(b.handle) == slice(1, 2)
    np.testing.assert_array_equal(model.initial_target_q, [7.0, 21.0])
    np.testing.assert_array_equal(model.initial_qd, [0, 1, 2, 3, 4, 5, 6, 0, 1])


def test_model_and_instance_snapshots_are_read_only_and_own_inputs():
    builder = BuilderIdentity()
    q, qd, kp = np.array([4.0, 5.0]), np.array([6.0, 7.0]), np.array([8.0])
    row = instance(builder, q=q, qd=qd, kp=kp)
    instances, worlds = [row], [17]
    model = Model(builder, worlds, instances)
    saved_identity = model.fingerprint
    q[:] = 90.0
    qd[:] = 90.0
    kp[:] = 90.0
    instances.clear()
    worlds[0] = 99

    assert model.instances == (row,)
    assert model.world_keys == (17,)
    assert model.fingerprint == saved_identity
    np.testing.assert_array_equal(model.initial_q, [4.0, 5.0])
    np.testing.assert_array_equal(model.initial_qd, [6.0, 7.0])
    np.testing.assert_array_equal(model.initial_target_q, [5.0])
    np.testing.assert_array_equal(row.kp, [8.0])
    for array in (
        row.q,
        row.qd,
        row.kp,
        row.kd,
        row.effort_limit,
        model.initial_q,
        model.initial_qd,
        model.initial_target_q,
    ):
        assert array.dtype == np.float64
        assert array.ndim == 1
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.flags.writeable = True
    with pytest.raises(FrozenInstanceError):
        model.nq = 100
    with pytest.raises(FrozenInstanceError):
        row.q = np.zeros(2)


def test_model_content_identity_excludes_owner_tokens_but_includes_initial_configuration():
    builder_a, builder_b = BuilderIdentity(), BuilderIdentity()
    a, b = instance(builder_a), instance(builder_b)
    model_a, model_b = Model(builder_a, (17,), (a,)), Model(builder_b, (17,), (b,))
    assert builder_a.token != builder_b.token
    assert model_a.model_id != model_b.model_id
    assert model_a.fingerprint == model_b.fingerprint
    for changes in (
        {"q": [1.0, 2.0]},
        {"qd": [2.0, 3.0]},
        {"kp": [20.0]},
        {"kd": [2.0]},
        {"effort_limit": [6.0]},
        {"record": record(gravity=(0, 0, 0))},
    ):
        changed = replace(a, **changes)
        assert Model(builder_a, (17,), (changed,)).fingerprint != model_a.fingerprint


def test_zero_drive_and_empty_world_layouts_are_valid():
    builder = BuilderIdentity()
    row = instance(builder, asset_record=record(drive_q_indices=(), drive_v_indices=()))
    model = Model(builder, (17,), (row,))
    assert (model.nq, model.nv, model.nd) == (2, 2, 0)
    assert model.drive_slice(row.handle) == slice(0, 0)
    assert model.initial_target_q.shape == (0,)
    assert model.drive_effort_limit.shape == (0,)
    assert model.drive_position_lower == model.drive_position_upper == ()
    assert model.drive_velocity_limit == ()
    empty = Model(builder, (17, 99), ())
    assert (empty.nq, empty.nv, empty.nd) == (0, 0, 0)
    assert empty.world_q_starts == empty.world_v_starts == empty.world_drive_starts == (0, 0, 0)


@pytest.mark.parametrize(
    "changes",
    [
        {"q": [[0.0, 1.0]]},
        {"q": [0.0]},
        {"qd": [0.0]},
        {"q": [True, False]},
        {"qd": [0.0, np.inf]},
        {"kp": [-1.0]},
        {"kd": [np.nan]},
        {"effort_limit": [-1.0]},
        {"kp": [10.0, 10.0]},
        {"effort_limit": [np.inf]},
    ],
)
def test_initial_coordinates_and_drive_parameters_are_validated(changes):
    with pytest.raises(ValueError):
        instance(BuilderIdentity(), **changes)
