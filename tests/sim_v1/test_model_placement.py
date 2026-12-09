"""PR02 instance placement and source-address ownership, without a solver."""

from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from phymeo import load_urdf
from phymeo.sim._model import (
    AssetHandle,
    AssetRecord,
    BuilderIdentity,
    Model,
    ModelInstance,
    SourceHandle,
)


def record(**changes):
    values = dict(
        asset={"mass": [1.0, 2.0]},
        source="arm.urdf",
        source_sha256="a" * 64,
        nq=2,
        nv=2,
        drive_q_indices=(0, 1),
        drive_v_indices=(0, 1),
        names={
            "joint": ("yaw", "slide"),
            "authored_joint": ("fixed_mount", "yaw", "slide"),
            "link": ("base", "folded_mount", "tip"),
            "collider": ("base/pad", "tip/pad", "tip/marker"),
            "collider:base": ("pad",),
            "collider:tip": ("pad", "marker"),
            "visual": ("tip/display",),
        },
    )
    values.update(changes)
    return AssetRecord(**values)


def instance(builder, *, world=17, index=0, name="arm", source=None, **changes):
    values = dict(
        handle=AssetHandle(builder, world, index, name),
        record=record() if source is None else source,
        q=[0.0, 0.0],
        qd=[0.0, 0.0],
        kp=[1.0, 1.0],
        kd=[1.0, 1.0],
        effort_limit=[1.0, 1.0],
    )
    values.update(changes)
    return ModelInstance(**values)


def test_existing_positional_constructor_gets_an_independent_identity_placement():
    builder = BuilderIdentity()
    source = record()
    a = ModelInstance(
        AssetHandle(builder, 17, 0, "a"),
        source,
        [0, 0],
        [0, 0],
        [1, 1],
        [1, 1],
        [1, 1],
    )
    b = instance(builder, index=1, name="b", source=source)
    assert a.record is b.record
    np.testing.assert_array_equal(a.base_position, [0, 0, 0])
    np.testing.assert_array_equal(a.base_orientation, [0, 0, 0, 1])
    assert not np.shares_memory(a.base_position, b.base_position)
    assert not np.shares_memory(a.base_orientation, b.base_orientation)
    assert a.root_pose() == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def test_placement_owns_input_arrays_and_exposes_independent_readonly_headers():
    builder = BuilderIdentity()
    position = np.array([1.0, 2.0, 3.0])
    orientation = np.array([0.0, 0.0, 2.0, 2.0])
    row = instance(builder, base_position=position, base_orientation=orientation)
    expected_orientation = np.array([0, 0, 1, 1]) / np.sqrt(2.0)
    position[:] = 99
    orientation[:] = 0
    np.testing.assert_array_equal(row.base_position, [1, 2, 3])
    np.testing.assert_allclose(row.base_orientation, expected_orientation)
    for name in ("base_position", "base_orientation"):
        exposed = getattr(row, name)
        exposed.shape = (1, exposed.size)
        exposed.dtype = np.uint8
        later = getattr(row, name)
        assert later.ndim == 1 and later.dtype == np.float64
        with pytest.raises(ValueError):
            later.flags.writeable = True
        with pytest.raises(FrozenInstanceError):
            setattr(row, name, np.zeros(3))
    np.testing.assert_array_equal(row.base_position, [1, 2, 3])
    np.testing.assert_allclose(row.base_orientation, expected_orientation)


@pytest.mark.parametrize(
    "quaternion",
    [
        [0, 0, 2, 2],
        [0, 0, -2, -2],
        [0, 0, 1e300, 1e300],
        [0, 0, 1e-300, 1e-300],
    ],
)
def test_quaternion_normalization_has_a_canonical_scale_and_sign(quaternion):
    row = instance(BuilderIdentity(), base_orientation=quaternion)
    np.testing.assert_allclose(row.base_orientation, [0, 0, 1 / np.sqrt(2), 1 / np.sqrt(2)])
    half_turn = replace(row, base_orientation=[-2, 0, 0, -0.0])
    np.testing.assert_array_equal(half_turn.base_orientation, [1, 0, 0, 0])
    assert not np.signbit(half_turn.base_orientation).any()


@pytest.mark.parametrize(
    "field,value",
    [
        ("base_position", [1, 2]),
        ("base_position", [0, np.nan, 0]),
        ("base_position", [True, False, False]),
        ("base_position", [0, 0, np.inf]),
        ("base_orientation", [0, 0, 0, 0]),
        ("base_orientation", [0, 0, 1]),
        ("base_orientation", [0, 0, np.inf, 1]),
        ("base_orientation", [False, False, False, True]),
        ("base_orientation", ["0", "0", "0", "1"]),
    ],
)
def test_invalid_placement_is_rejected_during_instance_construction(field, value):
    with pytest.raises(ValueError, match=field):
        instance(BuilderIdentity(), **{field: value})


def test_placement_changes_physical_fingerprint_without_changing_shared_asset():
    builder = BuilderIdentity()
    row = instance(builder)
    initial = Model(builder, (17,), (row,))
    translated = Model(builder, (17,), (replace(row, base_position=[1, 0, 0]),))
    rotated_row = replace(row, base_orientation=[0, 0, 2, 2])
    rotated = Model(builder, (17,), (rotated_row,))
    opposite = Model(builder, (17,), (replace(row, base_orientation=[0, 0, -2, -2]),))
    assert initial.fingerprint != translated.fingerprint
    assert initial.fingerprint != rotated.fingerprint
    assert rotated.fingerprint == opposite.fingerprint
    assert initial.instances[0].record is rotated.instances[0].record
    assert replace(row).record.identity == row.record.identity


@pytest.mark.parametrize("collapse", [False, True])
def test_legacy_root_pose_composes_source_pose_exactly_once_without_mutating_geometry(collapse):
    path = Path(__file__).parents[1] / "reference_newton" / "robot" / "arm.urdf"
    parsed = load_urdf(path, collapse_fixed_joints=collapse)
    source_pose = replace(parsed, root_xyz=(1, 0, 0), root_xyzw=(0, 0, 1, 1))
    source = record(
        asset=source_pose,
        source=str(path),
        source_sha256=sha256(path.read_bytes()).hexdigest(),
        names={"link": (source_pose.root_link, *source_pose.link_names)},
    )
    builder = BuilderIdentity()
    unchanged = instance(builder, source=source)
    placed = instance(
        builder,
        source=source,
        index=1,
        name="placed",
        base_position=[10, 20, 30],
        base_orientation=[0, 0, 2, 2],
    )
    xyz, xyzw = placed.root_pose()
    assert isinstance(xyz, tuple) and isinstance(xyzw, tuple)
    np.testing.assert_allclose(xyz, [10, 21, 30], atol=1e-14)
    np.testing.assert_allclose(xyzw, [0, 0, 1, 0], atol=1e-14)
    np.testing.assert_allclose(unchanged.root_pose()[0], [1, 0, 0])
    np.testing.assert_allclose(unchanged.root_pose()[1], [0, 0, 1 / np.sqrt(2), 1 / np.sqrt(2)])
    assert source.asset.root_xyz == (1, 0, 0)
    assert source.asset.root_xyzw == (0, 0, 1, 1)
    assert source.asset.collisions == parsed.collisions
    assert placed.root_pose() == (xyz, xyzw)


def test_instance_lookup_resolves_registered_handles_and_reports_name_ambiguity():
    builder = BuilderIdentity()
    source = record()
    left = instance(builder, name="left", source=source)
    first = instance(builder, index=1, name="same", source=source)
    second = instance(builder, world=29, name="same", source=source)
    model = Model(builder, (29, 17), (left, first, second))
    assert model.instance(left.handle) is left
    assert model.find_instance("left") is left.handle
    assert model.find_instance("same", world=17) is first.handle
    assert model.find_instance("same", world=29) is second.handle
    with pytest.raises(ValueError, match="ambiguous.*specify world"):
        model.find_instance("same")
    with pytest.raises(KeyError, match="unknown instance"):
        model.find_instance("missing")
    with pytest.raises(KeyError, match="unknown instance"):
        model.find_instance("left", world=29)
    with pytest.raises(ValueError, match="unknown world"):
        model.find_instance("left", world=0)


def test_source_addresses_are_exact_immutable_and_scoped_by_instance():
    builder = BuilderIdentity()
    source = record()
    a = instance(builder, source=source, name="a")
    b = instance(builder, source=source, name="b", index=1)
    model = Model(builder, (17,), (a, b))
    root = model.lookup(a.handle, "link", "base")
    folded = model.lookup(a.handle, "link", "folded_mount")
    assert isinstance(root, SourceHandle)
    assert root.asset is a.handle and root.world_key == 17
    assert (root.kind, root.source_name, root.local_index) == ("link", "base", 0)
    assert folded.local_index == 1
    assert model.lookup(a.handle, "authored_joint", "fixed_mount").local_index == 0
    assert model.lookup(a.handle, "joint", "yaw").local_index == 0
    assert model.lookup(a.handle, "collider", "tip/pad").local_index == 1
    assert model.lookup(a.handle, "collider:tip", "pad").local_index == 0
    assert model.lookup(a.handle, "collider:tip", "marker").local_index == 1
    assert model.lookup(a.handle, "visual", "tip/display").local_index == 0
    assert root is model.lookup(a.handle, "link", "base")
    assert root != model.lookup(b.handle, "link", "base")
    with pytest.raises(FrozenInstanceError):
        root.local_index = 7
    with pytest.raises(FrozenInstanceError):
        root.asset = b.handle
    for kind, name in (
        ("joint", "fixed_mount"),
        ("collider", "pad"),
        ("collider", "tip/display"),
        ("link", "Base"),
        ("body", "base"),
    ):
        with pytest.raises(KeyError):
            model.lookup(a.handle, kind, name)


def test_foreign_reconstructed_cross_world_and_unregistered_handles_are_rejected():
    builder = BuilderIdentity()
    row = instance(builder)
    model = Model(builder, (17,), (row,))
    invalid = (
        instance(BuilderIdentity()).handle,
        AssetHandle(builder, 17, 0, "arm"),
        AssetHandle(builder, 29, 0, "arm"),
        AssetHandle(builder, 17, 1, "other"),
    )
    for handle in invalid:
        with pytest.raises(ValueError, match="foreign or unregistered"):
            model.instance(handle)
        with pytest.raises(ValueError, match="foreign or unregistered"):
            model.lookup(handle, "link", "base")
    for invalid_type in (None, "arm", 0):
        with pytest.raises(TypeError, match="AssetHandle"):
            model.instance(invalid_type)
    assert model.instance(row.handle) is row


def test_cpu_model_metadata_and_build_key_are_readonly_and_independent_of_runtime_identity():
    a, b = BuilderIdentity(), BuilderIdentity()
    model_a = Model(a, (17,), (instance(a),))
    model_b = Model(b, (17,), (instance(b),))
    assert model_a.device == "cpu" and model_a.precision == "float64"
    assert model_a.gravity == (0, 0, -9.81)
    assert model_a.model_id != model_b.model_id
    assert model_a.physical_fingerprint == model_a.fingerprint == model_b.physical_fingerprint
    assert model_a.build_key == model_b.build_key
    assert model_a.build_key != model_a.physical_fingerprint
    for field, value in (
        ("device", "cuda"),
        ("precision", "float32"),
        ("gravity", (0, 0, 0)),
        ("build_key", "rewritten"),
    ):
        with pytest.raises(FrozenInstanceError):
            setattr(model_a, field, value)


def test_empty_models_keep_gravity_in_the_physical_and_build_identity():
    builder = BuilderIdentity()
    gravity = np.array([0.0, -3.0, 0.0])
    empty = Model(builder, (17,), (), gravity=gravity)
    default = Model(builder, (17,), ())
    gravity[:] = 99
    assert empty.gravity == (0, -3, 0)
    assert default.gravity == (0, 0, -9.81)
    assert empty.physical_fingerprint != default.physical_fingerprint
    assert empty.build_key != default.build_key
    assert empty.device == "cpu" and empty.precision == "float64"
    with pytest.raises(KeyError):
        empty.find_instance("arm")


def test_model_gravity_infers_or_validates_every_record_without_silently_overriding_assets():
    builder = BuilderIdentity()
    source = record(gravity=(0, -3, 0))
    a = instance(builder, source=source)
    b = instance(builder, source=source, index=1, name="other")
    assert Model(builder, (17,), (a, b)).gravity == (0, -3, 0)
    assert Model(builder, (17,), (a, b), gravity=(0, -3, 0)).gravity == (0, -3, 0)
    with pytest.raises(ValueError, match="gravity must match"):
        Model(builder, (17,), (a,), gravity=(0, 0, -9.81))
    other_gravity = replace(b, record=record(gravity=(0, 0, 0)))
    with pytest.raises(ValueError, match="gravity must match"):
        Model(builder, (17,), (a, other_gravity))
    for invalid in ([0, 0], [0, np.nan, 0], [True, False, False]):
        with pytest.raises(ValueError, match="gravity"):
            Model(builder, (17,), (), gravity=invalid)
