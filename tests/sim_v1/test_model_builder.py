"""PR02 public scene construction, atomic edits and three independent layouts."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from phymeo import sim

ARM = Path(__file__).resolve().parents[1] / "reference_newton/robot/arm.urdf"


def test_replicated_assets_are_snapshots_with_new_handles(tmp_path):
    path = tmp_path / "arm.xml"
    path.write_bytes(ARM.with_name("arm.mjcf.xml").read_bytes())
    template = sim.ModelBuilder()
    arm = template.add_mjcf(path, name="arm")
    template.set_initial_state(arm, q=(.1, .02), qd=(0., 0.))
    target = sim.ModelBuilder(default_ground=True)
    assert target.replicate(template, copy_count=2) == (0, 1)
    assert target.replicate(template, copy_count=1) == (2,)
    template.set_initial_state(arm, q=(0., 0.), qd=(0., 0.))
    path.unlink()
    model = target.finalize()
    for key in model.world_keys:
        copy = model.find_instance("arm", world=key)
        assert copy.builder_id is not arm.builder_id
        assert model.find_instance("ground", world=key).world == key
        np.testing.assert_array_equal(model.initial_q[model.q_slice(copy)], [.1, .02])
    assert len({id(model.instance(model.find_instance("arm", world=k)).record)
                for k in model.world_keys}) == 1
    with pytest.raises(ValueError, match="single-world"):
        template.replicate(target, copy_count=1)
    for bad in (True, -1, 0, 2.5):
        with pytest.raises(ValueError, match="copy_count"):
            target.replicate(template, copy_count=bad)
    assert target.world_keys == (0, 1, 2)


def test_replicated_particles_keep_world_local_edges_and_floor():
    source = sim.ModelBuilder()
    first = source.add_particle((0, 0, 1), inverse_mass=0)
    second = source.add_particle((0, 0, 2), inverse_mass=1)
    source.add_distance_constraint(first, second, rest_length=1.)
    source.add_ground_plane(height=.25)
    target = sim.ModelBuilder(world_key=10)
    target.add_particle((0, 0, 3), inverse_mass=1)
    assert target.replicate(source, copy_count=2) == (11, 12)
    layout = target.finalize().particles
    assert layout.world_indices == ((0,), (1, 2), (3, 4))
    assert layout.ground_heights == (None, .25, .25)
    np.testing.assert_array_equal(layout.constraints.indices, [[1, 2], [3, 4]])


def test_replicated_compiler_settings_and_authored_articulation(tmp_path):
    path = tmp_path / "arm.xml"
    path.write_bytes(ARM.with_name("arm.mjcf.xml").read_bytes())
    template = sim.ModelBuilder(world_key=42)
    template.add_mjcf(path, name="arm", articulation=sim.ArticulationOptions())
    template.configure_multibody(world_gravity=[[0., -1., 0.]], timestep=.002)
    target = sim.ModelBuilder()
    target.replicate(template, copy_count=2)
    target.replicate(template, copy_count=1)
    path.unlink()
    template.configure_multibody(timestep=.003)
    with pytest.raises(ValueError, match="conflicting.*timestep"):
        target.replicate(template, copy_count=1)
    model = target.finalize()
    assert model.world_keys == (0, 1, 2)
    compilation = model.multibody_template.compilation
    assert compilation.timestep == .002
    np.testing.assert_array_equal(compilation.world_gravity, [[0., -1., 0.]] * 3)
    assert model.joint_descriptions()["arm"].joint_names == ("yaw", "slide")


def test_world_keys_own_names_and_stable_handles_in_declaration_order():
    keys = [91, 5, 17]
    builder = sim.ModelBuilder(world_keys=keys)
    keys.reverse()
    box = builder.add_body(name="work", world=17, motion="static")
    builder.add_shape(box, sim.Box(half_extents=(1, 1, 1)), name="surface")
    right = builder.add_urdf(ARM, world=5, name="work", actuated_joints=["slide"])
    with pytest.raises(ValueError, match="unknown world"):
        builder.add_body(name="work", world=8)
    left = builder.add_urdf(ARM, name="work")
    with pytest.raises(ValueError, match="duplicate"):
        builder.add_body(name="work", world=17)
    another = builder.add_urdf(ARM, world=5)
    model = builder.finalize()
    assert model.world_keys == builder.world_keys == (91, 5, 17)
    assert builder.world_key == left.world == 91
    assert (left.index, right.index, box.index, another.index) == (0, 0, 0, 1)
    with pytest.raises(ValueError, match="ambiguous"):
        model.find_instance("work")
    assert [model.find_instance("work", world=k) for k in model.world_keys] == [left, right, box]
    assert model.drive_slice(left) == slice(0, 2)
    assert model.drive_slice(right) == slice(2, 3)


@pytest.mark.parametrize("options", [
    {"world_key": 1, "world_keys": [1]}, {"world_keys": []}, {"world_keys": [1, 1]},
    {"world_keys": [-1]}, {"world_keys": [True]}, {"world_keys": {1, 2}}, {"world_key": None},
])
def test_invalid_world_declaration_is_rejected(options):
    with pytest.raises((TypeError, ValueError), match="world"):
        sim.ModelBuilder(**options)


def test_registration_failures_leave_next_id_and_name_available(tmp_path):
    builder = sim.ModelBuilder(world_key=17)
    with pytest.raises((OSError, ValueError)):
        builder.add_urdf(tmp_path / "missing.urdf", name="left")
    for options, message in [
        ({"world": 0}, "world"),
        ({"base_orientation": [0] * 4}, "orientation"),
        ({"actuated_joints": ["slide", "typo"]}, "unknown active joint"),
        ({"actuated_joints": ["slide", "slide"]}, "duplicate"),
    ]:
        with pytest.raises(ValueError, match=message):
            builder.add_urdf(ARM, name="left", **options)
    left = builder.add_urdf(ARM, name="left", base_position=(-1, 0, 0))
    with pytest.raises(ValueError, match="duplicate"):
        builder.add_urdf(ARM, name="left")
    right = builder.add_urdf(ARM, name="right", base_position=(1, 0, 0))
    model = builder.finalize()
    assert (left.index, right.index) == (0, 1)
    assert model.world_slot(17) == 0
    assert model.instance(left).record is model.instance(right).record
    assert model.find_instance("left", world=17) is left
    assert model.lookup(right, "joint", "yaw").local_index == 0
    np.testing.assert_array_equal(model.instance(right).base_position, [1, 0, 0])
    control = model.control()
    control.set_joint_targets(right, q=[0.2, 0.1])
    np.testing.assert_array_equal(control.freeze().target_q, [0, 0, 0.2, 0.1])


def test_underactuation_passive_bounds_and_atomic_edits():
    builder = sim.ModelBuilder()
    handle = builder.add_urdf(ARM, actuated_joints=["slide"])
    q = np.array([0.2, 0.1])
    gains = np.array([11.0])
    builder.set_initial_state(handle, q=q, qd=[0.0, 0.25])
    builder.set_drive(handle, kp=gains, kd=2.0, effort_limit=7)
    frozen = builder.finalize(precompile=None)
    q[0] = 90
    gains[0] = 90
    for q0, v0 in [
        ([0.1], [0, 0]),
        ([2.5, 0], [0, 0]),
        ([0, 0], [4, 0]),
        ([0, np.nan], [0, 0]),
        ([0, 0], [0]),
    ]:
        with pytest.raises(ValueError):
            builder.set_initial_state(handle, q=q0, qd=v0)
    for gains in [
        dict(kp=[2, 3], kd=2, effort_limit=8),
        dict(kp=2, kd=-1, effort_limit=8),
        dict(kp=2, kd=2, effort_limit=9),
    ]:
        with pytest.raises(ValueError):
            builder.set_drive(handle, **gains)
    assert builder.finalize().build_key == frozen.build_key
    assert (frozen.nq, frozen.nv, frozen.nd) == (2, 2, 1)
    np.testing.assert_array_equal(frozen.control().freeze().target_q, [0.1])
    np.testing.assert_array_equal(frozen.state().joint_q, [0.2, 0.1])
    np.testing.assert_array_equal(frozen.instance(handle).kp, [11.0])
    builder.set_initial_state(handle, q=[0.0, -0.1], qd=[0.0, 0.0])
    updated = builder.finalize()
    assert updated.build_key != frozen.build_key
    assert updated.model_id != frozen.model_id
    np.testing.assert_array_equal(frozen.state().joint_q, [0.2, 0.1])


def test_floating_layout_requires_explicit_initial_q_and_has_separate_slices():
    builder = sim.ModelBuilder()
    record = sim.AssetRecord(
        {},
        "floating-layout",
        "f" * 64,
        8,
        7,
        drive_q_indices=(7,),
        drive_v_indices=(6,),
    )
    with pytest.raises(ValueError, match="initial_q"):
        builder.add_asset(record, name="layout")
    layout = builder.add_asset(record, name="layout", initial_q=[0, 0, 0, 0, 0, 0, 1, 0.25])
    arm = builder.add_urdf(ARM, actuated_joints=[])
    model = builder.finalize()
    assert model.q_slice(arm) == slice(8, 10)
    assert model.v_slice(arm) == slice(7, 9)
    assert model.drive_slice(layout) == slice(0, 1) and model.nd == 1
    np.testing.assert_array_equal(model.initial_target_q, [0.25])


def test_capabilities_empty_world_and_builder_scoped_handles():
    a, b = sim.ModelBuilder(), sim.ModelBuilder(gravity=(0, 0, -2))
    assert a.finalize().build_key != b.finalize().build_key
    assert (b.finalize().device, b.finalize().precision) == ("cpu", "float64")
    for options, message in [
        ({"device": "cuda"}, "E_DEVICE"),
        ({"precision": "float32"}, "E_PRECISION"),
        ({"precompile": "host_robot"}, "E_PRECOMPILE"),
    ]:
        with pytest.raises(ValueError, match=message):
            a.finalize(**options)
    handle = b.add_urdf(ARM)
    with pytest.raises(ValueError, match="registered handle"):
        a.set_drive(handle, kp=1, kd=1, effort_limit=1)
    with pytest.raises(ValueError, match="gravity"):
        a.add_asset(b.finalize().instance(handle).record)


def test_registration_defaults_obey_nonzero_joint_range(tmp_path):
    path = tmp_path / "positive.urdf"
    path.write_text(ARM.read_text().replace('lower="-0.1"', 'lower="0.125"'))
    builder = sim.ModelBuilder()
    first, second = builder.add_urdf(path), builder.add_urdf(path)
    assert (first.name, second.name) == ("positive", "positive_2")
    model = builder.finalize()
    np.testing.assert_array_equal(model.initial_q, [0, 0.125, 0, 0.125])


def test_two_competing_registrations_publish_one_instance():
    builder = sim.ModelBuilder()
    record = sim.read_urdf(ARM, gravity=builder.gravity)

    def register():
        try:
            return builder.add_asset(record, name="shared")
        except ValueError as exc:
            assert "duplicate instance name" in str(exc)
            return None

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: register(), range(2)))
    assert sum(result is not None for result in results) == 1
    assert builder.add_asset(record, name="next").index == 1


def test_noop_edits_keep_exact_placement_and_build_key():
    builder = sim.ModelBuilder()
    arm = builder.add_urdf(ARM, base_orientation=[0.1, -0.23, 0.37, 0.91])
    old = builder.finalize()
    builder.set_drive(arm, kp=0, kd=0, effort_limit=[12, 8])
    builder.set_initial_state(arm, q=[0, 0], qd=[0, 0])
    new = builder.finalize()
    np.testing.assert_array_equal(
        new.instance(arm).base_orientation, old.instance(arm).base_orientation
    )
    assert new.build_key == old.build_key


@pytest.mark.mesh_compiler
def test_builder_reimports_edited_mesh_without_rewriting_a_frozen_instance(tmp_path):
    folder = copytree(ARM.parent / "mesh_assets", tmp_path / "asset")
    path, mesh = folder / "mesh_arm.urdf", folder / "models/tetra.obj"
    builder = sim.ModelBuilder()
    original = builder.add_urdf(path)
    before = builder.finalize()
    first = before.instance(original).record
    geometry = first.asset.collisions[0].local_vertices
    mesh.write_bytes(mesh.read_bytes().replace(b"v 1 0 0", b"v 2 0 0"))
    assert builder.finalize().build_key == before.build_key
    new = builder.add_urdf(path)
    after = builder.finalize()
    second = after.instance(new).record
    assert after.instance(original).record is first
    assert second.dependencies != first.dependencies
    assert second.asset.collisions[0].local_vertices != geometry
    assert before.instance(original).record.asset.collisions[0].local_vertices == geometry
