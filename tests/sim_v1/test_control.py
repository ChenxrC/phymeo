"""Held commands, drive slices, limits and whole-update failure atomicity."""

from dataclasses import FrozenInstanceError
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from phymeo import load_urdf, sim


def model_and_handles():
    builder = sim.BuilderIdentity()
    handles = (
        sim.AssetHandle(builder, 23, 0, "two_drives"),
        sim.AssetHandle(builder, 23, 1, "one_drive"),
        sim.AssetHandle(builder, 17, 0, "other_world"),
    )
    two = sim.AssetRecord({}, "two.urdf", "a" * 64, 2, 2, (0, 1), (1, 0))
    one = sim.AssetRecord({}, "one.urdf", "b" * 64, 3, 2, (1,), (0,))
    instances = (
        sim.ModelInstance(handles[2], one, [0, 8, 0], [0, 0], [1], [1], [12]),
        sim.ModelInstance(handles[1], one, [0, 6, 0], [0, 0], [1], [1], [9]),
        sim.ModelInstance(handles[0], two, [2, 4], [0, 0], [1, 1], [1, 1], [5, 7]),
    )
    # Includes an empty world; external keys deliberately differ from slots/body IDs.
    return sim.Model(builder, (23, 17, 42), instances), handles


def test_packet_exposes_world_keys_and_drive_slices_in_declared_slot_order():
    model, handles = model_and_handles()
    packet = model.control().freeze()
    assert packet.model_id == model.model_id
    assert packet.world_keys == (23, 17, 42)
    assert packet.world_drive_starts == (0, 3, 4, 4)
    assert packet.world_slice(23) == slice(0, 3)
    assert packet.world_slice(17) == slice(3, 4)
    assert packet.world_slice(42) == slice(4, 4)
    assert model.drive_slice(handles[1]) == slice(2, 3)
    assert packet.target_q.tolist() == [2, 4, 6, 8]
    assert packet.target_qd.tolist() == [0, 0, 0, 0]
    assert packet.feedforward.tolist() == [0, 0, 0, 0]
    assert packet.effort_limit.tolist() == [5, 7, 9, 12]
    for invalid in (0, 1, 99, True, 17.0, "17"):
        with pytest.raises(KeyError):
            packet.world_slice(invalid)
    with pytest.raises(FrozenInstanceError):
        packet.world_keys = (17,)


def test_each_optional_field_updates_without_resetting_held_commands():
    model, (two, one, other) = model_and_handles()
    control = model.control()
    control.set_joint_targets(two, q=[3, 5], qd=[1, -1], feedforward=[10, -20], effort_limit=[2, 4])
    original = control.freeze()
    control.set_joint_targets(one, feedforward=[7])
    control.set_joint_targets(other, effort_limit=[0])
    control.set_joint_targets(two, q=[4, 6])
    control.set_joint_targets(two, qd=[2, -2])
    packet = control.freeze()
    assert packet.target_q.tolist() == [4, 6, 6, 8]
    assert packet.target_qd.tolist() == [2, -2, 0, 0]
    assert packet.feedforward.tolist() == [10, -20, 7, 0]
    assert packet.effort_limit.tolist() == [2, 4, 9, 0]
    assert original.target_q.tolist() == [3, 5, 6, 8]
    control.set_joint_targets(two)
    assert control.freeze() is packet
    # Finite feedforward may exceed the cap; the backend limits the combined drive effort.
    control.set_joint_targets(two, feedforward=[100, -100])
    assert control.freeze().feedforward[:2].tolist() == [100, -100]
    assert control.freeze().effort_limit[:2].tolist() == [2, 4]


@pytest.mark.parametrize(
    "field,value",
    [
        ("q", [1, 2, 3]),
        ("qd", [True, False]),
        ("feedforward", [np.nan, 0]),
        ("effort_limit", [-1, 0]),
        ("effort_limit", [5.001, 7]),
        ("effort_limit", [5, 7.001]),
        ("effort_limit", [np.inf, 1]),
    ],
)
def test_invalid_field_does_not_publish_any_other_updated_field(field, value):
    model, (two, _, _) = model_and_handles()
    control = model.control()
    before = control.freeze()
    changes = dict(q=[3, 5], qd=[1, 1], feedforward=[2, 2], effort_limit=[2, 2])
    changes[field] = value
    with pytest.raises(ValueError, match="asset 'two_drives' world 23"):
        control.set_joint_targets(two, **changes)
    assert control.freeze() is before


def test_foreign_handle_and_coordinate_sized_vector_cannot_write_drive_channels():
    model, (_, one, _) = model_and_handles()
    _, foreign = model_and_handles()
    control = model.control()
    before = control.freeze()
    with pytest.raises(ValueError):
        control.set_joint_targets(foreign[1], feedforward=[1])
    with pytest.raises(ValueError):
        control.set_joint_targets(one, q=[0, 1, 2])
    with pytest.raises(ValueError):
        control.set_joint_targets(one, qd=[0, 1])
    assert control.freeze() is before


def test_supplied_limits_and_packet_headers_do_not_alias_held_data():
    model, (two, _, _) = model_and_handles()
    control = model.control()
    limits = np.array([3.0, 4.0])
    control.set_joint_targets(two, effort_limit=limits)
    packet = control.freeze()
    limits[:] = 0
    header = packet.effort_limit
    header.shape = (2, 2)
    header.dtype = np.uint8
    assert packet.effort_limit.shape == (4,)
    assert packet.effort_limit.dtype == np.float64
    assert packet.effort_limit.tolist() == [3, 4, 9, 12]
    with pytest.raises(ValueError):
        packet.effort_limit.flags.writeable = True
    control.clear()
    assert packet.effort_limit.tolist() == [3, 4, 9, 12]
    assert control.freeze().effort_limit.tolist() == [5, 7, 9, 12]


def test_clear_restores_all_fields_only_in_selected_worlds():
    model, (two, one, other) = model_and_handles()
    control = model.control()
    control.set_joint_targets(two, q=[9, 9], qd=[2, 2], feedforward=[3, 3], effort_limit=[1, 1])
    control.set_joint_targets(one, q=[9], qd=[2], feedforward=[3], effort_limit=[1])
    control.set_joint_targets(other, q=[9], qd=[2], feedforward=[3], effort_limit=[1])
    held = control.freeze()
    control.clear(worlds=[23])
    packet = control.freeze()
    assert packet.target_q.tolist() == [2, 4, 6, 9]
    assert packet.target_qd.tolist() == [0, 0, 0, 2]
    assert packet.feedforward.tolist() == [0, 0, 0, 3]
    assert packet.effort_limit.tolist() == [5, 7, 9, 1]
    assert held.target_q.tolist() == [9, 9, 9, 9]
    control.clear(worlds=[])
    assert control.freeze() is packet
    control.clear(worlds=[42])
    assert control.freeze().target_q.tolist() == packet.target_q.tolist()
    control.clear()
    assert control.freeze().target_q.tolist() == [2, 4, 6, 8]
    assert control.freeze().effort_limit.tolist() == [5, 7, 9, 12]


@pytest.mark.parametrize(
    "worlds,error",
    [
        ([23, 99], KeyError),
        ([23, 1], KeyError),
        ([23, True], KeyError),
        ([23, 17.0], KeyError),
        ([23, 23], ValueError),
    ],
)
def test_clear_validates_the_whole_selection_before_replacing_commands(worlds, error):
    model, (two, _, _) = model_and_handles()
    control = model.control()
    control.set_joint_targets(two, feedforward=[3, 4])
    packet = control.freeze()
    with pytest.raises(error):
        control.clear(worlds=worlds)
    assert control.freeze() is packet


def robot_model_and_handle():
    path = Path(__file__).parents[1] / "reference_newton" / "robot" / "arm.urdf"
    parsed = load_urdf(path)
    builder = sim.BuilderIdentity()
    arm = sim.AssetHandle(builder, 17, 0, "arm")
    record = sim.AssetRecord(
        parsed,
        str(path),
        sha256(path.read_bytes()).hexdigest(),
        2,
        2,
        (1, 0),
        (1, 0),
    )
    instance = sim.ModelInstance(arm, record, [0, 0.05], [0, 0], [1, 1], [1, 1], [4, 10])
    return sim.Model(builder, (17,), (instance,)), arm


@pytest.mark.parametrize(
    "field,value",
    [
        ("q", [0.251, 0]),
        ("q", [-0.101, 0]),
        ("q", [0, -1.571]),
        ("q", [0, 2.095]),
        ("qd", [1.001, 0]),
        ("qd", [-1.001, 0]),
        ("qd", [0, 3.001]),
        ("effort_limit", [4.001, 1]),
        ("effort_limit", [1, 10.001]),
    ],
)
def test_asset_joint_limits_follow_drive_order_and_reject_before_publication(field, value):
    model, arm = robot_model_and_handle()
    control = model.control()
    packet = control.freeze()
    assert packet.target_q.tolist() == [0.05, 0]
    with pytest.raises(ValueError, match="asset 'arm' world 17 control channel"):
        control.set_joint_targets(arm, feedforward=[2, 3], **{field: value})
    assert control.freeze() is packet


def test_declared_boundary_values_are_allowed_and_clear_recovers_model_defaults():
    model, arm = robot_model_and_handle()
    control = model.control()
    control.set_joint_targets(
        arm,
        q=[-0.1, 2.0943951023931953],
        qd=[-1, 3],
        effort_limit=[4, 10],
    )
    assert control.freeze().target_qd.tolist() == [-1, 3]
    control.clear(worlds=[17])
    assert control.freeze().target_q.tolist() == [0.05, 0]
    assert control.freeze().target_qd.tolist() == [0, 0]
    assert control.freeze().effort_limit.tolist() == [4, 10]
