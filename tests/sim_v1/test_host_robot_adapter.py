"""Direct HOST mapping tests; the old RobotScene remains the physical integrator."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from phymeo.core.robot import RobotState
from phymeo.dynamics.robot_kinematics import forward_kinematics
from phymeo.runtime.contact_scene import ContactSceneBuilder
from phymeo.runtime.robot_scene import RobotCommand
from phymeo.sim import Model, ModelBuilder, read_urdf
from phymeo.sim._host_common import frame_from_observation, prepare_host, same_frame
from phymeo.sim._host_robot import HostRobot
from phymeo.sim._publication import HostFrame, KnownRejection

ASSETS = Path(__file__).resolve().parents[1] / "reference_newton" / "robot"
ARM = ASSETS / "arm.urdf"
GRAVITY = (0.0, 0.0, -9.81)


def make_model(*, path=ARM, actuated_joints=None, q=(0.0, 0.0), **placement):
    builder = ModelBuilder(world_key=17, gravity=GRAVITY)
    handle = builder.add_urdf(path, actuated_joints=actuated_joints, **placement)
    builder.set_initial_state(handle, q=q, qd=[0.0, 0.0])
    limits = builder.finalize().drive_effort_limit
    builder.set_drive(handle, kp=10.0, kd=1.0, effort_limit=limits)
    return builder.finalize(), handle


def test_one_advance_calls_real_legacy_step_once_and_uses_that_observation(monkeypatch):
    model, handle = make_model()
    control = model.control()
    control.set_joint_targets(handle, feedforward=[0.1, 0.2])
    host = HostRobot(model)
    legacy = ContactSceneBuilder(gravity=GRAVITY)
    legacy.add_urdf(1, ARM, world=17, robot_state=RobotState(np.zeros(2), np.zeros(2)),
                    kp=np.full(2, 10.0), kd=np.ones(2), effort_limit=np.array([12.0, 8.0]))
    reference = legacy.build(backend="host")
    calls = []
    original = host._scene.step

    def counted(dt, *, actions):
        observation = original(dt, actions=actions)
        calls.append(observation)
        return observation

    monkeypatch.setattr(host._scene, "step", counted)
    try:
        frame = host.advance(control.freeze(), 0.001)
        expected = reference.step(
            0.001, actions={1: RobotCommand(np.zeros(2), feedforward=np.array([0.1, 0.2]))}
        )
        assert len(calls) == 1
        assert same_frame(frame, frame_from_observation(calls[0], 17, 1))
        assert same_frame(frame, frame_from_observation(expected, 17, 1))
        assert (frame.tick, frame.time_s) == (1, 0.001)
        frame.q[:] = 100.0
        assert host.read_frame().q[0] != 100.0
    finally:
        host.close()
        reference.close()


def test_real_joint_limit_rejection_retains_the_complete_previous_frame():
    model, handle = make_model(q=(0.0, 0.25))
    control = model.control()
    control.set_joint_targets(handle, feedforward=[0.0, 0.2])
    host = HostRobot(model)
    try:
        before = host.read_frame()
        with pytest.raises(KnownRejection, match="joint position") as error:
            host.advance(control.freeze(), 0.001)
        assert isinstance(error.value.__cause__, ValueError)
        assert same_frame(before, host.read_frame())
    finally:
        host.close()


@pytest.mark.parametrize("after_commit", [False, True])
def test_unexpected_or_post_commit_failures_are_not_known_rejections(monkeypatch, after_commit):
    model, _ = make_model()
    host = HostRobot(model)
    original = host._scene.step

    def failing(dt, *, actions):
        if after_commit:
            original(dt, actions=actions)
            raise ValueError("injected after commit")
        raise RuntimeError("injected unknown failure")

    monkeypatch.setattr(host._scene, "step", failing)
    try:
        expected = ValueError if after_commit else RuntimeError
        with pytest.raises(expected, match="injected"):
            host.advance(model.control().freeze(), 0.001)
        assert host.read_frame().tick == int(after_commit)
    finally:
        host.close()


def test_failed_rejection_readback_does_not_assert_rollback(monkeypatch):
    model, _ = make_model()
    host = HostRobot(model)
    initial = host.read_frame()
    calls = 0

    def read():
        nonlocal calls
        calls += 1
        if calls == 1:
            return initial
        raise RuntimeError("cannot confirm readback")

    def reject(*args, **kwargs):
        raise ValueError("unconfirmed")

    monkeypatch.setattr(host, "read_frame", read)
    monkeypatch.setattr(host._scene, "step", reject)
    try:
        with pytest.raises(ValueError, match="unconfirmed"):
            host.advance(model.control().freeze(), 0.001)
    finally:
        host.close()


def test_foreign_control_is_rejected_before_backend_step(monkeypatch):
    model, _ = make_model()
    other, _ = make_model()
    host = HostRobot(model)

    def forbidden(*args, **kwargs):
        raise AssertionError("backend step must not run")

    monkeypatch.setattr(host._scene, "step", forbidden)
    try:
        with pytest.raises(ValueError, match="different model"):
            host.advance(other.control().freeze(), 0.001)
    finally:
        host.close()


def test_reordered_and_passive_drives_map_into_full_joint_order():
    builder = ModelBuilder(world_key=17, gravity=GRAVITY)
    handle = builder.add_urdf(ARM, actuated_joints=("slide", "yaw"))
    builder.set_drive(handle, kp=[3.0, 7.0], kd=[2.0, 5.0], effort_limit=[4.0, 10.0])
    model = builder.finalize()
    spec = prepare_host(model)
    control = model.control()
    control.set_joint_targets(handle, q=[0.1, 0.2], qd=[0.2, 0.3],
                              feedforward=[0.4, 0.5], effort_limit=[2.0, 6.0])
    command = spec.command(control.freeze())
    np.testing.assert_array_equal(spec.kp, [7.0, 3.0])
    np.testing.assert_array_equal(spec.kd, [5.0, 2.0])
    np.testing.assert_array_equal(spec.effort_limit, [10.0, 4.0])
    np.testing.assert_array_equal(command.target_q, [0.2, 0.1])
    np.testing.assert_array_equal(command.target_velocity, [0.3, 0.2])
    np.testing.assert_array_equal(command.feedforward, [0.5, 0.4])
    np.testing.assert_array_equal(command.effort_limit, [6.0, 2.0])

    passive, handle = make_model(actuated_joints=("slide",))
    spec = prepare_host(passive)
    control = passive.control()
    control.set_joint_targets(handle, feedforward=[0.2])
    command = spec.command(control.freeze())
    assert spec.kp[0] == spec.kd[0] == spec.effort_limit[0] == 0.0
    assert command.feedforward[0] == command.effort_limit[0] == 0.0
    host = HostRobot(passive)
    try:
        assert host.advance(control.freeze(), 0.001).drive_effort[0] == 0.0
    finally:
        host.close()


def test_zero_drives_have_explicit_zero_effort_and_can_advance():
    model, _ = make_model(actuated_joints=())
    spec = prepare_host(model)
    command = spec.command(model.control().freeze())
    assert model.nd == 0
    np.testing.assert_array_equal(command.feedforward, [0.0, 0.0])
    np.testing.assert_array_equal(command.effort_limit, [0.0, 0.0])
    host = HostRobot(model)
    try:
        frame = host.advance(model.control().freeze(), 0.001)
        assert frame.tick == 1
        np.testing.assert_array_equal(frame.drive_effort, [0.0, 0.0])
    finally:
        host.close()


@pytest.mark.parametrize("file", ["arm.urdf", "fixed_tool_probe.urdf"])
def test_placement_transforms_world_frames_once_and_preserves_local_geometry(file):
    position = np.array([1.0, -2.0, 0.5])
    model, _ = make_model(path=ASSETS / file, base_position=position,
                          base_orientation=(1.0, 0.0, 0.0, 1.0))
    row = model.instances[0]
    source, placed = row.record.asset, prepare_host(model).asset
    rotation = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    old_fk, new_fk = forward_kinematics(source.model, row.q), forward_kinematics(placed.model, row.q)
    np.testing.assert_allclose(new_fk.position, position + old_fk.position @ rotation.T, atol=2e-14)
    np.testing.assert_allclose(new_fk.rotation, rotation @ old_fk.rotation, atol=2e-14)
    source_paths, placed_paths = source.collision_motion(row.q), placed.collision_motion(row.q)
    for key in source_paths:
        np.testing.assert_allclose(placed_paths[key].start,
                                   position + source_paths[key].start @ rotation.T, atol=2e-14)
    descendants = source.model.parents >= 0
    np.testing.assert_array_equal(placed.model.joint_position[descendants],
                                  source.model.joint_position[descendants])
    np.testing.assert_array_equal(placed.model.gravity, source.model.gravity)
    assert placed.collisions == source.collisions
    np.testing.assert_array_equal(row.record.asset.model.joint_position, source.model.joint_position)


def test_placement_does_not_reapply_authored_root_transform_to_world_joint_frames():
    record = read_urdf(ARM, gravity=GRAVITY)
    asset = record.asset
    joints = asset.model.joint_position.copy()
    joints[0] += [0.75, -0.5, 0.25]
    source = replace(asset, root_xyz=(0.75, -0.5, 0.25),
                     model=replace(asset.model, joint_position=joints))
    builder = ModelBuilder(world_key=17, gravity=GRAVITY)
    handle = builder.add_asset(replace(record, asset=source), base_position=(2, 3, 4))
    model = builder.finalize()
    placed = prepare_host(model).asset
    np.testing.assert_array_equal(placed.model.joint_position[0], joints[0] + [2, 3, 4])
    np.testing.assert_array_equal(placed.root_xyz, [2.75, 2.5, 4.25])
    assert model.instance(handle).root_pose()[0] == tuple(placed.root_xyz)


def test_cross_joint_drive_maps_are_explicitly_rejected():
    model, _ = make_model(actuated_joints=("slide",))
    row = model.instances[0]
    changed = replace(row, record=replace(row.record, drive_v_indices=(0,)))
    invalid = Model(model.builder_id, model.world_keys, (changed,))
    with pytest.raises(ValueError, match="matching physical Q/V drive maps"):
        prepare_host(invalid)


def test_backend_uses_frozen_asset_when_original_file_disappears(tmp_path):
    path = tmp_path / "arm.urdf"
    path.write_bytes(ARM.read_bytes())
    model, _ = make_model(path=path)
    path.unlink()
    host = HostRobot(model)
    try:
        assert host.read_frame().tick == 0
        assert host.advance(model.control().freeze(), 0.001).tick == 1
    finally:
        host.close()
    host.close()
    with pytest.raises(RuntimeError, match="closed"):
        host.read_frame()


def test_incomplete_or_corrupt_frame_is_not_rejection_evidence():
    q = np.zeros(2)
    valid = HostFrame(q, q, 0.0, 0, q, q)
    assert same_frame(valid, valid)
    assert not same_frame(valid, replace(valid, drive_effort=None))
    assert not same_frame(valid, replace(valid, q=np.full(2, np.nan)))
    assert not same_frame(valid, replace(valid, qd=np.zeros(2, dtype=np.float32)))
    assert not same_frame(valid, replace(valid, time_s=True))
