"""H06 frozen-Model entry for the real legacy fixed-tree CUDA Graph profile."""

import numpy as np
import pytest

from phymeo import sim

ARM = """<robot name="arm"><link name="base"/><link name="mass">
<inertial><mass value="2"/><inertia ixx=".25" iyy=".25" izz=".25"
ixy="0" ixz="0" iyz="0"/></inertial></link>
<joint name="slide" type="prismatic"><parent link="base"/><child link="mass"/>
<axis xyz="0 0 1"/><limit lower="-2" upper="2" effort="100" velocity="20"/>
</joint></robot>"""
H = 1 / 1024


def _models(tmp_path):
    path = tmp_path / "arm.urdf"
    path.write_text(ARM, encoding="utf-8")
    models, controls = [], {}
    for world in (17, 42, 91):
        builder = sim.ModelBuilder(world_key=world, gravity=(0, 0, 0))
        arm = builder.add_urdf(path)
        model = builder.finalize()
        control = model.control()
        control.set_joint_targets(arm, q=[0], feedforward=[world / 32])
        models.append(model)
        controls[world] = control
    return tuple(models), controls


def test_graph_entry_has_explicit_bounded_profile_before_device_allocation(tmp_path):
    from phymeo.sim._device_graph import DeviceGraphBatch

    models, _ = _models(tmp_path)
    for options in ({}, {"mode": "interpret"}, {"precision": "float64"},
                    {"contact_mode": "device_patch"}, {"precompile": True}):
        args = {"joint_limits": "metadata_only", **options}
        if not options:
            args.pop("joint_limits")
        with pytest.raises(ValueError):
            DeviceGraphBatch(models, timestep=H, **args)
    with pytest.raises(ValueError, match="world"):
        DeviceGraphBatch((models[0], models[0]), timestep=H, joint_limits="metadata_only")


@pytest.mark.tyx
def test_public_frozen_models_graph_direct_all_outputs_and_reset(tyx_mode, tmp_path):
    from phymeo.sim._device_graph import DeviceGraphBatch

    if tyx_mode != "cuda":
        pytest.skip("real CUDA Graph required")
    models, controls = _models(tmp_path)
    options = dict(timestep=H, joint_limits="metadata_only", cache_root=tmp_path)
    with (DeviceGraphBatch(models, **options) as graph,
          DeviceGraphBatch(models, execution="direct", **options) as direct):
        before = graph.read_frames()
        for step in range(3):
            a, b = graph.advance(controls), direct.advance(controls)
            assert dict(a.accepted) == dict(b.accepted) == dict.fromkeys((17, 42, 91), True)
            for world in a.frames:
                x, y = a.frames[world], b.frames[world]
                for name in ("q", "qd", "drive_effort", "generalized_applied"):
                    assert getattr(x, name).tobytes() == getattr(y, name).tobytes()
                assert x.tick == y.tick == step + 1
                assert x.time_s == y.time_s == (step + 1) * H
        assert graph.diagnostics()["batch"]["graph_replays"] == 3
        assert all(frame.tick == 0 for frame in before.values())
        # Each owner remains bound to the corresponding frozen public model.
        assert tuple(a.frames[w].model_id for w in (17, 42, 91)) == tuple(
            model.model_id for model in models
        )
        graph.reset()
        assert all(frame.generation == 1 and frame.tick == 0 for frame in graph.read_frames().values())
        assert graph.advance(controls).frames[17].tick == 1


@pytest.mark.tyx
def test_wrong_model_control_does_not_replay_or_publish(tyx_mode, tmp_path):
    from phymeo.sim._device_graph import DeviceGraphBatch

    if tyx_mode != "cuda":
        pytest.skip("real CUDA Graph required")
    models, controls = _models(tmp_path)
    with DeviceGraphBatch(models, timestep=H, joint_limits="metadata_only",
                          cache_root=tmp_path) as graph:
        before = graph.read_frames()
        controls[17] = controls[42]
        with pytest.raises(ValueError, match="model|layout"):
            graph.advance(controls)
        assert graph.read_frames() == before
        assert graph.diagnostics()["batch"]["graph_replays"] == 0
        assert not graph.needs_reset
        assert not before[17].q.flags.writeable
        np.testing.assert_array_equal(before[17].q, [0])


@pytest.mark.tyx
def test_public_graph_local_physical_domain_reject_retains_frame_and_retries(tyx_mode, tmp_path):
    from phymeo.sim._device_graph import DeviceGraphBatch

    if tyx_mode != "cuda":
        pytest.skip("real CUDA Graph required")
    models, controls = _models(tmp_path)
    # Deliberately excessive, but finite, physical interval. With a 2 kg slide
    # and 100 N drive the candidate exits the existing +/-4096 coordinate gate.
    # This is not a joint stop or an artificial status injection.
    options = dict(timestep=16.0, joint_limits="metadata_only", cache_root=tmp_path)
    control = models[0].control()
    control.set_joint_targets(models[0].instances[0].handle, q=[0], feedforward=[100])
    controls[17] = control
    with (DeviceGraphBatch(models, **options) as graph,
          DeviceGraphBatch(models, execution="direct", **options) as direct):
        before = graph.read_frames()
        result, expected = graph.advance(controls), direct.advance(controls)
        assert dict(result.accepted) == dict(expected.accepted) == {17: False, 42: True, 91: True}
        assert result.frames[17] is before[17]
        assert not graph.needs_reset
        for world in (42, 91):
            for name in ("q", "qd", "drive_effort", "generalized_applied"):
                assert getattr(result.frames[world], name).tobytes() == getattr(expected.frames[world], name).tobytes()
        controls[17] = models[0].control()  # genuine bounded retry on the retained input
        result, expected = graph.advance(controls), direct.advance(controls)
        assert all(result.accepted.values())
        assert [result.frames[w].tick for w in (17, 42, 91)] == [1, 2, 2]
        for world in result.frames:
            assert result.frames[world].q.tobytes() == expected.frames[world].q.tobytes()
