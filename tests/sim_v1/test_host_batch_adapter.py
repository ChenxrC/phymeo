"""PR04 V11/V12: compiled HOST parity, wrong keys and original batch failure evidence."""

import gzip
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import phymeo as ph
from phymeo import sim
from phymeo.builders.scene_compiler import ArticulationWorld, SceneDeclaration, compile_scene
from phymeo.sim import _host_batch
from phymeo.sim._host_batch import HostBatch
from phymeo.sim._host_common import frame_from_observation, same_frame
from phymeo.sim._publication import KnownRejection
from phymeo.training.resident_stepper import PhysicsStepFailure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def inputs():
    spec = json.loads((HERE / "pr00" / "inputs.json").read_text(encoding="utf-8"))
    return spec, ROOT / spec["asset"]["path"]


def public_model(case="weak"):
    spec, path = inputs()
    builder = sim.ModelBuilder(world_key=spec["world"], gravity=spec["gravity_m_s2"])
    arm = builder.add_urdf(path, name="arm")
    builder.set_initial_state(arm, q=spec["q0"], qd=spec["v0"])
    builder.set_drive(arm, **{name: spec[name] for name in ("kp", "kd", "effort_limit")})
    model = builder.finalize()
    control = model.control()
    control.set_joint_targets(arm, q=spec["target_q"], feedforward=spec["cases"][case])
    return model, control, spec


def reference(case):
    path = HERE / "pr00" / "reference" / f"{case}-compiled.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def assert_reference(frame, expected):
    assert frame.tick == expected["tick"]
    assert frame.time_s == pytest.approx(expected["time_s"], abs=1e-10, rel=1e-8)
    for actual_name, saved_name in (
        ("q", "q"), ("qd", "v"),
        ("drive_effort", "drive_effort"), ("contact_effort", "contact_effort"),
    ):
        actual = getattr(frame, actual_name)
        assert actual.dtype == np.float64 and np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected[saved_name], atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("case", ["weak", "limit"])
def test_host_batch_matches_every_pr00_publication_and_calls_the_old_step_once(case, monkeypatch):
    model, control, spec = public_model(case)
    saved = reference(case)
    adapter = HostBatch(model)
    actual_step = adapter._scene.step
    calls = []

    def counted_step(dt, **kwargs):
        calls.append(dt)
        return actual_step(dt, **kwargs)

    monkeypatch.setattr(adapter._scene, "step", counted_step)
    accepted = []
    try:
        assert_reference(adapter.read_frame(), saved["frames"][0])
        for index, expected in enumerate(saved["frames"][1:], start=1):
            frame = adapter.advance(control.freeze(), spec["dt_s"])
            accepted.append(True)
            assert_reference(frame, expected)
            assert len(calls) == index
        if saved["failure"] is not None:
            before = adapter.read_frame()
            with pytest.raises(KnownRejection, match=saved["failure"]["cause"]) as caught:
                adapter.advance(control.freeze(), spec["dt_s"])
            accepted.append(False)
            original = caught.value.__cause__
            assert isinstance(original, PhysicsStepFailure)
            assert original.acceptance_known and not original.physics_accepted
            assert dict(original.accepted_worlds) == {17: False}
            assert not adapter.needs_reset
            assert same_frame(before, adapter.read_frame())
            assert len(calls) == saved["failure"]["attempt"] == 593
        else:
            assert len(calls) == 1000
        assert accepted == saved["accepted"]
    finally:
        adapter.close()
        adapter.close()
    with pytest.raises(RuntimeError, match="closed"):
        adapter.read_frame()


def test_batch_readback_is_owned_and_includes_the_actual_step_efforts():
    model, control, spec = public_model()
    adapter = HostBatch(model)
    try:
        frame = adapter.advance(control.freeze(), spec["dt_s"])
        expected = adapter.read_frame()
        assert_reference(frame, reference("weak")["frames"][1])
        for field in ("q", "qd", "drive_effort", "contact_effort"):
            getattr(frame, field)[:] = 999
        assert same_frame(expected, adapter.read_frame())
    finally:
        adapter.close()


def test_multiworld_public_model_is_rejected_before_compiling_a_backend(monkeypatch):
    model, _, _ = public_model()
    row = model.instances[0]
    other = replace(row, handle=sim.AssetHandle(model.builder_id, 18, 0, "arm"))
    multi = sim.Model(model.builder_id, (17, 18), (row, other), gravity=model.gravity)

    def forbidden(*args, **kwargs):
        pytest.fail("unsupported public scope reached compile_scene")

    monkeypatch.setattr(_host_batch, "compile_scene", forbidden)
    with pytest.raises((ValueError, NotImplementedError)):
        HostBatch(multi)


def test_wrong_packet_world_and_invalid_dt_do_not_enter_old_step(monkeypatch):
    model, control, _ = public_model()
    adapter = HostBatch(model)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid input reached old set_controls or step")

    try:
        before = adapter.read_frame()
        monkeypatch.setattr(adapter._scene, "set_controls", forbidden)
        monkeypatch.setattr(adapter._scene, "step", forbidden)
        with pytest.raises(ValueError):
            adapter.advance(replace(control.freeze(), world_keys=(1,)), 0.001)
        for dt in (0, -1, True, np.nan, np.inf):
            with pytest.raises(ValueError):
                adapter.advance(control.freeze(), dt)
        assert same_frame(before, adapter.read_frame())
    finally:
        adapter.close()


@pytest.mark.parametrize("fault", ["advanced", "false_after_advance", "unknown", "wrong_world", "reset"])
def test_physics_failure_is_not_relabelled_without_complete_no_commit_evidence(fault, monkeypatch):
    model, control, spec = public_model()
    adapter = HostBatch(model)
    step = adapter._scene.step
    error = PhysicsStepFailure(
        "injected ambiguous publication",
        accepted_worlds={1: False} if fault == "wrong_world" else {17: fault == "advanced"},
        acceptance_known=fault != "unknown",
    )

    def fail(dt):
        if fault in ("advanced", "false_after_advance"):
            step(dt)
        if fault == "reset":
            adapter._scene._poisoned = True
        raise error

    monkeypatch.setattr(adapter._scene, "step", fail)
    try:
        with pytest.raises(PhysicsStepFailure) as caught:
            adapter.advance(control.freeze(), spec["dt_s"])
        assert caught.value is error
    finally:
        adapter.close()


@pytest.mark.parametrize("fault", ["read_error", "changed_effort", "missing_effort"])
def test_failed_or_incomplete_readback_preserves_original_physics_failure(fault, monkeypatch):
    model, control, spec = public_model()
    adapter = HostBatch(model)
    read = adapter.read_frame
    error = PhysicsStepFailure("injected failure", accepted_worlds={17: False})
    reads = 0

    def fail(dt):
        raise error

    def read_after_failure():
        nonlocal reads
        reads += 1
        frame = read()
        if reads == 1:
            return frame
        if fault == "read_error":
            raise RuntimeError("observation lost")
        if fault == "missing_effort":
            return replace(frame, contact_effort=None)
        return replace(frame, drive_effort=frame.drive_effort + 1)

    monkeypatch.setattr(adapter._scene, "step", fail)
    monkeypatch.setattr(adapter, "read_frame", read_after_failure)
    try:
        with pytest.raises(PhysicsStepFailure) as caught:
            adapter.advance(control.freeze(), spec["dt_s"])
        assert caught.value is error
    finally:
        adapter.close()


def old_declarations(worlds):
    spec, path = inputs()
    asset = ph.load_urdf(path, gravity=spec["gravity_m_s2"])
    command = ph.RobotCommand(
        np.array(spec["target_q"], dtype=float),
        feedforward=np.array(spec["cases"]["weak"], dtype=float),
    )
    declarations = tuple(
        ArticulationWorld(
            world, asset,
            ph.RobotState(np.array(spec["q0"], dtype=float), np.array(spec["v0"], dtype=float)),
            robot_body=spec["robot_body"], initial_control=command,
            **{name: np.array(spec[name], dtype=float) for name in ("kp", "kd", "effort_limit")},
        )
        for world in worlds
    )
    return spec, path, command, SceneDeclaration(declarations)


def test_v11_swapping_world_17_and_robot_body_1_is_rejected_before_legacy_advancement():
    spec, path, command, declaration = old_declarations((17,))
    builder = ph.ContactSceneBuilder(gravity=spec["gravity_m_s2"])
    builder.add_urdf(
        1, path, world=17,
        robot_state=ph.RobotState(np.array(spec["q0"], dtype=float), np.array(spec["v0"], dtype=float)),
        **{name: np.array(spec[name], dtype=float) for name in ("kp", "kd", "effort_limit")},
    )
    with builder.build(backend="host") as direct, compile_scene(declaration, backend="host") as batch:
        direct_before = frame_from_observation(direct.observe(), 17, 1)
        batch_before = frame_from_observation(batch.snapshot()[17].raw, 17, 1)
        with pytest.raises(ValueError, match="exactly the registered robot"):
            direct.step(spec["dt_s"], actions={17: command})
        with pytest.raises(ValueError, match="exactly cover every compiled world"):
            batch.set_controls({1: command})
        assert same_frame(direct_before, frame_from_observation(direct.observe(), 17, 1))
        assert same_frame(batch_before, frame_from_observation(batch.snapshot()[17].raw, 17, 1))
        direct.step(spec["dt_s"], actions={1: command})
        batch.set_controls({17: command})
        assert dict(batch.step(spec["dt_s"])) == {17: True}
        assert same_frame(
            frame_from_observation(direct.observe(), 17, 1),
            frame_from_observation(batch.snapshot()[17].raw, 17, 1),
        )


def test_v12_real_old_three_world_failure_preserves_attempt_order_and_requires_full_reset(monkeypatch):
    worlds = (17, 18, 19)
    spec, _, command, declaration = old_declarations(worlds)
    with compile_scene(declaration, backend="host") as batch:
        for _ in range(10):
            assert dict(batch.step(spec["dt_s"])) == dict.fromkeys(worlds, True)
        before = batch.snapshot()
        assert [before[world].tick for world in worlds] == [10, 10, 10]
        attempted, accepted = [], []
        for world in worlds:
            scene = batch._raw._scenes[world]
            original = scene.step

            def record_attempt(dt, *, actions, external=None, key=world, step=original):
                attempted.append(key)
                result = step(dt, actions=actions, external=external)
                accepted.append(key)
                return result

            monkeypatch.setattr(scene, "step", record_attempt)
        stronger = ph.RobotCommand(np.zeros(2), feedforward=np.array([0.1, 8.0]))
        batch.set_controls({17: command, 18: stronger, 19: command})
        with pytest.raises(PhysicsStepFailure) as caught:
            batch.step(0.1)
        error = caught.value
        assert error.acceptance_known and error.physics_accepted
        assert dict(error.accepted_worlds) == {17: True, 18: False, 19: False}
        assert isinstance(error.__cause__, ValueError)
        assert "joint velocity outside" in str(error.__cause__)
        after = batch.snapshot()
        assert [after[world].tick for world in worlds] == [11, 10, 10]
        assert attempted == [17, 18] and accepted == [17]
        assert after[17].time_s == pytest.approx(before[17].time_s + 0.1)
        for world in (18, 19):
            assert same_frame(
                frame_from_observation(before[world].raw, world, 1),
                frame_from_observation(after[world].raw, world, 1),
            )
        assert batch.needs_reset
        with pytest.raises(RuntimeError, match="reset all worlds"):
            batch.reset((18,))
        with pytest.raises(RuntimeError, match="reset all worlds"):
            batch.step(spec["dt_s"])
        assert [batch.snapshot()[world].tick for world in worlds] == [11, 10, 10]
        assert attempted == [17, 18]  # Neither the completed world nor the unattempted one retried.
        batch.reset()
        restored = batch.snapshot()
        assert not batch.needs_reset
        assert [restored[world].tick for world in worlds] == [0, 0, 0]
        assert [restored[world].time_s for world in worlds] == [0.0, 0.0, 0.0]
        for world in worlds:
            np.testing.assert_array_equal(restored[world].q, spec["q0"])
            np.testing.assert_array_equal(restored[world].v, spec["v0"])
        assert dict(batch.step(spec["dt_s"])) == dict.fromkeys(worlds, True)
        assert [batch.snapshot()[world].tick for world in worlds] == [1, 1, 1]
