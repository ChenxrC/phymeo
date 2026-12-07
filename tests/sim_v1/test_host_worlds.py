"""H04/HV04: one frozen Model and issuer, with genuine selective HOST execution."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from phymeo import sim
from phymeo.sim import SolverHostWorlds, _host_worlds, arm_host
from phymeo.sim._host_common import prepare_host_world

WORLDS = (4096, 17, 91)  # Deliberately neither dense nor compiler-sorted.


def _model(worlds=WORLDS):
    builder = sim.ModelBuilder(world_keys=worlds)
    handles = {}
    for world in worlds:
        handle = builder.add_urdf(Path(arm_host.__file__).with_name("arm.urdf"), name="arm", world=world)
        builder.set_drive(handle, kp=10, kd=1, effort_limit=[12, 8])
        handles[world] = handle
    model = builder.finalize()
    control = model.control()
    for handle in handles.values():
        control.set_joint_targets(handle, feedforward=[0.1, 0.2])
    return model, handles, control


def _owned_value(value):
    """Independent complete-field comparison, including command and load records."""
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    if is_dataclass(value):
        return type(value), tuple((f.name, _owned_value(getattr(value, f.name))) for f in fields(value))
    if isinstance(value, Mapping):
        return tuple((repr(k), _owned_value(v)) for k, v in sorted(value.items(), key=lambda kv: repr(kv[0])))
    if isinstance(value, (tuple, list)):
        return type(value), tuple(_owned_value(item) for item in value)
    return value


def _capture(solver, key):
    model, observation = solver.model, solver.observe()
    slot = model.world_slot(key)
    qs = slice(*model.world_q_starts[slot:slot + 2])
    vs = slice(*model.world_v_starts[slot:slot + 2])
    raw = solver._scene._raw._scenes[key]
    return (
        observation.joint_q[qs].tobytes(), observation.joint_qd[vs].tobytes(),
        observation.drive_effort[vs].tobytes(), observation.contact_effort[vs].tobytes(),
        observation.time[slot], observation.stamps[slot],
        _owned_value(solver.native_observation(key)), _owned_value(raw.observe()), id(raw),
    )


def _spy(solver, monkeypatch):
    calls = []
    for key, scene in solver._scene._raw._scenes.items():
        original = scene.step

        def recorded(h, *, actions, external=None, _original=original, _key=key):
            calls.append((_key, h, _owned_value(actions)))
            return _original(h, actions=actions, external=external)

        monkeypatch.setattr(scene, "step", recorded)
    return calls


def _advance(solver, a, out, control, dt, worlds=None):
    receipt = solver.step_worlds(a, out, control, dt, worlds=worlds)
    if any(receipt.accepted):
        return out, a, receipt
    return a, out, receipt


def test_one_model_issuer_real_failure_then_only_middle_world_retries(monkeypatch):
    model, handles, control = _model()
    assert model.world_keys == WORLDS
    assert model.world_q_starts == (0, 2, 4, 6)
    assert model.world_v_starts == (0, 2, 4, 6)
    assert model.world_drive_starts == (0, 2, 4, 6)
    with SolverHostWorlds(model) as solver:
        assert solver.model is model and solver.execution_backend == "host-partitioned"
        assert all(spec.model is model for spec in solver._specs.values())
        assert tuple(world.world for world in solver._scene.declaration.worlds) == tuple(sorted(WORLDS))
        calls = _spy(solver, monkeypatch)
        a, out = model.state(), model.state()
        for _ in range(10):
            a, out, receipt = _advance(solver, a, out, control, 0.001)
            assert receipt.status is sim.StepStatus.ACCEPTED
        assert [stamp.tick for stamp in a.stamps] == [10, 10, 10]
        assert len({stamp.runtime_id for stamp in a.stamps}) == 1
        assert all(stamp.generation == 0 for stamp in a.stamps)
        before_middle = _capture(solver, 17)
        control.set_joint_targets(handles[17], feedforward=[0.1, 8])
        calls.clear()
        a, out, receipt = _advance(solver, a, out, control, 0.1)
        assert [key for key, _, _ in calls] == list(WORLDS)
        assert receipt.worlds == WORLDS
        assert [p.status for p in receipt.progress] == [
            sim.WorldStatus.FULL_FRAME, sim.WorldStatus.REJECTED, sim.WorldStatus.FULL_FRAME,
        ]
        assert receipt.accepted == (True, False, True) and receipt.acceptance_known
        assert receipt.status is sim.StepStatus.PARTIAL and not any(receipt.reset_required)
        assert "ValueError" in receipt.reason and "joint" in receipt.reason
        assert [stamp.tick for stamp in a.stamps] == [11, 10, 11]
        assert _capture(solver, 17) == before_middle
        completed = {key: _capture(solver, key) for key in (4096, 91)}
        held = {key: solver._scene._raw._controls[key] for key in (4096, 91)}
        stamps = {key: a.stamps[model.world_slot(key)] for key in (4096, 91)}
        control.set_joint_targets(handles[17], feedforward=[0.1, 0.2])
        # A pending application-side change to an unselected world must not
        # enter that physical partition or replace its held command/history.
        control.set_joint_targets(handles[4096], feedforward=[0.3, 0.4])
        packet_before = control.freeze()
        calls.clear()
        a, out, retry = _advance(solver, a, out, control, 0.1, (17,))
        assert [key for key, _, _ in calls] == [17]
        assert retry.accepted == (False, True, False)
        assert [p.status for p in retry.progress] == [
            sim.WorldStatus.NOT_ATTEMPTED, sim.WorldStatus.FULL_FRAME, sim.WorldStatus.NOT_ATTEMPTED,
        ]
        assert retry.advanced_dt == (0.0, 0.1, 0.0)
        assert [stamp.tick for stamp in a.stamps] == [11, 11, 11]
        assert a.time == (before_middle[4] + 0.1,) * 3
        assert control.freeze() is packet_before
        for key in completed:
            assert _capture(solver, key) == completed[key]
            assert solver._scene._raw._controls[key] is held[key]
            assert a.stamps[model.world_slot(key)] is stamps[key]
        assert dict(solver.last_attempted) == {4096: False, 17: True, 91: False}


@pytest.mark.parametrize("worlds", [(17, 17), (1,), (True,), (17.0,), "17"])
def test_invalid_selection_is_rejected_before_any_physics_or_control_replacement(worlds, monkeypatch):
    model, _, control = _model()
    with SolverHostWorlds(model) as solver:
        calls = _spy(solver, monkeypatch)
        a, out = model.state(), model.state()
        before = {key: _capture(solver, key) for key in WORLDS}
        held = solver._scene._raw._controls
        with pytest.raises((TypeError, ValueError)):
            solver.step_worlds(a, out, control, 0.001, worlds=worlds)
        assert not calls and solver._scene._raw._controls is held
        assert {key: _capture(solver, key) for key in WORLDS} == before
        assert not a.stamps and not out.stamps


def test_empty_selection_has_no_dispatch_no_clock_change_and_no_authority_transfer(monkeypatch):
    model, _, control = _model()
    with SolverHostWorlds(model) as solver:
        calls = _spy(solver, monkeypatch)
        a, out = model.state(), model.state()
        original = out._frame
        receipt = solver.step_worlds(a, out, control, 0.001, worlds=())
        assert not calls and not a.stamps and out._frame is original
        assert all(p.status is sim.WorldStatus.NOT_ATTEMPTED for p in receipt.progress)
        a, out, _ = _advance(solver, a, out, control, 0.001, (17,))
        ticket, frame = a._ticket, a._frame
        calls.clear()
        solver.step_worlds(a, out, control, 0.001, worlds=())
        assert not calls and a._ticket is ticket and a._frame is frame
        _advance(solver, a, out, control, 0.001, (17,))


def test_foreign_model_run_stale_copy_and_output_generation_are_preflight_errors(monkeypatch):
    model, _, control = _model()
    other, _, other_control = _model()
    with SolverHostWorlds(model) as solver, SolverHostWorlds(model) as second:
        calls = _spy(solver, monkeypatch)
        a, out = model.state(), model.state()
        for operands in ((other.state(), out, control), (a, other.state(), control), (a, out, other_control)):
            with pytest.raises(ValueError, match="Model"):
                solver.step_worlds(*operands, 0.001, worlds=(17,))
        assert not calls
        a, out, _ = _advance(solver, a, out, control, 0.001)
        calls.clear()
        copied = model.state()
        copied.copy_from(a)
        with pytest.raises(ValueError, match="authorized"):
            solver.step_worlds(copied, out, control, 0.001, worlds=(17,))
        with pytest.raises(ValueError, match="fresh"):
            second.step_worlds(a, model.state(), control, 0.001, worlds=(17,))
        b, spare = model.state(), model.state()
        b, spare, _ = _advance(second, b, spare, control, 0.001)
        with pytest.raises(ValueError, match="runtime"):
            solver.step_worlds(a, b, control, 0.001, worlds=(17,))
        assert not calls
        old = a
        a = solver.reset()
        assert all(s.generation == 1 and s.tick == 0 for s in a.stamps)
        with pytest.raises(ValueError, match="authorized"):
            solver.step_worlds(old, model.state(), control, 0.001, worlds=(17,))
        with pytest.raises(ValueError, match="generation"):
            solver.step_worlds(a, out, control, 0.001, worlds=(17,))
        _advance(solver, a, model.state(), control, 0.001, (17,))


def test_unknown_middle_keeps_confirmed_prefix_stops_later_dispatch_and_requires_full_reset(monkeypatch):
    model, _, control = _model()
    with SolverHostWorlds(model) as solver:
        calls = _spy(solver, monkeypatch)
        a, out = model.state(), model.state()
        a, out, _ = _advance(solver, a, out, control, 0.001)
        middle, last = _capture(solver, 17), _capture(solver, 91)
        raw = solver._scene._raw._scenes[17]
        original = raw.step

        def after_real_commit(h, **kwargs):
            original(h, **kwargs)
            raise RuntimeError("injected after actual middle publication")

        monkeypatch.setattr(raw, "step", after_real_commit)
        calls.clear()
        a, out, receipt = _advance(solver, a, out, control, 0.001)
        assert [key for key, _, _ in calls] == [4096, 17]
        assert [p.status for p in receipt.progress] == [
            sim.WorldStatus.FULL_FRAME, sim.WorldStatus.UNKNOWN, sim.WorldStatus.NOT_ATTEMPTED,
        ]
        assert receipt.status is sim.StepStatus.UNKNOWN and not receipt.acceptance_known
        assert receipt.advanced_dt == (0.001, None, 0.0)
        assert all(receipt.reset_required) and solver.needs_reset
        assert [s.tick for s in a.stamps] == [2, 1, 1]
        assert _capture(solver, 91) == last
        assert _owned_value(solver.native_observation(17)) == middle[6]
        assert raw.observe().step_number == 2  # Real progress is uncertain publicly, never rolled back.
        with pytest.raises(RuntimeError, match="reset"):
            solver.step_worlds(a, out, control, 0.001, worlds=(17,))
        before_reset = dict(solver._scene._raw._scenes)
        with pytest.raises(NotImplementedError, match="full"):
            solver.reset(worlds=(17,))
        assert dict(solver._scene._raw._scenes) == before_reset
        a = solver.reset()
        assert not solver.needs_reset and all(s.tick == 0 and s.generation == 1 for s in a.stamps)
        _advance(solver, a, model.state(), control, 0.001)


def test_fresh_and_current_input_cannot_be_claimed_by_another_runtime(monkeypatch):
    model, _, control = _model()
    assert sim.SolverHostWorlds is sim.solvers.SolverHostWorlds is SolverHostWorlds
    with sim.SolverHostWorlds(model) as first, sim.solvers.SolverHostWorlds(model) as second:
        first_calls, second_calls = _spy(first, monkeypatch), _spy(second, monkeypatch)
        shared, first_out = model.state(), model.state()
        second_current, second_out, _ = _advance(second, shared, model.state(), control, 0.001, (17,))
        second_calls.clear()
        # The same initially fresh object was bound by second, even though it
        # is now second's spare buffer. First cannot admit it as fresh input.
        with pytest.raises(ValueError, match="fresh"):
            first.step_worlds(shared, first_out, control, 0.001, worlds=(17,))
        assert not first_calls and not second_calls
        first_current, first_out, _ = _advance(first, model.state(), first_out, control, 0.001)
        first_calls.clear()
        held_frame, held_ticket = first_current._frame, first_current._ticket
        with pytest.raises(ValueError, match="authorized"):
            second.step_worlds(first_current, second_out, control, 0.001, worlds=(17,))
        with pytest.raises(ValueError, match="runtime"):
            second.step_worlds(second_current, first_current, control, 0.001, worlds=(17,))
        assert not first_calls and not second_calls
        assert first_current._frame is held_frame and first_current._ticket is held_ticket
        _advance(first, first_current, first_out, control, 0.001, (17,))


@pytest.mark.parametrize("drift", ["actual_step", "same_clock_load_history"])
def test_native_entry_is_checked_before_physics_and_stops_later_dispatch(drift, monkeypatch):
    model, _, control = _model()
    with SolverHostWorlds(model) as solver:
        calls = _spy(solver, monkeypatch)
        a, out, _ = _advance(solver, model.state(), model.state(), control, 0.001)
        middle, last = _capture(solver, 17), _capture(solver, 91)
        raw = solver._scene._raw._scenes[17]
        original_observe = raw.observe
        if drift == "actual_step":
            held = solver._scene._raw._controls[17]
            raw.step(0.001, actions=held.actions, external=held.external)
            assert original_observe().step_number == 2
        else:
            # Identical q/v/time/tick does not excuse changed load provenance.
            monkeypatch.setattr(raw, "observe", lambda: replace(original_observe(), load_time_s=-1.0))
        calls.clear()
        a, out, receipt = _advance(solver, a, out, control, 0.001)
        assert [key for key, _, _ in calls] == [4096]
        assert dict(solver.last_attempted) == {4096: True, 17: False, 91: False}
        assert [p.status for p in receipt.progress] == [
            sim.WorldStatus.FULL_FRAME, sim.WorldStatus.UNKNOWN, sim.WorldStatus.NOT_ATTEMPTED,
        ]
        assert receipt.status is sim.StepStatus.UNKNOWN and all(receipt.reset_required)
        assert "entry differs" in receipt.reason and solver.needs_reset
        assert [stamp.tick for stamp in a.stamps] == [2, 1, 1]
        assert _owned_value(solver.native_observation(17)) == middle[6]
        assert _capture(solver, 91) == last
        # The illicit physical step is retained; the adapter never rolls it back.
        assert original_observe().step_number == (2 if drift == "actual_step" else 1)


@pytest.mark.parametrize(
    "field, defect",
    [(field, defect) for field in ("q", "v", "drive_effort", "contact_effort")
     for defect in ("nan", "float32", "shape")]
    + [("step_number", "float"), ("time_s", "nan"), ("time_s", "wrong")],
)
def test_native_invalid_post_readback_keeps_confirmed_prefix_and_stops_dispatch(field, defect, monkeypatch):
    model, _, control = _model()
    with SolverHostWorlds(model) as solver:
        calls = _spy(solver, monkeypatch)
        a, out, _ = _advance(solver, model.state(), model.state(), control, 0.001)
        middle, last = _capture(solver, 17), _capture(solver, 91)
        raw = solver._scene._raw._scenes[17]
        original_observe = raw.observe

        def malformed_after_real_step():
            reading = original_observe()
            if reading.step_number == 1:
                return reading  # Entry is the genuine, complete confirmed frame.
            if field == "step_number":
                return replace(reading, step_number=float(reading.step_number))
            if field == "time_s":
                return replace(reading, time_s=np.nan if defect == "nan" else reading.time_s + 0.001)
            joint = reading.robots[17, 1]
            value = np.array(getattr(joint, field), copy=True)
            if defect == "nan":
                value[0] = np.nan
            elif defect == "float32":
                value = value.astype(np.float32)
            else:
                value = value.reshape(1, -1)
            return replace(reading, robots={**reading.robots, (17, 1): replace(joint, **{field: value})})

        monkeypatch.setattr(raw, "observe", malformed_after_real_step)
        calls.clear()
        a, out, receipt = _advance(solver, a, out, control, 0.001)
        assert [key for key, _, _ in calls] == [4096, 17]
        assert dict(solver.last_attempted) == {4096: True, 17: True, 91: False}
        assert [p.status for p in receipt.progress] == [
            sim.WorldStatus.FULL_FRAME, sim.WorldStatus.UNKNOWN, sim.WorldStatus.NOT_ATTEMPTED,
        ]
        assert receipt.status is sim.StepStatus.UNKNOWN and not receipt.acceptance_known
        assert receipt.advanced_dt == (0.001, None, 0.0)
        assert all(receipt.reset_required) and solver.needs_reset and receipt.reason
        assert [stamp.tick for stamp in a.stamps] == [2, 1, 1]
        assert _owned_value(solver.native_observation(17)) == middle[6]
        assert _capture(solver, 91) == last
        assert original_observe().step_number == 2  # The original physics did run once.
        with pytest.raises(RuntimeError, match="reset"):
            solver.step_worlds(a, out, control, 0.001, worlds=(17,))


def test_require_all_and_unsupported_world_topology_fail_before_compilation(monkeypatch):
    model, _, _ = _model()

    def forbidden(*args, **kwargs):
        pytest.fail("unsupported public scope reached physical compilation")

    monkeypatch.setattr(_host_worlds, "compile_scene", forbidden)
    with pytest.raises(NotImplementedError, match="require_all"):
        SolverHostWorlds(model, require_all=True)
    builder = sim.ModelBuilder(world_keys=(17, 91))
    builder.add_urdf(Path(arm_host.__file__).with_name("arm.urdf"), world=17)
    with pytest.raises(ValueError, match="one robot"):
        SolverHostWorlds(builder.finalize())


def test_native_observations_are_detached_and_d_drive_subsets_use_global_slices():
    builder = sim.ModelBuilder(world_keys=(91, 17))
    path = Path(arm_host.__file__).with_name("arm.urdf")
    first = builder.add_urdf(path, world=91, actuated_joints=("slide",))
    second = builder.add_urdf(path, world=17, actuated_joints=())
    builder.set_drive(first, kp=0, kd=0, effort_limit=8)
    model = builder.finalize()
    control = model.control()
    control.set_joint_targets(first, feedforward=[0.2])
    assert model.world_drive_starts == (0, 1, 1)
    with SolverHostWorlds(model) as solver:
        a, out = model.state(), model.state()
        a, out, receipt = _advance(solver, a, out, control, 0.001)
        assert receipt.accepted == (True, True)
        np.testing.assert_array_equal(a.drive_effort, [0.0, 0.2, 0.0, 0.0])
        before = _capture(solver, 91)
        reading = solver.native_observation(91)
        array = reading.robots[91, 1].q
        array.shape = (1, 2)
        assert _capture(solver, 91) == before
        assert model.drive_slice(second) == slice(1, 1)


@pytest.mark.parametrize(
    "argument, storage, property_name",
    [("q", "_q", "target_q"), ("qd", "_qd", "target_qd"),
     ("feedforward", "_effort", "feedforward"), ("effort_limit", "_limit", "effort_limit")],
)
def test_host_command_validates_only_selected_drive_channels(argument, storage, property_name):
    model, handles, control = _model()
    packet = control.freeze()
    with pytest.raises(ValueError, match="finite"):
        control.set_joint_targets(handles[91], **{argument: [np.nan, 0.0]})
    assert control.freeze() is packet  # The normal Control entry stays atomic and strict.
    selected = prepare_host_world(model, 17)
    unselected = prepare_host_world(model, 91)
    values = np.array(getattr(packet, property_name), copy=True)
    values[model.drive_slice(handles[91]).start] = np.nan
    # Forge only the already-layout-checked packet layer to exercise the HOST
    # dispatch boundary. Never put a NaN through normal public Control setters.
    forged = replace(packet, **{storage: values.tobytes()})
    actual, expected = selected.command(forged), selected.command(packet)
    assert _owned_value(actual) == _owned_value(expected)
    with pytest.raises(ValueError, match="finite"):
        unselected.command(forged)
    limits = packet.effort_limit.copy()
    local = model.drive_slice(handles[17]).start
    limits[local] = model.drive_effort_limit[local] + 1.0
    with pytest.raises(ValueError, match="rating"):
        selected.command(replace(packet, _limit=limits.tobytes()))
