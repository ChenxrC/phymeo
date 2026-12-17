"""Receipt evidence and impossible combinations, without running any solver."""

from dataclasses import FrozenInstanceError, replace
from enum import StrEnum
from math import inf, nan

import numpy as np
import pytest

from phymeo.sim._receipt import CommitStamp, StepReceipt, StepStatus, WorldProgress, WorldStatus


def progress(world_status, *, world=17, runtime="solver-a", generation=0, epoch=None, **changes):
    full = world_status is WorldStatus.FULL_FRAME
    partial = world_status is WorldStatus.PARTIAL_SUBSTEP
    unknown = world_status is WorldStatus.UNKNOWN
    stamp = CommitStamp(runtime, world, generation, 11 if full else 10, 11 if full else 10)
    if epoch is not None:
        stamp = replace(stamp, epoch=epoch)
    values = dict(
        stamp=stamp,
        start_tick=10,
        completed_substeps=None if unknown else (2 if full or partial else 0),
        status=world_status,
        advanced_dt=None if unknown else (0.001 if full or partial else 0.0),
        reset_required=partial or unknown,
    )
    values.update(changes)
    return WorldProgress(**values)


def test_public_status_names_are_string_enums():
    assert issubclass(WorldStatus, StrEnum)
    assert issubclass(StepStatus, StrEnum)
    assert {item.value for item in WorldStatus} == {
        "FULL_FRAME",
        "REJECTED",
        "NOT_ATTEMPTED",
        "PARTIAL_SUBSTEP",
        "UNKNOWN",
    }
    assert {item.value for item in StepStatus} == {"ACCEPTED", "REJECTED", "PARTIAL", "UNKNOWN"}


def test_stamp_preserves_all_identity_dimensions_and_is_immutable():
    stamp = CommitStamp("solver-a", 17, 2, 100, 10)
    for field, value in (
        ("runtime_id", "solver-b"),
        ("world_key", 18),
        ("generation", 3),
        ("epoch", 101),
        ("tick", 11),
    ):
        assert replace(stamp, **{field: value}) != stamp
    with pytest.raises(FrozenInstanceError):
        stamp.epoch = 101


@pytest.mark.parametrize("runtime", ["", " ", " padded", "padded ", None, 1])
def test_invalid_runtime_identity_is_rejected(runtime):
    with pytest.raises(ValueError, match="runtime_id"):
        CommitStamp(runtime, 17, 0, 0, 0)


@pytest.mark.parametrize("field", ["world_key", "generation", "epoch", "tick"])
@pytest.mark.parametrize("value", [-1, True, np.bool_(False), 1.0, "1", None])
def test_invalid_stamp_counters_are_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        replace(CommitStamp("solver-a", 17, 0, 0, 0), **{field: value})


def test_full_frame_and_slot_order_are_derived_from_world_progress():
    a = progress(WorldStatus.FULL_FRAME, world=19, generation=3, epoch=22)
    b = progress(WorldStatus.FULL_FRAME, world=17, generation=1, epoch=105)
    receipt = StepReceipt((a, b))
    assert receipt.status is StepStatus.ACCEPTED
    assert receipt.worlds == (19, 17)
    assert receipt.acceptance_known
    assert receipt.accepted == (True, True)
    assert receipt.epoch == (22, 105)
    assert receipt.advanced_dt == (0.001, 0.001)
    assert receipt.reset_required == (False, False)
    assert a.last_committed_stamp is a.stamp
    assert a.end_tick == 11
    assert a.world_key == 19


def test_known_batch_failure_preserves_completed_and_unattempted_worlds():
    receipt = StepReceipt(
        (
            progress(WorldStatus.FULL_FRAME, world=17, reset_required=True),
            progress(WorldStatus.REJECTED, world=18, reset_required=True),
            progress(WorldStatus.NOT_ATTEMPTED, world=19, reset_required=True),
        ),
        reason="world 18 failed; adapter requires a full reset",
    )
    assert receipt.status is StepStatus.PARTIAL
    assert receipt.acceptance_known
    assert receipt.accepted == (True, False, False)
    assert tuple(item.end_tick for item in receipt.progress) == (11, 10, 10)
    assert receipt.advanced_dt == (0.001, 0.0, 0.0)
    assert receipt.reset_required == (True, True, True)
    assert receipt.progress[2].status is WorldStatus.NOT_ATTEMPTED


@pytest.mark.parametrize(
    "statuses",
    [
        (WorldStatus.REJECTED,),
        (WorldStatus.NOT_ATTEMPTED,),
        (WorldStatus.REJECTED, WorldStatus.NOT_ATTEMPTED),
    ],
)
def test_no_known_advancement_is_rejected(statuses):
    receipt = StepReceipt(tuple(progress(status, world=i) for i, status in enumerate(statuses)))
    assert receipt.status is StepStatus.REJECTED
    assert receipt.acceptance_known
    assert not any(receipt.accepted)
    assert all(dt == 0.0 for dt in receipt.advanced_dt)


def test_partial_substeps_do_not_publish_a_new_whole_frame():
    item = progress(WorldStatus.PARTIAL_SUBSTEP, completed_substeps=3, advanced_dt=0.0003)
    receipt = StepReceipt((item,))
    assert receipt.status is StepStatus.PARTIAL
    assert receipt.acceptance_known
    assert receipt.accepted == (False,)
    assert receipt.advanced_dt == (0.0003,)
    assert item.last_committed_stamp.tick == item.start_tick == item.end_tick == 10
    assert item.completed_substeps == 3


def test_unknown_overrides_aggregate_but_preserves_confirmed_world_evidence():
    confirmed = progress(WorldStatus.FULL_FRAME, world=17)
    uncertain = progress(WorldStatus.UNKNOWN, world=18, completed_substeps=1)
    receipt = StepReceipt((confirmed, uncertain, progress(WorldStatus.NOT_ATTEMPTED, world=19)))
    assert receipt.status is StepStatus.UNKNOWN
    assert not receipt.acceptance_known
    assert receipt.accepted == (True, False, False)
    assert receipt.progress[0] is confirmed
    assert receipt.progress[1].last_committed_stamp == uncertain.stamp
    assert receipt.epoch == (11, 10, 10)
    assert receipt.advanced_dt == (0.001, None, 0.0)
    assert receipt.progress[1].completed_substeps == 1


def test_unknown_count_and_unmeasured_full_frame_count_stay_unavailable():
    assert progress(WorldStatus.UNKNOWN).completed_substeps is None
    assert progress(WorldStatus.FULL_FRAME, completed_substeps=None).completed_substeps is None


@pytest.mark.parametrize("status", list(WorldStatus))
@pytest.mark.parametrize("dt", [-0.1, nan, inf, -inf, True, "0.01"])
def test_nonphysical_or_mistyped_advancement_is_rejected(status, dt):
    with pytest.raises(ValueError, match="advanced_dt"):
        progress(status, advanced_dt=dt)


@pytest.mark.parametrize(
    "status,changes",
    [
        (WorldStatus.FULL_FRAME, {"advanced_dt": 0.0}),
        (WorldStatus.FULL_FRAME, {"advanced_dt": None}),
        (WorldStatus.FULL_FRAME, {"completed_substeps": 0}),
        (WorldStatus.REJECTED, {"advanced_dt": 0.001}),
        (WorldStatus.REJECTED, {"advanced_dt": None}),
        (WorldStatus.REJECTED, {"completed_substeps": 1}),
        (WorldStatus.NOT_ATTEMPTED, {"completed_substeps": None}),
        (WorldStatus.NOT_ATTEMPTED, {"advanced_dt": 0.001}),
        (WorldStatus.PARTIAL_SUBSTEP, {"advanced_dt": 0.0}),
        (WorldStatus.PARTIAL_SUBSTEP, {"completed_substeps": 0}),
        (WorldStatus.PARTIAL_SUBSTEP, {"completed_substeps": None}),
        (WorldStatus.UNKNOWN, {"advanced_dt": 0.0}),
        (WorldStatus.UNKNOWN, {"advanced_dt": 0.001}),
    ],
)
def test_impossible_progress_combinations_are_rejected(status, changes):
    with pytest.raises(ValueError):
        progress(status, **changes)


@pytest.mark.parametrize("status", list(WorldStatus))
def test_tick_cannot_claim_a_different_number_of_committed_frames(status):
    item = progress(status)
    for tick in (9, 12):
        with pytest.raises(ValueError, match="committed tick"):
            replace(item, stamp=replace(item.stamp, tick=tick))
    wrong_tick = 10 if status is WorldStatus.FULL_FRAME else 11
    with pytest.raises(ValueError, match="committed tick"):
        replace(item, stamp=replace(item.stamp, tick=wrong_tick))


@pytest.mark.parametrize(
    "field,value",
    [
        ("start_tick", -1),
        ("start_tick", True),
        ("start_tick", 10.0),
        ("completed_substeps", -1),
        ("completed_substeps", False),
        ("completed_substeps", 1.5),
    ],
)
def test_progress_counters_are_validated(field, value):
    with pytest.raises(ValueError, match=field):
        progress(WorldStatus.FULL_FRAME, **{field: value})


@pytest.mark.parametrize(
    "changes",
    [
        {"stamp": object()},
        {"status": "FULL_FRAME"},
        {"reset_required": 1},
    ],
)
def test_progress_requires_typed_evidence(changes):
    with pytest.raises(TypeError):
        progress(WorldStatus.FULL_FRAME, **changes)


def test_published_frame_retains_eager_receipt_fields_and_pickle():
    import pickle
    from dataclasses import asdict

    rows = tuple(progress(WorldStatus.FULL_FRAME, world=k, completed_substeps=None) for k in (1, 7))
    receipt = StepReceipt._from_published_frame(tuple(row.stamp for row in rows), 0.001)
    expected = StepReceipt(rows)
    assert receipt.status == StepStatus.ACCEPTED and receipt.accepted == (True, True)
    assert pickle.loads(pickle.dumps(receipt)) == expected
    assert asdict(receipt) == asdict(expected)
    assert receipt.progress is receipt.progress


def test_empty_duplicate_and_mixed_runtime_receipts_are_rejected():
    with pytest.raises(ValueError, match="at least one"):
        StepReceipt(())
    with pytest.raises(ValueError, match="world more than once"):
        StepReceipt((progress(WorldStatus.REJECTED), progress(WorldStatus.FULL_FRAME)))
    with pytest.raises(ValueError, match="runtime"):
        StepReceipt(
            (
                progress(WorldStatus.FULL_FRAME, world=17, runtime="solver-a"),
                progress(WorldStatus.FULL_FRAME, world=18, runtime="solver-b"),
            )
        )
    with pytest.raises(TypeError, match="WorldProgress"):
        StepReceipt((object(),))
    with pytest.raises(TypeError, match="reason"):
        StepReceipt((progress(WorldStatus.REJECTED),), reason=17)


def test_receipt_owns_progress_and_nested_contact_diagnostics():
    items = [progress(WorldStatus.REJECTED)]
    diagnostics = {
        "contacts": {"status": "overflow", "required_contacts": 8, "capacity": 4},
        "last_success": {"source_epoch": 9, "normal": np.array([0.0, 0.0, 1.0])},
        "residual": nan,
        "messages": ["current output invalid"],
    }
    receipt = StepReceipt(items, diagnostics=diagnostics)
    items.clear()
    diagnostics["contacts"]["required_contacts"] = 0
    diagnostics["last_success"]["normal"][:] = 99
    diagnostics["messages"].clear()
    exposed = receipt.diagnostics
    assert receipt.worlds == (17,)
    assert exposed["contacts"]["required_contacts"] == 8
    assert exposed["last_success"]["source_epoch"] == 9
    np.testing.assert_array_equal(exposed["last_success"]["normal"], [0.0, 0.0, 1.0])
    assert np.isnan(exposed["residual"])
    assert exposed["messages"] == ["current output invalid"]
    exposed["contacts"]["status"] = "success"
    exposed["last_success"]["normal"][:] = 0
    assert receipt.diagnostics["contacts"]["status"] == "overflow"
    np.testing.assert_array_equal(receipt.diagnostics["last_success"]["normal"], [0, 0, 1])
    with pytest.raises(FrozenInstanceError):
        receipt.reason = "rewritten"
    with pytest.raises(FrozenInstanceError):
        receipt.progress[0].advanced_dt = 1.0
