"""Measured regrasp evidence on short synthetic sensor traces, without a robot asset."""
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


DT = .002
TURNS = np.array([0., .01, .02, .03, .04, .039, .037, .035, .034, .033,
                  .033, .034, .038, .040, .045, .050, .051, .052])
WRIST = np.array([0., .06, .12, .18, .18, .16, .10, .04, -.02, -.04,
                  -.04, .02, .08, .14, .20, .26, .32, .38])


@pytest.fixture
def summarize(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"examples"))
    return import_module("_panda_multiturn_metrics").summarize_regrasps


def _zrot(angles):
    rot = np.tile(np.eye(3), (len(angles), 1, 1))
    rot[:, 0, 0] = rot[:, 1, 1] = np.cos(angles)
    rot[:, 1, 0], rot[:, 0, 1] = np.sin(angles), -np.sin(angles)
    return rot


def _trace(*, wrist=WRIST, turns=TURNS, repeats=1):
    t = np.arange(len(turns)*repeats)*DT
    world_board = _zrot(45.*t)
    angle = np.concatenate([turns+i*turns[-1] for i in range(repeats)])*(2.*np.pi)
    world_part = world_board @ _zrot(angle)
    xyz = np.zeros((len(t), 3))
    jaw, normal, torque = np.full((len(t), 2), .012), np.ones((len(t), 2)), np.full((len(t), 2), .01)
    for i in range(repeats):
        gap = slice(i*len(turns)+4, i*len(turns)+10)
        jaw[gap], normal[gap], torque[gap] = .019, 0., 0.
    return dict(time_s=t, board_xyz=xyz, board_rot=world_board, part_xyz=xyz,
                part_rot=world_part, right_hand_xyz=xyz, right_hand_rot=world_part,
                jaw_m=jaw, wrist_rad=np.concatenate([wrist+i*wrist[-1] for i in range(repeats)]),
                pad_normal_n=normal, pad_torque_nm=torque, pad_slip_m_s=np.zeros_like(normal))


@pytest.mark.parametrize("wrist_direction", [1., -1.])
def test_measured_regrasp_from_npz_or_rows(summarize, tmp_path, wrist_direction):
    trace = _trace(wrist=wrist_direction*WRIST)
    path = tmp_path/"heldout_trace.npz"
    np.savez_compressed(path, **trace)
    report = summarize(path)
    with np.load(path, allow_pickle=False) as stored:
        assert summarize(stored) == report
    rows = [{key: value[i] for key, value in trace.items()} for i in range(len(trace["time_s"]))]
    assert summarize(rows) == report
    assert report["confirmed_count"] == 1 and report["unconfirmed_count"] == 0
    event, = report["events"]
    assert all(event["gates"].values()) and event["driving_wrist_sign"] == wrist_direction
    assert event["wrist_return_rad"] == pytest.approx(.22)
    assert event["previous_high_turns"] == pytest.approx(.04)
    assert event["rollback_from_release_turns"] == pytest.approx(.007)
    assert event["confirmed_s"] == pytest.approx(14*DT)
    assert event["confirmed_net_turns"] > event["previous_high_turns"]
    assert event["fresh_driven_turns"] >= report["criteria"]["min_fresh_bilaterally_driven_turns"]


def test_short_pressure_chatter_does_not_split_one_open_return(summarize):
    d = _trace(repeats=2)
    # A one-input pressure pulse is too brief to establish a separate regrasp.
    # The remaining open samples still contain a full reverse stroke.
    d["pad_normal_n"][5] = 1.
    report = summarize(d)
    assert report["confirmed_count"] == 2 and report["unconfirmed_count"] == 0
    assert report["events"][0]["confirmed_s"] < report["events"][1]["open_s"]


def test_initially_parked_grasp_infers_direction_from_new_loaded_stroke(summarize):
    d = _trace()
    d["wrist_rad"][:4] = WRIST[4]
    d.pop("right_hand_rot")
    d.pop("pad_slip_m_s")
    event, = summarize(d)["events"]
    assert event["confirmed"] and event["driving_wrist_sign"] == 1
    assert event["pre_release_driving_wrist_rad"] == 0.
    assert event["confirmed_s"] > event["resumed_drive_input_s"]


@pytest.mark.parametrize("fault", [
    "one_finger_opens", "no_unload", "one_pad_stays_loaded", "no_reclosure", "no_return",
    "return_only_after_close", "no_positive_pair", "only_retraces", "coasts_past_high",
    "board_moves_alone", "ends_open", "starts_open",
])
def test_missing_physical_witness_never_confirms(summarize, fault):
    d = _trace()
    if fault == "one_finger_opens":
        d["jaw_m"][4:10, 1] = .012
    elif fault == "no_unload":
        d["pad_normal_n"][:] = 1.
    elif fault == "one_pad_stays_loaded":
        d["pad_normal_n"][4:10, 1] = 1.
    elif fault == "no_reclosure":
        d["jaw_m"][10:, 1] = .019
    elif fault == "no_return":
        d["wrist_rad"][4:10] = WRIST[4] + np.arange(6)*.05
    elif fault == "return_only_after_close":
        d["wrist_rad"][4:10] = WRIST[4]
    elif fault == "no_positive_pair":
        d["pad_torque_nm"][10:, 1] = -.001
    elif fault == "only_retraces":
        d = _trace(turns=np.minimum(TURNS, .04))
    elif fault == "coasts_past_high":
        d["pad_torque_nm"][13:16] = 0.
        d["pad_torque_nm"][16:] = .01  # Only .001 fresh turn afterwards.
    elif fault == "board_moves_alone":
        d["part_rot"] = d["board_rot"].copy()
    elif fault == "ends_open":
        d = {k: v[:10] for k, v in d.items()}
    else:
        d = {k: v[4:] for k, v in d.items()}
    report = summarize(d)
    assert report["confirmed_count"] == 0
    assert all(not x["confirmed"] for x in report["events"])


def test_missing_physics_tick_is_rejected(summarize):
    d = _trace()
    d["time_s"][6:] += DT
    with pytest.raises(ValueError, match="consecutive"):
        summarize(d)
