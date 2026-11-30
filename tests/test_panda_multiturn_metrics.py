"""Synthetic sensor sequences test the scorer's geometry and evidence contract."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def metrics(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"examples"))
    return import_module("_panda_multiturn_metrics")


DT = .01


def rz(angle):
    angle = np.asarray(angle)
    out = np.broadcast_to(np.eye(3), (*angle.shape, 3, 3)).copy()
    out[..., 0, 0] = out[..., 1, 1] = np.cos(angle)
    out[..., 1, 0], out[..., 0, 1] = np.sin(angle), -np.sin(angle)
    return out


def trace(turns=None, *, wrist=.2, moving_board=False):
    if turns is None:
        turns = np.r_[np.linspace(0., 2., 201), np.full(20, 2.)]
    n = len(turns)
    time = np.arange(n)*DT
    board = rz(2.*time) if moving_board else rz(np.zeros(n))
    if moving_board:
        # A tilted moving board changes every fixed-world principal-axis angle.
        tilt = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
        board = board @ tilt
    entry = np.stack((.1*time, -.2*time, .02*time), axis=1) if moving_board else np.zeros((n, 3))
    local = np.zeros((n, 3))
    local[:, 2] = .045+.0015*turns
    part = entry+(board@local[:, :, None])[:, :, 0]
    rotation = board @ rz(turns*2.*np.pi+2.7)
    return dict(time_s=time, board_xyz=entry, board_rot=board, part_xyz=part, part_rot=rotation,
                right_hand_xyz=part.copy(), right_hand_rot=rotation.copy(), qpos=np.zeros((n, 18)),
                qvel=np.zeros((n, 18)), target=np.zeros((n, 16)), jaw_m=np.full((n, 2), .012),
                wrist_rad=np.full(n, wrist), pad_normal_n=np.full((n, 2), 1.),
                pad_torque_nm=np.tile([.01, .012], (n, 1)), pad_slip_m_s=np.zeros((n, 2)))


def test_unwrap_two_relative_turns_and_positive_three_mm_on_moving_board(metrics):
    d = trace(moving_board=True)
    report = metrics.score_multiturn(d, dt=DT)
    assert report["success"]
    assert report["net_turns"] == pytest.approx(2.)
    assert report["axial_advance_m"] == pytest.approx(.003)
    assert report["reverse_turns"] == pytest.approx(0., abs=1e-12)
    np.testing.assert_allclose(report["bilateral_drive_work_j"], 4*np.pi*np.array([.01, .012]))
    assert len(report["transfer_by_turn"]) == 2
    assert not report["slip_events"]
    # Record-list and column mappings have the same physical timestamp convention.
    rows = [{k: v[i] for k, v in d.items()} for i in range(len(d["time_s"]))]
    assert metrics.score_multiturn(rows, dt=DT)["gates"] == report["gates"]


def test_board_only_rotation_wrong_pitch_and_wrong_sign_fail(metrics):
    still = trace(np.zeros(221), moving_board=True)
    assert abs(metrics.score_multiturn(still, dt=DT)["net_turns"]) < 1e-12
    wrong = trace()
    wrong["part_xyz"][:, 2] = 2*wrong["part_xyz"][0, 2]-wrong["part_xyz"][:, 2]
    s = metrics.score_multiturn(wrong, dt=DT)
    assert s["net_turns"] == pytest.approx(2.) and s["axial_advance_m"] == pytest.approx(-.003)
    assert not s["gates"]["pitch_path"] and not s["success"]
    delayed = trace()
    delayed["part_xyz"][:130, 2] = delayed["part_xyz"][0, 2]
    s = metrics.score_multiturn(delayed, dt=DT)
    assert s["gates"]["axial_target"] and not s["gates"]["pitch_path"]


def test_ratchet_cannot_sum_repeated_forward_motion_or_count_terminal_crossing(metrics):
    cycle = np.r_[np.linspace(0., .8, 41), np.linspace(.8, 0., 41)[1:]]
    d = trace(np.r_[np.tile(cycle, 4), np.zeros(15)])
    s = metrics.score_multiturn(d, dt=DT)
    assert s["forward_turns"] > 3. and s["reverse_turns"] > 3. and not s["success"]
    assert sum(x["bilateral_driven_turns"] for x in s["transfer_by_turn"]) == pytest.approx(.8)
    just_arrived = trace(np.linspace(0., 2., 201))
    assert not metrics.score_multiturn(just_arrived, dt=DT)["gates"]["stable_endpoint"]
    vibrating = trace(np.r_[np.linspace(0., 2., 201), np.tile([2.003, 1.997], 10)])
    assert not metrics.score_multiturn(vibrating, dt=DT)["gates"]["stable_endpoint"]


@pytest.mark.parametrize("fault", ["one_pad", "opposed_torque", "idle_second_pad", "torque_only_while_parked"])
def test_measured_torque_must_drive_both_turns_under_bilateral_load(metrics, fault):
    d = trace()
    if fault == "one_pad":
        d["pad_normal_n"][:, 1] = 0.
    elif fault == "opposed_torque":
        d["pad_torque_nm"] *= -1.
    elif fault == "idle_second_pad":
        d["pad_torque_nm"][:, 1] = 0.
    else:
        d["pad_torque_nm"][100:200] = 0.
    s = metrics.score_multiturn(d, dt=DT)
    assert s["gates"]["net_turn_target"] and not s["gates"]["bilateral_transfer"]


def test_slip_needs_loaded_measured_relative_motion_and_later_new_drive(metrics):
    d = trace()
    d["pad_slip_m_s"][40:60, 0] = .02
    # Reporting a slip-speed flag without any change in hand-to-part or
    # finger state does not establish a measurable slip episode.
    assert not metrics.score_multiturn(d, dt=DT)["slip_events"]
    d["right_hand_rot"][40:61] = d["right_hand_rot"][40]
    s = metrics.score_multiturn(d, dt=DT)
    assert len(s["slip_events"]) == s["recovered_slips"] == 1
    assert s["slip_events"][0]["recovery_input_s"] >= d["time_s"][60]
    assert metrics.score_multiturn(d, dt=DT, slip_window_s=(.35, .55))["window_recovered_slips"] == 1
    assert metrics.score_multiturn(d, dt=DT, slip_window_s=(.65, .85))["window_slip_events"] == 0
    d["opposing_torque_applied_nm"] = np.zeros_like(d["time_s"])
    assert metrics.score_multiturn(d, dt=DT, slip_window_s=(.35, .55))["window_measured_brake_recovered_slips"] == 0
    d["opposing_torque_applied_nm"][41:50] = -.1
    assert metrics.score_multiturn(d, dt=DT, slip_window_s=(.35, .55))["window_measured_brake_recovered_slips"] == 1
    d["pad_normal_n"][40:60, 0] = 0.
    assert not metrics.score_multiturn(d, dt=DT)["slip_events"]
    d["pad_normal_n"][40:60, 0] = 1.
    d["pad_torque_nm"][60:] = 0.
    assert metrics.score_multiturn(d, dt=DT)["recovered_slips"] == 0


def test_heldout_wrist_and_matched_open_control(metrics):
    driven = trace(wrist=-.42)
    opened = trace(np.zeros(221), wrist=-.42)
    opened["target"][:, 14:] = .035
    opened["jaw_m"][1:] = .035
    opened["pad_normal_n"][1:] = 0.
    pair = metrics.compare_multiturn(driven, opened, dt=DT)
    assert pair["passed"]
    opened["target"][30, 7] += .01
    assert not metrics.compare_multiturn(driven, opened, dt=DT)["gates"]["identical_arm_targets"]
    fixed = trace()
    fixed["target"][:, 14:] = fixed["jaw_m"][:] = .035
    fixed["pad_normal_n"][:] = 0.
    assert not metrics.compare_multiturn(driven, fixed, dt=DT)["gates"]["open_did_not_reach_turn_target"]
    options = dict(training_wrist_rad=[.2, .7], dt=DT)
    s = metrics.evaluate_multiturn_holdouts({"held": driven}, **options)
    assert s["passed"] and s["distinct_initial_wrist_count"] == 1
    assert not metrics.evaluate_multiturn_holdouts({"held": driven}, require_slip_recovery=True, **options)["passed"]
    assert not metrics.evaluate_multiturn_holdouts({"old": trace(wrist=.2+2*np.pi)}, **options)["passed"]


def test_missing_physics_tick_refused(metrics):
    d = trace()
    d["time_s"][10:] += DT
    with pytest.raises(ValueError, match="consecutive"):
        metrics.score_multiturn(d, dt=DT)


def test_optional_measured_encoder_exposes_an_aliased_full_turn(metrics):
    d = trace()
    d["angle_rad"] = np.unwrap(np.arctan2(d["part_rot"][:, 1, 0], d["part_rot"][:, 0, 0]))
    assert metrics.score_multiturn(d, dt=DT)["max_joint_vs_fk_angle_error_rad"] < 1e-10
    d["angle_rad"][50:] += 2*np.pi
    with pytest.raises(ValueError, match="winding"):
        metrics.score_multiturn(d, dt=DT)
