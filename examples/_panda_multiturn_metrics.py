"""Score solved physics inputs of the dual-Panda screw task, independent of policy or phase.

The board frame's +Z defines positive right-handed spin and positive insertion.
At a pitch of +1.5 mm per turn, two positive part turns must advance the part
+3 mm relative to the board. A pad torque is signed torque ON the part about
that axis. Each input's solved contact loads belong to the interval beginning
at that input; differences use only pairs of recorded, consecutive endpoints.
"""

from collections.abc import Mapping
from os import PathLike

import numpy as np


TAU = 2.*np.pi
PITCH_M_PER_TURN = .0015
GOAL_TURNS = 2.
SHAPES = dict(board_xyz=(3,), board_rot=(3, 3), part_xyz=(3,), part_rot=(3, 3),
              right_hand_xyz=(3,), right_hand_rot=(3, 3), pad_normal_n=(2,), pad_torque_nm=(2,),
              pad_slip_m_s=(2,), jaw_m=(2,), wrist_rad=())


def _columns(trace, names):
    if isinstance(trace, Mapping):
        return {name: np.asarray(trace[name], dtype=float) for name in names}
    return {name: np.asarray([row[name] for row in trace], dtype=float) for name in names}


def _inputs(trace, dt, shapes=SHAPES):
    d = _columns(trace, ("time_s", *shapes))
    t = d["time_s"]
    if (not np.isfinite(dt) or dt <= 0 or t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all()
            or not np.allclose(np.diff(t), dt, rtol=.002, atol=1e-9)):
        raise ValueError("expected every consecutive measured physics input at dt")
    for name, shape in shapes.items():
        a = d[name]
        if a.shape != (len(t), *shape) or not np.isfinite(a).all():
            raise ValueError(f"invalid measured {name}")
        if name.endswith("_rot") and (not np.allclose(a.transpose(0, 2, 1) @ a, np.eye(3), atol=1e-4, rtol=0.)
                                      or not np.allclose(np.linalg.det(a), 1., atol=1e-4, rtol=0.)):
            raise ValueError(f"expected proper local-to-world rotation in {name}")
    if (d["pad_normal_n"] < 0.).any() or ("pad_slip_m_s" in d and (d["pad_slip_m_s"] < 0.).any()):
        raise ValueError("pad normal loads and tangential speed magnitudes must be nonnegative")
    return d


def _relative_turns(d):
    world_to_board = d["board_rot"].transpose(0, 2, 1)
    rel = world_to_board @ d["part_rot"]
    # Express the part's change from its own initial orientation in board axes.
    # The Z twist of a proper rotation is atan2(R10 - R01, R00 + R11).
    change = rel @ rel[0].T
    y, x = change[:, 1, 0]-change[:, 0, 1], change[:, 0, 0]+change[:, 1, 1]
    if np.any(np.hypot(x, y) < 1e-6):
        raise ValueError("screw-axis twist is undefined at this measured orientation")
    angle = np.unwrap(np.arctan2(y, x))
    if np.any(np.abs(np.diff(angle)) >= np.pi-1e-6):
        raise ValueError("ambiguous half-turn between adjacent physics inputs")
    part_local = (world_to_board @ (d["part_xyz"]-d["board_xyz"])[:, :, None])[:, :, 0]
    return (angle-angle[0])/TAU, part_local[:, 2]-part_local[0, 2]


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return zip(edges[::2], edges[1::2], strict=True)


def summarize_regrasps(trace, *, dt=.002):
    """Identify physical release, reverse wrist stroke, closure and renewed screw advance.

    Accepts a saved evaluation NPZ path, an opened NPZ, columns, or ordered
    step receipts. One interruption between sustained bilateral grasps can
    earn at most one event. This diagnostic never reads commands or phases.
    Command provenance is a separate property of the runner and its weights.
    """
    if isinstance(trace, (str, PathLike)):
        with np.load(trace, allow_pickle=False) as data:
            return summarize_regrasps(data, dt=dt)
    shapes = {key: SHAPES[key] for key in ("board_rot", "board_xyz", "part_rot", "part_xyz",
                                           "jaw_m", "wrist_rad", "pad_normal_n", "pad_torque_nm")}
    if hasattr(trace, "files"):  # Read only diagnostic fields from an open NPZ.
        trace = {key: trace[key] for key in ("time_s", *shapes)}
    d = _inputs(trace, dt, shapes)
    turns, _ = _relative_turns(d)
    time, wrist, jaw = d["time_s"], d["wrist_rad"], d["jaw_m"]
    normal, torque = d["pad_normal_n"], d["pad_torque_nm"]
    # Separate pressure thresholds prevent a tiny oscillation about one
    # threshold from repeatedly declaring a release and a new grasp.
    loaded_n, unloaded_n = .10, .02
    jaw_excursion_m, open_s, grasp_s = .001, .004, .004
    wrist_return_rad, drive_stroke_rad, positive_torque_nm = .08, .04, 1e-7
    new_turns = .002
    criteria = dict(min_loaded_each_pad_n=loaded_n, max_unloaded_each_pad_n=unloaded_n,
                    min_open_and_close_each_finger_m=jaw_excursion_m, min_measured_open_s=open_s,
                    min_bilateral_grasp_s=grasp_s, min_open_reverse_wrist_rad=wrist_return_rad,
                    min_driving_wrist_stroke_rad=drive_stroke_rad, min_positive_each_pad_nm=positive_torque_nm,
                    min_fresh_bilaterally_driven_turns=new_turns)
    loaded = np.all(normal >= loaded_n, axis=1)
    unloaded = np.all(normal <= unloaded_n, axis=1)
    drive = loaded[:-1] & (torque[:-1] > positive_torque_nm).all(1) & (np.diff(turns) > 0.)
    # Fresh intervals exclude retracing a lost angle and any unpowered new
    # record that the fingers merely touch after it has already been reached.
    high = np.maximum.accumulate(turns)
    fresh, dw = np.diff(high), np.diff(wrist)
    grips = [(a, b) for a, b in _runs(loaded) if (b-a)*dt >= grasp_s-1e-12]
    events = []
    for g, (a, b) in enumerate(grips):
        reload, end = grips[g+1] if g+1 < len(grips) else (len(time), len(time))
        if reload == b:
            continue
        gap = slice(b, reload)
        jaw_change = jaw[gap]-jaw[b-1]
        if not (np.any(normal[gap] <= unloaded_n) or np.any(jaw_change.min(1) >= jaw_excursion_m)):
            continue
        pre = slice(a, min(b, len(dw)))
        re = slice(reload, min(end, len(dw)))
        before_stroke = float(dw[pre][drive[pre]].sum())
        after_stroke = float(dw[re][drive[re]].sum())
        # Axis orientation is inferred from measured wrist movement while
        # the two pads actively turn the part. A reset can start at a limit
        # with no previous forward stroke, in which case the new grip suffices.
        stroke = before_stroke if abs(before_stroke) >= drive_stroke_rad else after_stroke
        sign = float(np.sign(stroke)) if abs(stroke) >= drive_stroke_rad else 0.
        open_mask = unloaded[gap] & (jaw_change.min(1) >= jaw_excursion_m)
        opening = return_start = return_end = None
        reverse = 0.
        for lo, hi in _runs(open_mask):
            lo, hi = lo+b, hi+b
            if (hi-lo-1)*dt < open_s-1e-12:
                continue
            if opening is None:
                opening = lo
            projected = sign*wrist[lo:hi]
            back = np.maximum.accumulate(projected)-projected
            j = int(np.argmax(back))
            if return_end is None or back[j] > reverse:
                reverse = float(back[j])
                return_start = lo+int(np.argmax(projected[:j+1]))
                return_end = lo+j
        closed = False
        credited, confirm, drive_at = 0., None, None
        direction_seen = abs(before_stroke) >= drive_stroke_rad
        if return_end is not None and reload < len(time):
            # Both pads must have closed from the same measured open pose.
            # Attribute progress only to the input wrench that drove that interval.
            reclosed = (jaw[return_end]-jaw[reload:end] >= jaw_excursion_m).all(1)
            closed = bool(reclosed.any())
            resumed_stroke = 0.
            for i in range(reload, min(end, len(dw))):
                if drive[i]:
                    resumed_stroke += dw[i]
                    direction_seen |= sign*resumed_stroke >= drive_stroke_rad
                if not reclosed[i-reload] or not drive[i]:
                    continue
                if drive_at is None:
                    drive_at = i
                credited += float(fresh[i])
                if credited >= new_turns and reverse >= wrist_return_rad and direction_seen:
                    confirm = i+1
                    break
        stop = confirm if confirm is not None else min(reload, len(time)-1)
        gates = dict(opened_and_unloaded=opening is not None, witnessed_drive_direction=bool(direction_seen),
                     reversed_while_open=reverse >= wrist_return_rad, reclosed_bilaterally=closed,
                     renewed_positive_bilateral_drive=drive_at is not None,
                     fresh_driven_progress=credited >= new_turns)
        events.append(dict(confirmed=confirm is not None, gates=gates,
                           last_grip_s=float(time[b-1]), release_input_s=float(time[b]),
                           open_s=float(time[opening]) if opening is not None else None,
                           wrist_return_start_s=float(time[return_start]) if return_start is not None else None,
                           wrist_return_end_s=float(time[return_end]) if return_end is not None else None,
                           wrist_return_rad=reverse, driving_wrist_sign=int(sign),
                           pre_release_driving_wrist_rad=before_stroke, resumed_driving_wrist_rad=after_stroke,
                           resumed_grasp_s=float(time[reload]) if reload < len(time) else None,
                           resumed_drive_input_s=float(time[drive_at]) if drive_at is not None else None,
                           confirmed_s=float(time[confirm]) if confirm is not None else None,
                           jaw_excursion_at_return_m=(jaw[return_end]-jaw[b-1]).tolist() if return_end is not None else None,
                           previous_high_turns=float(high[b]), fresh_driven_turns=credited,
                           rollback_from_release_turns=float(max(0., turns[b]-turns[b:stop+1].min())),
                           confirmed_net_turns=float(turns[confirm]) if confirm is not None else None))
    count = sum(e["confirmed"] for e in events)
    return dict(confirmed_count=count, unconfirmed_count=len(events)-count, events=events, criteria=criteria,
                dt_s=float(dt), candidate_definition="Interruption after a sustained measured bilateral grasp; "
                "first capture from an open reset is excluded.")


def _slips(d, turns, bilateral, driving, dt, slip_speed, slip_distance):
    # Two-pad pressure plus measured tangential speed at a pad contact. Confirm
    # actual hand/part or finger-relative movement over the same episode.
    speed = d["pad_slip_m_s"][:-1]
    slipping = bilateral & (speed.max(1) >= slip_speed)
    part_inv = d["part_rot"].transpose(0, 2, 1)
    hand_local = (part_inv @ (d["right_hand_xyz"]-d["part_xyz"])[:, :, None])[:, :, 0]
    hand_rot = part_inv @ d["right_hand_rot"]
    events = []
    for start, stop in _runs(slipping):
        distance = (speed[start:stop]*dt).sum(0)
        if distance.max() < slip_distance:
            continue
        window = slice(start, stop+1)
        offset = np.linalg.norm(hand_local[window]-hand_local[start], axis=1).max()
        relative_r = hand_rot[window] @ hand_rot[start].T
        rot = np.linalg.norm(relative_r-np.eye(3), axis=(1, 2))
        spin = 2.*np.arcsin(np.clip(rot.max()/(2.*np.sqrt(2.)), 0., 1.))
        jaw_motion = np.abs(d["jaw_m"][window]-d["jaw_m"][start]).max()
        if offset <= 1e-5 and spin <= 1e-3 and jaw_motion <= 1e-5:
            continue
        events.append(dict(start_index=int(start), end_index=int(stop), start_s=float(d["time_s"][start]),
                           end_s=float(d["time_s"][stop]), contact_travel_by_pad_m=distance.tolist(),
                           hand_in_part_translation_m=float(offset), hand_in_part_rotation_rad=float(spin),
                           measured_jaw_change_m=float(jaw_motion)))
    high = np.maximum.accumulate(np.maximum(0., turns))
    new_turns = np.diff(high)
    for i, event in enumerate(events):
        stop = event["end_index"]
        until = events[i+1]["start_index"] if i+1 < len(events) else len(driving)
        # A quieter, loaded, driving contact must push beyond the actual
        # pre-recovery record. Replaying the lost angle earns no recovery.
        recovered = np.flatnonzero(driving[stop:until] & ~slipping[stop:until]
                                   & (new_turns[stop:until] > 0.)
                                   & (high[stop+1:until+1] > high[stop]+1e-3))
        event["recovered"] = bool(len(recovered))
        event["recovery_input_s"] = float(d["time_s"][stop+recovered[0]]) if len(recovered) else None
    return events


def score_multiturn(trace, *, dt=.002, pitch_m_per_turn=PITCH_M_PER_TURN, turns=GOAL_TURNS,
                    turn_tolerance=.025, axial_tolerance_m=.00015, dwell_s=.100,
                    min_normal_n=1e-4, torque_resolution_nm=1e-7,
                    slip_speed_m_s=.005, slip_distance_m=.0002, slip_window_s=None):
    """Score a list of NativeMultiTurn.step receipts or an equivalent column mapping.

    Thresholds are in physical units. The final dwell stays inside the joint
    angular/axial target and travels at most 0.01 turn and 0.05 mm in total. The achieved
    pitch is checked against the actual relative pose throughout the path.
    """
    params = (pitch_m_per_turn, turns, turn_tolerance, axial_tolerance_m, dwell_s,
              min_normal_n, torque_resolution_nm, slip_speed_m_s, slip_distance_m)
    if not np.isfinite(params).all() or min(params) <= 0 or turn_tolerance >= turns:
        raise ValueError("expected positive finite measurement thresholds and a resolvable turn target")
    d = _inputs(trace, dt)
    t = d["time_s"]
    theta, z = _relative_turns(d)
    # A recorded multi-turn joint encoder is an independent check on winding
    # and sample aliasing. All scored orientation still comes from material FK.
    fields = trace if isinstance(trace, Mapping) else trace[0]
    encoder_error = None
    if "angle_rad" in fields:
        encoder = _columns(trace, ("angle_rad",))["angle_rad"]
        if encoder.shape != t.shape or not np.isfinite(encoder).all():
            raise ValueError("invalid measured screw encoder")
        encoder_error = float(np.abs((encoder-encoder[0])-theta*TAU).max())
        if encoder_error > 1e-3:
            raise ValueError("board-relative material winding disagrees with the measured screw joint")
    delta = np.diff(theta)
    residual = z-theta*pitch_m_per_turn
    normal, torque = d["pad_normal_n"][:-1], d["pad_torque_nm"][:-1]
    bilateral = (normal > min_normal_n).all(1)
    driving = bilateral & (torque.sum(1) > torque_resolution_nm) & (delta > 0.)
    high = np.minimum(np.maximum.accumulate(np.maximum(0., theta)), turns)
    # Partition new forward progress by revolution. Count each angular
    # region only on its first crossing even if regrasping backdrives the screw.
    transfer = []
    work = np.zeros(2)
    for rev in range(int(np.ceil(turns))):
        start, end = float(rev), min(float(rev+1), turns)
        fresh = np.diff(np.clip(high, start, end))
        driven = np.where(driving, fresh, 0.)
        positive_work = (np.where(torque > torque_resolution_nm, torque, 0.)*(driven*TAU)[:, None]).sum(0)
        work += positive_work
        transfer.append(dict(start_turn=start, end_turn=end, new_turns=float(fresh.sum()),
                             bilateral_loaded_turns=float(fresh[bilateral].sum()),
                             bilateral_driven_turns=float(driven.sum()), positive_work_by_pad_j=positive_work.tolist()))

    target_z = turns*pitch_m_per_turn
    # Include the sample just before the start of the requested time window.
    tail = max(0, int(np.searchsorted(t, t[-1]-dwell_s+1e-10, side="right"))-1)
    tail_theta, tail_z = theta[tail:], z[tail:]
    reached = (np.abs(tail_theta-turns) <= turn_tolerance) & (np.abs(tail_z-target_z) <= axial_tolerance_m)
    stable_turn_span, stable_axial_span = .01, .00005
    tail_turn_travel = float(np.abs(np.diff(tail_theta)).sum())
    tail_axial_travel = float(np.abs(np.diff(tail_z)).sum())
    events = _slips(d, theta, bilateral, driving, dt, slip_speed_m_s, slip_distance_m)
    window = None
    window_events = []
    if slip_window_s is not None:
        window = np.asarray(slip_window_s, dtype=float)
        if window.shape != (2,) or not np.isfinite(window).all() or window[1] <= window[0]:
            raise ValueError("expected a rising finite slip observation window")
        window_events = [e for e in events if window[0] <= e["start_s"] < window[1]]
    # Attribute measured work on new angular progress separately from the pad evidence.
    source_work = {}
    brake_events = None
    for key in ("other_contact_torque_nm", "passive_lead_torque_nm", "opposing_torque_applied_nm"):
        if key not in fields:
            continue
        measured = _columns(trace, (key,))[key]
        if measured.shape != t.shape or not np.isfinite(measured).all():
            raise ValueError(f"invalid measured torque channel {key}")
        source_work[key] = float((measured[:-1]*np.diff(high)*TAU).sum())
        if key == "opposing_torque_applied_nm" and window is not None:
            brake_events = [e for e in window_events if np.any(
                (np.abs(measured[e["start_index"]:e["end_index"]]) > torque_resolution_nm)
                & (t[e["start_index"]:e["end_index"]] < window[1]))]
    gates = dict(net_turn_target=bool(abs(theta[-1]-turns) <= turn_tolerance),
                 axial_target=bool(abs(z[-1]-target_z) <= axial_tolerance_m),
                 pitch_path=bool(np.max(np.abs(residual)) <= axial_tolerance_m),
                 bilateral_transfer=all(x["bilateral_driven_turns"] > 1e-6 and min(x["positive_work_by_pad_j"]) > 0.
                                        for x in transfer),
                 stable_endpoint=bool(t[-1]-t[tail] >= dwell_s-1e-8 and reached.all()
                                      and tail_turn_travel <= stable_turn_span and tail_axial_travel <= stable_axial_span))
    return dict(success=all(gates.values()), gates=gates, inputs=len(t), duration_s=float(t[-1]-t[0]),
                initial_wrist_rad=float(d["wrist_rad"][0]), net_turns=float(theta[-1]),
                forward_turns=float(np.maximum(delta, 0.).sum()), reverse_turns=float(np.maximum(-delta, 0.).sum()),
                maximum_turns=float(theta.max()), axial_advance_m=float(z[-1]),
                max_joint_vs_fk_angle_error_rad=encoder_error,
                pitch_error_m=float(residual[-1]), max_abs_pitch_error_m=float(np.max(np.abs(residual))),
                terminal_turn_span=float(np.ptp(tail_theta)), terminal_axial_span_m=float(np.ptp(tail_z)),
                terminal_total_turn_travel=tail_turn_travel, terminal_total_axial_travel_m=tail_axial_travel,
                bilateral_contact_s=float(bilateral.sum()*dt), bilateral_drive_work_j=work.tolist(),
                peak_normal_by_pad_n=normal.max(0).tolist(), min_torque_by_pad_nm=torque.min(0).tolist(),
                max_torque_by_pad_nm=torque.max(0).tolist(), peak_contact_slip_by_pad_m_s=d["pad_slip_m_s"].max(0).tolist(),
                other_signed_work_on_new_turns_j=source_work,
                transfer_by_turn=transfer, slip_events=events, recovered_slips=sum(e["recovered"] for e in events),
                slip_window_s=window.tolist() if window is not None else None,
                window_slip_events=len(window_events) if window is not None else None,
                window_recovered_slips=sum(e["recovered"] for e in window_events) if window is not None else None,
                window_measured_brake_recovered_slips=(sum(e["recovered"] for e in brake_events)
                                                       if brake_events is not None else None),
                criteria=dict(target_turns=turns, target_advance_m=target_z, pitch_m_per_turn=pitch_m_per_turn,
                              turn_tolerance=turn_tolerance, axial_tolerance_m=axial_tolerance_m, end_dwell_s=dwell_s,
                              max_terminal_total_turn_travel=stable_turn_span, max_terminal_total_axial_travel_m=stable_axial_span,
                              min_normal_n=min_normal_n, torque_resolution_nm=torque_resolution_nm,
                              slip_speed_m_s=slip_speed_m_s, slip_distance_m=slip_distance_m))


def compare_multiturn(driven, opened, *, dt=.002, **score_options):
    """Paired negative control with the original arm targets replayed and both jaw targets open."""
    pos = score_multiturn(driven, dt=dt, **score_options)
    neg = score_multiturn(opened, dt=dt, **score_options)
    names = ("time_s", "qpos", "qvel", "target", "jaw_m", "pad_normal_n", "wrist_rad",
             "board_xyz", "board_rot", "part_xyz", "part_rot", "right_hand_xyz", "right_hand_rot")
    a, b = _columns(driven, names), _columns(opened, names)
    for data in (a, b):
        n = len(data["time_s"])
        if data["target"].shape != (n, 16) or not np.isfinite(data["target"]).all():
            raise ValueError("expected sixteen actually submitted motor targets per control input")
        for key in ("qpos", "qvel"):
            if data[key].ndim != 2 or data[key].shape[0] != n or not np.isfinite(data[key]).all():
                raise ValueError("expected ordered full physical state rows in the control pair")
    same_states = all(np.array_equal(a[k][0], b[k][0]) for k in
                      ("qpos", "qvel", "wrist_rad", "jaw_m", "board_xyz", "board_rot",
                       "part_xyz", "part_rot", "right_hand_xyz", "right_hand_rot"))
    aligned = a["time_s"].shape == b["time_s"].shape and np.allclose(a["time_s"], b["time_s"], atol=1e-8, rtol=0.)
    same_arms = bool(aligned and np.array_equal(a["target"][:, :14], b["target"][:, :14]))
    physical_open = (b["jaw_m"].min(1) >= .0295) & (b["pad_normal_n"].min(1) <= neg["criteria"]["min_normal_n"])
    gates = dict(same_initial_state=same_states, aligned_inputs=bool(aligned), identical_arm_targets=same_arms,
                 commanded_open=bool((b["target"][:, 14:] >= .030).all()), measured_open=bool(physical_open.any()),
                 driven_success=pos["success"], open_did_not_reach_turn_target=bool(
                     neg["maximum_turns"] < neg["criteria"]["target_turns"]-neg["criteria"]["turn_tolerance"]))
    return dict(passed=all(gates.values()), gates=gates, driven=pos, opened=neg,
                net_turn_separation=pos["net_turns"]-neg["net_turns"],
                axial_advance_separation_m=pos["axial_advance_m"]-neg["axial_advance_m"])


def evaluate_multiturn_holdouts(traces_by_name, *, training_wrist_rad, dt=.002,
                                require_slip_recovery=False, wrist_tolerance_rad=.001, **score_options):
    """Evaluate supplied held-out physical trials; never fit a threshold or select the best trial."""
    train = np.atleast_1d(np.asarray(training_wrist_rad, dtype=float))
    if (train.ndim != 1 or not train.size or not np.isfinite(train).all() or not traces_by_name
            or not np.isfinite(wrist_tolerance_rad) or not 0. < wrist_tolerance_rad < np.pi):
        raise ValueError("expected measured training wrist starts, held-out trials and a positive angle resolution")
    trials, distinct = {}, []
    successes = recovered = 0
    for name, trace in traces_by_name.items():
        score = score_multiturn(trace, dt=dt, **score_options)
        wrist = score["initial_wrist_rad"]
        distance = np.abs((wrist-train + np.pi) % TAU - np.pi).min()
        shifted = bool(distance > wrist_tolerance_rad)
        if all(abs((wrist-other+np.pi) % TAU - np.pi) > wrist_tolerance_rad for other in distinct):
            distinct.append(wrist)
        ok = shifted and score["success"]
        successes += int(ok)
        recovered += int(ok and score["recovered_slips"] > 0)
        trials[name] = dict(score=score, min_wrist_change_from_training_rad=float(distance),
                            changed_initial_wrist=shifted)
    return dict(passed=successes == len(trials) and (not require_slip_recovery or recovered > 0),
                attempts=len(trials), successful_changed_starts=successes, distinct_initial_wrist_count=len(distinct),
                recovery_witnessed_trials=recovered, require_slip_recovery=require_slip_recovery, trials=trials)
