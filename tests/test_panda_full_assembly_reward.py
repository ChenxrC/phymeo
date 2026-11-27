"""Full assembly requires a measured release and uninterrupted, independently loaded seat."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def runtime(monkeypatch):
    t = pytest.importorskip("torch")
    mj = pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import _panda_full_assembly_reward as assembly
    return t, mj, assembly


def inputs(t, assembly, worlds):
    eye = t.eye(3).repeat(worlds, 1, 1)
    entry = t.zeros(worlds, 3)
    part = entry.clone()
    part[:, 2] = .010 - .029
    q = t.zeros(worlds, 23)
    q[:, 19] = 1.
    q[:, 14:16] = .030
    loads = {k: t.zeros(worlds) for k in assembly.LOAD_KEYS}
    loads["seat_up_n"][:] = 1.
    return dict(poses=((entry, eye.clone()), (part.clone(), eye.clone()), (part, eye.clone())),
                qpos=q, qvel=t.zeros(worlds, 22), action=t.zeros(worlds, 16), ctrl=t.zeros(worlds, 16), loads=loads)


def contact(row, indices, value):
    for key in ("hand_normal_n", "pad_peak_n", "foreign_normal_n"):
        row["loads"][key][indices] = value


def test_shallow_and_seated_unreleased_resets_require_continuous_real_release(runtime):
    t, _, assembly = runtime
    # 0 actual initial hand contact with a shallow insertion, 1 initially seated
    # and held, 2 empty hand, 3 hand stays put as pin and board translate,
    # 4 seat but no nearby hand, 5 pad recontacts halfway through the dwell.
    n = 6
    row = inputs(t, assembly, n)
    (entry, _), (hand, _), (part, _) = row["poses"]
    r = assembly.FullAssemblyReward(t, 1., .010)
    r.reset(n, "cpu")
    contact(row, [0, 1, 3, 4, 5], .2)
    row["qpos"][:, 14:16] = .01
    part[0, 2] -= .005
    hand[0] = part[0]
    hand[4, 0] += .050
    _, first = r.step(tick=0, **row)
    assert first["seat_witness"].tolist() == [False, True, False, True, False, True]
    part[0, 2] += .005
    hand[0] = part[0]
    r.step(tick=1, **row)
    row["qpos"][:, 14:16] = .030
    contact(row, slice(None), 0.)
    hand[[0, 1, 2, 5], 0] += .050
    part[3, 0] += .050
    entry[3, 0] += .050
    awarded = []
    for k in range(2, 24):
        contact(row, 5, .2 if k == 8 else 0.)
        reward, info = r.step(tick=k, **row)
        awarded.append(reward)
        if k == 11:
            assert not info["new_success"].any()
        if k == 12:
            assert info["new_success"].tolist() == [True, True, False, False, False, False]
        if k == 19:
            assert info["new_success"].tolist() == [False, False, False, False, False, True]
    assert t.stack(awarded).sum(0).tolist() == [1., 1., 0., 0., 0., 1.]
    assert not info["withdrawn"][3]


@pytest.mark.parametrize("fault", ["shallow", "too_deep", "lateral", "tilt", "fast", "closed",
                                   "weak_seat", "other_board_load", "foreign_normal",
                                   "foreign_vertical", "unsafe_gap", "external", "invalid"])
def test_rejects_incomplete_or_unsafe_trials(runtime, fault):
    t, _, assembly = runtime
    row = inputs(t, assembly, 1)
    (entry, _), (hand, _), (part, rot) = row["poses"]
    r = assembly.FullAssemblyReward(t, 1., .05)
    r.reset(1, "cpu")
    contact(row, 0, .2)
    r.step(tick=0, **row)
    hand[:, 2] += .060
    contact(row, 0, 0.)
    loads = row["loads"]
    if fault == "shallow":
        part[:, 2] -= .004
    elif fault == "too_deep":
        part[:, 2] += .004
    elif fault == "lateral":
        part[:, 0] += .001
    elif fault == "tilt":
        a = math.radians(3)
        rot[:] = t.tensor([[math.cos(a), 0., math.sin(a)], [0., 1., 0.], [-math.sin(a), 0., math.cos(a)]])
        part[:] = entry - .029 * rot[:, :, 2]
        part[:, 2] += .010
    elif fault == "fast":
        row["qvel"][:, 16] = .009
    elif fault == "closed":
        row["qpos"][:, 14] = .011
    elif fault == "weak_seat":
        loads["seat_up_n"][:] = .79
    elif fault == "other_board_load":
        loads["other_board_up_n"][:] = .06
    elif fault == "foreign_normal":
        loads["foreign_normal_n"][:] = .06
    elif fault == "foreign_vertical":
        loads["foreign_abs_up_n"][:] = .06
    elif fault == "unsafe_gap":
        loads["hole_gap_m"][:] = -.00071
    elif fault == "external":
        loads["part_noncontact_max_abs"][:] = .001
    elif fault == "invalid":
        loads["hole_gap_m"][:] = float("nan")
    for tick in range(1, 6):
        reward, info = r.step(tick=tick, **row)
        assert not reward.any() and not info["success"].any()
        if fault in {"unsafe_gap", "external", "invalid"}:
            assert not info["safe"].any()
            # Safety/validity is an episode condition, even after valid inputs resume.
            loads["hole_gap_m"].zero_()
            loads["part_noncontact_max_abs"].zero_()


def test_withdrawn_hand_unloaded_shoulder_restarts_dwell_and_unseated_pin_loses_witness(runtime):
    t, _, assembly = runtime
    row = inputs(t, assembly, 2)
    _, (hand, _), (part, _) = row["poses"]
    r = assembly.FullAssemblyReward(t, 1., .025)
    r.reset(2, "cpu")
    contact(row, slice(None), .2)
    r.step(tick=0, **row)
    contact(row, slice(None), 0.)
    hand[:, 2] += .050
    for tick in range(1, 4):
        _, info = r.step(tick=tick, **row)
    assert info["withdrawn"].tolist() == [True, True]
    assert info["dwell_s"].tolist() == pytest.approx([.050, .050])
    row["loads"]["seat_up_n"].zero_()
    part[1, 2] -= .005
    _, info = r.step(tick=4, **row)
    assert info["seat_witness"].tolist() == [True, False]
    assert info["holding"].tolist() == [False, False]
    assert info["dwell_s"].tolist() == [0., 0.]
    row["loads"]["seat_up_n"].fill_(1.)
    part[1, 2] += .005
    # The hand stays 50 mm away. Only the pin that stayed geometrically
    # seated can complete a fresh four-interval support window.
    for tick in range(5, 10):
        reward, info = r.step(tick=tick, **row)
        assert info["dwell_s"].tolist() == pytest.approx([.025*(tick-5), 0.])
        assert reward.tolist() == [float(tick == 9), 0.]


def test_costs_tick_order_and_reset(runtime):
    t, _, assembly = runtime
    row = inputs(t, assembly, 1)
    row["action"].fill_(1.)
    row["qvel"][:, :16] = 2.
    row["ctrl"].fill_(3.)
    r = assembly.FullAssemblyReward(t, 1., .01, action_cost=.2, velocity_cost=.1, effort_cost=.5)
    r.reset(1, "cpu")
    reward, _ = r.step(tick=0, **row)
    assert reward.item() == pytest.approx(-.01 * (.2 + .1 * 4 + .5 * 9))
    for tick in [0, 2]:
        with pytest.raises(ValueError, match="contiguous"):
            r.step(tick=tick, **row)
    r.reset(1, "cpu")
    _, info = r.step(tick=0, **row)
    assert info["dwell_s"].item() == 0. and not info["hand_contact_seen"].item()


def test_native_and_resident_contact_attribution(runtime, monkeypatch):
    t, mj, assembly = runtime
    from _panda_grasp_insert_scene import build_scene

    model = mj.MjModel.from_xml_string(build_scene().xml)
    reader = assembly.NativeAssemblyLoads(model)
    wall, shoulder, shaft, fork, handle, pad = [model.geom(n).id for n in
        ("board_wall_0", "part_shoulder", "assembly_pin", "pickup_rail_left", "part_handle", "right_left_pad")]
    # The second row carries a pure lateral normal of 10 N on the shaft.
    # Reversed geom order, inactive wall penetration, and tangential foreign
    # support all need to survive the shared contact-frame convention.
    pairs = [(wall, shoulder), (shaft, wall), (handle, fork), (pad, handle), (wall, shaft)]
    wrench = np.array([[.7, 1., 0.], [10., 0., 0.], [.3, -.2, 0.], [.4, .1, 0.], [99., 99., 0.]])
    frame = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    n = len(pairs)
    slot_ids = np.array([[i, 0, *pair] for i, pair in enumerate(pairs)], np.int32)
    gaps = [-.0001, -.0002, -.001, -.001, -.0008]
    contacts = [SimpleNamespace(geom=pair, dist=gap, efc_address=i if i < n-1 else -1, frame=frame)
                for i, (pair, gap) in enumerate(zip(pairs, gaps, strict=True))]
    data = SimpleNamespace(ncon=n, contact=contacts, qfrc_actuator=np.zeros(model.nv),
                           qfrc_applied=np.zeros(model.nv), xfrc_applied=np.zeros((model.nbody, 6)))
    def native_force(model, data, i, dest):
        dest[:] = 0.
        dest[:3] = wrench[i]
    monkeypatch.setattr(mj, "mj_contactForce", native_force)
    native = reader.sample(data)
    expected = dict(seat_up_n=1., other_board_up_n=0., foreign_normal_n=.7, foreign_abs_up_n=.3,
                    hand_normal_n=.4, pad_peak_n=.4, hole_gap_m=-.0008, part_noncontact_max_abs=0.)
    assert native == pytest.approx(expected)
    data.qfrc_applied[16] = -.4
    assert reader.sample(data)["part_noncontact_max_abs"] == .4

    class View:
        def __init__(self, a):
            self.a, self.shape, self.dtype = a, a.shape, a.dtype
        def copy_to_torch(self, dst):
            dst.copy_(t.from_numpy(self.a))

    arrays = dict(counts=np.array([[n, n-1, n-1], [0, 0, 0]], np.int32),
                  contact_map=np.full((2, n, 3), -1, np.int32), normal_rows=np.zeros((2, n, 32), np.float32),
                  contact_wrench=np.full((2, n, 6), np.nan, np.float32))
    # Deliberately permute the compact slots. No-contact world's dirty pads
    # and inactive detection's unwritten wrench must contribute zero force.
    for col, slot in enumerate((1, 4, 2, 0, 3)):
        active = slot != 4
        arrays["contact_map"][0, col] = [slot, col if active else -1, int(active)]
        arrays["normal_rows"][0, slot, 2] = gaps[slot]
        arrays["normal_rows"][0, slot, 12:21] = frame.ravel()
        if active:
            arrays["contact_wrench"][0, col, :3] = wrench[slot]
    bank = SimpleNamespace(contact_buffers=lambda: {"slot_ids": slot_ids, **{k: View(a) for k, a in arrays.items()}})
    resident = assembly.ResidentAssemblyLoads(t, model, bank, "cpu")
    measured = resident.read()
    for key, value in expected.items():
        assert measured[key].tolist() == pytest.approx([value, 0.])
    arrays["contact_map"][0, 1, 0] = -2
    measured = resident.read()
    assert all(t.isnan(value[0]) and value[1] == 0 for value in measured.values())
