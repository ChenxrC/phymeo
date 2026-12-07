"""V04/V05 contract cases. Readbacks here are adapter fixtures, not a physics solve."""

from copy import copy

import numpy as np
import pytest

from phymeo import sim
from phymeo.sim._publication import FramePublisher, HostFrame, KnownRejection


def make_model():
    builder = sim.BuilderIdentity()
    arm = sim.AssetHandle(builder, 17, 0, "arm")
    record = sim.AssetRecord({}, "arm.urdf", "a" * 64, 3, 2, (1,), (0,))
    instance = sim.ModelInstance(arm, record, [0, 2, 4], [0, 0], [5], [1], [12])
    return sim.Model(builder, (17,), (instance,)), arm


def observed(q, time, tick):
    return HostFrame(np.array(q, dtype=float), np.array([2.0, -1.0]), time, tick)


def forbidden(*args):
    pytest.fail("invalid call entered backend")


def initial_readback(model):
    return HostFrame(model.initial_q, model.initial_qd, 0.0, 0)


def test_held_control_packet_owns_inputs_and_failed_edits_are_atomic():
    model, arm = make_model()
    control = model.control()
    seed = control.freeze()
    np.testing.assert_array_equal(seed.target_q, [2.0])
    np.testing.assert_array_equal(seed.effort_limit, [12.0])
    assert seed.world_keys == (17,)
    assert seed.world_slice(17) == slice(0, 1)
    q, effort = np.array([3.0]), np.array([1.5])
    control.set_joint_targets(arm, q=q, feedforward=effort)
    packet = control.freeze()
    q[:] = effort[:] = 0
    packet.target_q.shape = (1, 1)
    assert packet.target_q.tolist() == [3.0]
    assert packet.feedforward.tolist() == [1.5]
    assert packet.target_qd.tolist() == [0.0]
    with pytest.raises(ValueError):
        packet.feedforward.flags.writeable = True
    _, wrong_arm = make_model()
    for handle, bad in [(arm, [np.nan]), (arm, [1, 2]), (wrong_arm, [0])]:
        with pytest.raises(ValueError):
            control.set_joint_targets(handle, q=[7.0], qd=[1.0], feedforward=bad)
    assert control.freeze() is packet
    control.set_joint_targets(arm, q=[8.0])
    assert packet.target_q.tolist() == [3.0]
    assert control.freeze().feedforward.tolist() == [1.5]
    control.set_joint_targets(arm, qd=[0.5], effort_limit=[6.0])
    control.set_joint_targets(arm, feedforward=[2.5])
    assert control.freeze().target_q.tolist() == [8.0]
    assert control.freeze().target_qd.tolist() == [0.5]
    assert control.freeze().feedforward.tolist() == [2.5]
    assert control.freeze().effort_limit.tolist() == [6.0]


def test_first_input_validation_has_no_side_effects_and_snapshots_are_owned():
    model, _ = make_model()
    other, _ = make_model()
    p = FramePublisher(model)
    a, out, u = model.state(), model.state(), model.control()
    assert not np.shares_memory(a.joint_q, out.joint_q)
    snap = a.snapshot()
    snap.joint_q[:] = -1
    assert a.joint_q.tolist() == [0.0, 2.0, 4.0]
    for bad in (a, other.state()):
        with pytest.raises(ValueError):
            p.apply(a, bad, u, 1e-3, forbidden)
    with pytest.raises(ValueError):
        p.apply(a, out, other.control(), 1e-3, forbidden)
    for bad_dt in (0, -1, True, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            p.apply(a, out, u, bad_dt, forbidden)
    with pytest.raises(ValueError):
        out.copy_from(other.state())
    assert a.stamps == out.stamps == ()
    assert out.snapshot().joint_q.tolist() == [0, 2, 4]


def test_publication_authority_copy_reset_and_run_boundaries():
    model, _ = make_model()
    p, other = FramePublisher(model), FramePublisher(model)
    a, b, u = model.state(), model.state(), model.control()
    frame = observed([3, 4, 5], 0.25, 1)
    first = p.apply(a, b, u, 0.25, lambda packet, dt: frame)
    assert first.status is sim.StepStatus.ACCEPTED and first.accepted == (True,)
    assert first.worlds == (17,)
    assert b.time == (0.25,) and b.stamps[0] == first.progress[0].stamp
    frame.q[0] = 222
    assert b.joint_q[0] == 3.0
    clone = model.state()
    clone.copy_from(b)
    assert clone.stamps == b.stamps and clone.joint_q.tolist() == [3, 4, 5]
    assert not np.shares_memory(clone.joint_q, b.joint_q)
    for invalid in (a, clone, copy(b)):
        with pytest.raises(ValueError):
            p.apply(invalid, model.state(), u, 0.25, forbidden)

    c, d = model.state(), model.state()
    other.apply(c, d, u, 0.25, lambda *_: observed([5, 6, 7], 0.25, 1))
    assert d.epoch == b.epoch and d.stamps != b.stamps
    for wrong_in, wrong_out in ((d, a), (b, d)):
        with pytest.raises(ValueError):
            p.apply(wrong_in, wrong_out, u, 0.25, forbidden)
    with pytest.raises(ValueError):
        b.copy_from(d)
    second = p.apply(b, a, u, 0.25, lambda *_: observed([8, 9, 10], 0.5, 2))
    assert second.epoch == (2,) and a.joint_q.tolist() == [8, 9, 10]
    saved = a.snapshot()
    old_stamp = saved.stamps[0]
    fresh = p.reset(lambda: initial_readback(model))
    assert fresh.epoch == (0,) and fresh.stamps[0].generation == old_stamp.generation + 1
    with pytest.raises(ValueError):
        p.apply(a, model.state(), u, 0.25, forbidden)
    with pytest.raises(ValueError):
        p.apply(fresh, b, u, 0.25, forbidden)
    p.apply(fresh, model.state(), u, 0.25, lambda *_: observed([3, 4, 5], 0.25, 1))
    assert saved.stamps == (old_stamp,) and saved.joint_q.tolist() == [8, 9, 10]
    assert other.apply(d, c, u, 0.25, lambda *_: observed([9, 8, 7], 0.5, 2)).accepted == (True,)


def test_copy_into_the_authorized_carrier_cannot_promote_the_copied_data():
    model, _ = make_model()
    p = FramePublisher(model)
    a, b, u = model.state(), model.state(), model.control()
    p.apply(a, b, u, 0.25, lambda *_: observed([3, 4, 5], 0.25, 1))
    b.copy_from(a)
    assert b.epoch == (0,)
    with pytest.raises(ValueError):
        p.apply(b, model.state(), u, 0.25, forbidden)


def test_known_refusal_retries_from_same_frame_and_keeps_output():
    model, arm = make_model()
    p = FramePublisher(model)
    a, b, u = model.state(), model.state(), model.control()

    def reject(packet, dt):
        u.set_joint_targets(arm, q=[13.0])
        assert packet.target_q.tolist() == [2.0]
        raise KnownRejection("joint limit")

    r = p.apply(a, b, u, 0.5, reject)
    assert r.status is sim.StepStatus.REJECTED and r.reason == "joint limit"
    assert r.acceptance_known and r.advanced_dt == (0.0,) and r.reset_required == (False,)
    assert a.epoch == (0,) and b.stamps == ()
    r = p.apply(a, b, u, 0.5, lambda *_: observed([1, 2, 3], 0.5, 1))
    assert r.accepted == (True,) and b.epoch == (1,)


@pytest.mark.parametrize("failure", ["exception", "tick", "time", "dtype", "nonfinite", "shape"])
def test_unknown_result_preserves_publications_and_requires_recovery(failure):
    model, _ = make_model()
    p = FramePublisher(model)
    a, b, u = model.state(), model.state(), model.control()
    p.apply(a, b, u, 0.25, lambda *_: observed([3, 4, 5], 0.25, 1))
    before = a.snapshot()

    def ambiguous(packet, dt):
        if failure == "exception":
            raise RuntimeError("lost readback")
        q = np.array([4.0, 5.0, 6.0])
        if failure == "dtype":
            q = q.astype(np.float32)
        elif failure == "nonfinite":
            q[0] = np.nan
        elif failure == "shape":
            q = q[:1]
        return HostFrame(
            q, np.zeros(2), 0.25 if failure == "time" else 0.5, 3 if failure == "tick" else 2
        )

    r = p.apply(b, a, u, 0.25, ambiguous)
    assert r.status is sim.StepStatus.UNKNOWN and not r.acceptance_known
    assert r.reset_required == (True,) and r.advanced_dt == (None,)
    assert a.stamps == before.stamps and np.array_equal(a.joint_q, before.joint_q)
    assert b.epoch == (1,) and b.joint_q.tolist() == [3, 4, 5]
    with pytest.raises(RuntimeError):
        p.apply(b, a, u, 0.25, forbidden)
    assert p.reset(lambda: initial_readback(model)).stamps[0].generation == 1


def test_unconfirmed_reset_keeps_old_generation_and_locks_out_further_steps():
    model, _ = make_model()
    p = FramePublisher(model)
    a, b, u = model.state(), model.state(), model.control()
    p.apply(a, b, u, 0.25, lambda *_: observed([3, 4, 5], 0.25, 1))
    original = b.snapshot()

    def faulty_reset():
        with pytest.raises(RuntimeError):
            p.apply(b, a, u, 0.25, forbidden)
        return HostFrame(np.zeros(3), np.zeros(2), 0.0, 0)

    with pytest.raises(ValueError, match="initial coordinates"):
        p.reset(faulty_reset)
    assert b.stamps == original.stamps and b.joint_q.tolist() == [3, 4, 5]
    with pytest.raises(RuntimeError):
        p.apply(b, a, u, 0.25, forbidden)
    fresh = p.reset(lambda: initial_readback(model))
    assert fresh.stamps[0].generation == original.stamps[0].generation + 1
