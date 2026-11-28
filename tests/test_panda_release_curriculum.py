"""Endpoint qualification, independent sources and inversion of the deployed motor command."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def release(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import _panda_release_curriculum
    return _panda_release_curriculum


def test_action_inverse_matches_actual_motor_limits_and_rejects_unreachable_blocks(release):
    prior = np.zeros((5, 16))
    prior[:, :14] = .3
    prior[:, 14:] = .02
    targets = np.broadcast_to(prior[:, None, :], (5, 8, 16)).copy()
    targets[:, :, 14:] = .035
    targets[0, :, 2] += np.linspace(0., .015, 8)
    targets[0, :, 14] -= np.linspace(.001, 0., 8)
    targets[1, -1, 0] += .021           # endpoint exceeds .02 rad action cap
    targets[2, 0, 14] -= .003           # endpoint possible, held approximation too coarse
    targets[3, -1, 15] = .036           # outside the absolute jaw range
    targets[4, 0, 2] -= .022            # physically large deviation hidden inside the block
    bounds = np.asarray([(-1., 1.)]*14 + [(0., .035)]*2)
    action, ok, arm_error, finger_error = release._action_labels(prior, targets, bounds)
    assert ok.tolist() == [True, False, False, False, False]
    np.testing.assert_allclose(prior[0, :14]+.02*action[0, :14], targets[0, -1, :14])
    np.testing.assert_allclose(.0175*(action[0, 14:]+1.), targets[0, -1, 14:])
    assert arm_error[0] == pytest.approx(.015) and finger_error[0] == pytest.approx(.001)


def test_real_pose_and_velocity_overlap_uses_sign_invariant_quaternions(release):
    q = np.zeros(23)
    q[19] = 1.
    v = np.zeros(22)
    refq, refv = q[None].copy(), v[None].copy()
    refq[:, 19] = -1.
    assert release._reference_distance(q, v, refq, refv) == (0., 0.)
    v[19] += .031
    pose, dynamic = release._reference_distance(q, v, refq, refv)
    assert pose == 0. and dynamic > 1.
    q[16] += .00026
    assert release._reference_distance(q, v, refq, refv)[0] > 1.


def test_seating_uses_actual_next_force_receipt_and_input_hand_position(release):
    n = 8
    a = dict(phase=np.full(n, "seat"), part_xyz=np.zeros((n, 3)), wrist_xyz=np.zeros((n, 3)),
             pad_forces=np.full((n, 2), 2.), pad_up_n=np.zeros(n), support_n=np.zeros(n), seat_n=np.ones(n),
             other_up_n=np.zeros(n), depth_m=np.full(n, .010), lateral_m=np.zeros(n), tilt_rad=np.zeros(n),
             hole_gap_m=np.zeros(n))
    a["pad_forces"][1, 1] = 0.
    a["seat_n"][2] = 0.
    a["hole_gap_m"][3] = -.001
    a["wrist_xyz"][3, 0] = .021
    a["depth_m"][4] = .006
    np.testing.assert_array_equal(release._eligible(a, 1.), [5, 6])


def test_unknown_recording_refused_before_training_or_evaluation(release, tmp_path):
    path = tmp_path / "closed.npz"
    path.write_bytes(b"unverified states")
    for training in (True, False):
        with pytest.raises(ValueError, match="unauthorized|independent CPU03"):
            release._source(path, None, None, 1., training=training)


def test_actual_closed_sources_disjoint_and_warm_start_is_actor_only(release):
    t = pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    d = Path(__file__).resolve().parents[1] / "artifacts/s4000-panda-grasp-insert-20261126"
    scene, train, heldout = (d / n for n in ("musa02-scene.xml", "musa02-closed.npz", "cpu03-closed.npz"))
    if not all(p.is_file() for p in (scene, train, heldout)):
        pytest.skip("recorded closed physical trajectories are absent from this checkout")
    bank = release.build_release_bank(scene, train, heldout)
    assert len(bank.train) == len(bank.holdout) == 12
    assert bank.manifest["holdout_min_train_or_demo_time_gap_s"] >= .1
    assert bank.manifest["nearest_pose_and_speed_resolutions"]["min"] > 1.
    assert set(row.state_id for row in bank.train).isdisjoint(row.state_id for row in bank.holdout)
    with pytest.raises(ValueError, match="unauthorized"):
        release.build_release_bank(scene, heldout, train)
    from _panda_full_assembly_ppo import AssemblyActorCritic
    policy = AssemblyActorCritic()
    before = {key: val.clone() for key, val in policy.state_dict().items()}
    audit = release.initialize_release_actor(policy, scene, train, epochs=1)
    assert audit["obs_dim"] == 85 and audit["samples"] > 0 and audit["trace_sha256"] == release.TRAIN_SHA
    for key, val in policy.state_dict().items():
        if not key.startswith("actor."):
            assert t.equal(val, before[key])
    assert any(not t.equal(val, before[key]) for key, val in policy.state_dict().items() if key.startswith("actor."))
