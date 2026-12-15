"""The same physical input and normalized command memory fully determine this policy."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import _panda_multiturn_policy
    return _panda_multiturn_policy


def measured(p, *, normal=(3., 5.), spin=.4, wrist=.2, goal=4*np.pi):
    return p.observation(wrist, -.8, [.012, .015], [.008, -.002], normal, 1.2, spin, goal)


def test_feedback_channels_and_two_independent_motor_readouts(module):
    p = module
    obs = measured(p)
    assert obs.shape == (len(p.FEATURES),)
    assert np.isfinite(obs).all() and (np.abs(obs) <= 1).all()
    assert obs[p.FEATURES.index("bilateral_normal")] == pytest.approx(np.tanh(3./8.))
    assert obs[p.FEATURES.index("finger_rate")] == pytest.approx(np.tanh(.006/.15))
    w = np.zeros((2, len(p.FEATURES)+len(p.MEMORY)))
    w[0, p.FEATURES.index("workpiece_rate")] = -2.
    w[1, p.FEATURES.index("bilateral_normal")] = 3.
    u = p.policy_action(w.ravel(), obs)
    assert -1. < u[0] < 0. and 0. < .0175*(u[1]+1.) < .035
    # Opposite spin changes the wrist command. Removing pad pressure changes
    # the finger output without requiring a direction or stage transition.
    v = p.policy_action(w.ravel(), measured(p, normal=(0., 0.), spin=-.4))
    assert v[0] == pytest.approx(-u[0]) and v[1] == 0.
    assert p.load_policy(json.loads(json.dumps(p.policy_payload(w.ravel())))).tolist() == w.ravel().tolist()


def test_previous_action_supports_distinct_return_paths_at_identical_pose(module):
    p = module
    inputs = (*p.FEATURES, *p.MEMORY)
    w = np.zeros((2, len(inputs)))
    w[0, inputs.index("previous_finger_command")] = -1.5
    w[1, inputs.index("previous_wrist_command")] = -1.5
    pose = measured(p)
    close_forward = p.policy_action(w.ravel(), pose, previous_action=[.8, -.7])
    open_backward = p.policy_action(w.ravel(), pose, previous_action=[-.8, .7])
    assert close_forward[0] > 0 > close_forward[1]
    np.testing.assert_allclose(open_backward, -close_forward)
    np.testing.assert_array_equal(p.policy_action(w.ravel(), pose), [0., 0.])
    with pytest.raises(ValueError, match="normalized"):
        p.policy_action(w.ravel(), pose, previous_action=[2., -1.])


def test_policy_batches_match_independent_worlds_and_preserve_bounds(module):
    p = module
    rng = np.random.default_rng(7)
    weights = rng.uniform(-5., 5., (3, p.PARAMETER_COUNT))
    q = rng.uniform(-2., 2., (3, 4))
    obs = measured(p, wrist=q)
    prev = rng.uniform(-1., 1., (3, 4, 2))
    actions = p.policy_action(weights, obs, prev)
    assert actions.shape == (3, 4, 2) and np.all(abs(actions) <= 1.)
    for i in range(len(weights)):
        for j in range(q.shape[1]):
            np.testing.assert_allclose(actions[i, j], p.policy_action(weights[i], measured(p, wrist=q[i,j]), prev[i,j]))
    with pytest.raises(ValueError, match="nonnegative"):
        measured(p, normal=[-1., 0.])
    with pytest.raises(ValueError, match="finite"):
        measured(p, spin=float("nan"))


def test_cem_uses_complete_training_panel_restarts_pending_and_freezes_evaluated_winner(module):
    p = module
    s = p.MultiturnSearch(seed=71, population=8, max_generations=2)
    c = s.ask()
    np.testing.assert_array_equal(c[0], np.zeros(p.PARAMETER_COUNT))
    np.testing.assert_array_equal(c, s.ask())
    assert (np.abs(c) <= p.PARAMETER_BOUND).all()
    clone = p.MultiturnSearch.restore(json.loads(json.dumps(s.snapshot())))
    np.testing.assert_array_equal(c, clone.ask())
    score = np.repeat(np.arange(len(c))[:, None], 2, axis=1)
    with pytest.raises(ValueError, match="only training"):
        s.tell(c, score, split="holdout")
    with pytest.raises(ValueError, match="complete outstanding"):
        s.tell(c[::-1], score, split="train")
    metrics = s.tell(c, score, split="train", train_ids=["t1", "t2"])
    assert metrics == clone.tell(c, score, split="train", train_ids=["t1", "t2"])
    assert metrics["physical_rollouts"] == 16 and metrics["winner_index"] == len(c)-1
    np.testing.assert_array_equal(p.load_policy(metrics["winner"]), c[-1])
    np.testing.assert_array_equal(s.last_winner, c[-1])
    c2 = s.ask()
    np.testing.assert_array_equal(c2, clone.ask())
    assert not np.array_equal(c2[0], c[0])
    with pytest.raises(ValueError, match="reset IDs"):
        s.tell(c2, score, split="train", train_ids=["t2", "t1"])
    s.tell(c2, np.ones_like(score), split="train", train_ids=["t1", "t2"])
    np.testing.assert_array_equal(s.mean, c2[0])
    with pytest.raises(ValueError, match="budget"):
        s.ask()
