from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def ppo(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return import_module("_panda_full_assembly_ppo")


def test_relative_goal_motion_and_actual_joint_channels(ppo):
    t = ppo.torch
    eye = t.eye(3)[None]
    z = t.zeros(1, 3)
    # Translate the left hand (hole) while the right hand and pin stay together.
    past = ((z, eye), (z+1., eye), (z+1., eye))
    entry = t.tensor([[.02, 0., 0.]])
    poses = ((entry, eye), past[1], past[2])
    tip = t.tensor([[.01, .01, 0.]])
    q, v, target = t.zeros(1, 23), t.zeros(1, 22), t.zeros(1, 16)
    q[0, 14] = .0175
    v[0, 16] = .3
    initial = ppo.assembly_observation(past, q, v, target, tip_xyz=tip)
    now = ppo.assembly_observation(poses, q, v, target, tip_xyz=tip, previous_poses=past,
                                    previous_tip_xyz=tip, dt=.1)
    assert initial.shape == now.shape == (1, ppo.OBS_DIM)
    assert initial[0, 14] == pytest.approx(.5)
    assert initial[0, 48] == pytest.approx(1.)
    t.testing.assert_close(initial[:, -13:], t.zeros(1, 13))
    assert now[0, -1] == 1.
    # Right-hand/part channels unchanged; tip moved -.02 m in the hole frame.
    t.testing.assert_close(initial[:, 54:63], now[:, 54:63])
    t.testing.assert_close(now[:, 63:66], t.tensor([[-.1, .1, 0.]]))
    t.testing.assert_close(now[:, 78:81], t.tensor([[-2./3., 0., 0.]]))
    with pytest.raises(ValueError, match="positive elapsed"):
        ppo.assembly_observation(poses, q, v, target, tip_xyz=tip, previous_poses=past,
                                 previous_tip_xyz=tip, dt=0.)


def test_gae_distinguishes_success_timeout_and_unfinished_cut(ppo):
    t = ppo.torch
    # World 0 succeeds immediately. World 1 reaches a time limit on its
    # second decision. World 2 remains alive when the rollout buffer ends.
    active = t.tensor([[True, True, True], [False, True, True]])
    terminated = t.tensor([[True, False, False], [False, False, False]])
    truncated = t.tensor([[False, False, False], [False, True, False]])
    reward = t.tensor([[1., 0., 0.], [t.nan, 0., 0.]])
    value = t.tensor([[.2, 1., 1.], [t.nan, 2., 2.]])
    next_value = t.tensor([[t.nan, 2., 2.], [t.nan, 4., 6.]])
    a, returns = ppo.masked_gae(reward, value, next_value, active, terminated, truncated, gamma=.5, lam=1.)
    t.testing.assert_close(a, t.tensor([[.8, 0., .5], [0., 0., 1.]]))
    t.testing.assert_close(returns, t.tensor([[1., 1., 1.5], [0., 2., 3.]]))
    # Replacement episode after a timeout must not contribute to that earlier return.
    _, separate = ppo.masked_gae(t.tensor([[0.], [1.]]), t.zeros(2, 1), t.tensor([[4.], [0.]]),
                                  t.ones(2, 1, dtype=t.bool), t.tensor([[False], [True]]),
                                  t.tensor([[True], [False]]), gamma=.5, lam=1.)
    t.testing.assert_close(separate.flatten(), t.tensor([2., 1.]))
    with pytest.raises(ValueError, match="end flag"):
        ppo.masked_gae(reward, value, next_value, active, terminated & False, truncated, gamma=.5, lam=1.)


def test_ppo_reads_only_active_decisions_and_replays_log_density(ppo):
    t = ppo.torch
    generator = t.Generator().manual_seed(51)
    policy = ppo.AssemblyActorCritic()
    obs = t.randn(2, 2, ppo.OBS_DIM, generator=generator)
    with t.no_grad():
        seed = generator.get_state()
        action, raw, logp, value = policy.sample(obs, generator=generator)
        generator.set_state(seed)
        t.testing.assert_close(policy.sample(obs, generator=generator)[0], action)
        assert action.shape == (2, 2, 16) and bool((action.abs() <= 1.).all())
        t.testing.assert_close(policy.evaluate(obs, raw)[0], logp)
    active = t.tensor([[True, True], [False, True]])
    terminal = t.tensor([[True, False], [False, False]])
    cut = t.tensor([[False, False], [False, True]])
    # A post-success world has no samples, even if physical buffers are invalid.
    obs[1, 0] = raw[1, 0] = logp[1, 0] = value[1, 0] = t.nan
    records = dict(obs=obs, raw=raw, logp=logp, value=value, reward=t.tensor([[1., 0.], [t.nan, 0.]]),
                   next_value=t.tensor([[t.nan, value[1, 1].item()], [t.nan, .5]]),
                   active=active, terminated=terminal, truncated=cut)
    before_actor = policy.actor[-1].weight.detach().clone()
    before_critic = policy.critic[-1].weight.detach().clone()
    report = ppo.update_policy(policy, t.optim.Adam(policy.parameters(), lr=.001), records,
                               epochs=2, minibatch=2, generator=generator)
    assert (report["samples"], report["sample_visits"], report["optimizer_steps"]) == (3, 6, 4)
    assert t.isfinite(t.tensor(report["mean_gae_return"]))
    assert not t.equal(before_actor, policy.actor[-1].weight)
    assert not t.equal(before_critic, policy.critic[-1].weight)
