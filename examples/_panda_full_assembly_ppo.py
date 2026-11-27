"""State-only assembly policy and masked PPO on resident Torch tensors.

The collector consumes sixteen normalized actions using the existing joint
and finger servo limits. Neither the reset family nor a controller phase is
part of the observation. Policies trained with this schema start from scratch.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from _panda_ppo_reach import _mm, _mv
from _panda_pickup_rl_actor import _rotvec


SCHEMA = "dual-panda-full-assembly-ppo-v1"
OBS_DIM = 85
ACTION_DIM = 16


def _relative_frames(poses, tip_xyz):
    (entry, entry_r), (hand, hand_r), (grasp, part_r) = poses
    count = len(entry)
    for xyz, rot in poses:
        if xyz.shape != (count, 3) or rot.shape != (count, 3, 3):
            raise ValueError("expected three batched position/rotation pairs")
    if tip_xyz.shape != (count, 3):
        raise ValueError("expected one measured pin tip per world")
    hand_inv = hand_r.transpose(-1, -2)
    entry_inv = entry_r.transpose(-1, -2)
    return ((_mv(hand_inv, grasp-hand), _mm(hand_inv, part_r)),
            (_mv(entry_inv, tip_xyz-entry), _mm(entry_inv, part_r)))


def assembly_observation(poses, q, v, target, *, tip_xyz, previous_poses=None, previous_tip_xyz=None, dt=None):
    """Read the accepted state and servo memory into [world,85] observations.

    poses gives (assembly entry, hand grasp center, part grasp center). Each is
    (world position, local-to-world rotation). Relative twists use consecutive
    measured relative poses over their elapsed seconds. At reset their slots
    and validity bit are zero, while measured generalized velocities remain.
    """
    n = len(q)
    if q.shape != (n, 23) or v.shape != (n, 22) or target.shape != (n, 16):
        raise ValueError("expected qpos[23], qvel[22] and sixteen servo targets per world")
    if (previous_poses is None) != (previous_tip_xyz is None):
        raise ValueError("previous relative pose requires all three frames and the pin tip")
    if previous_poses is not None and (dt is None or not math.isfinite(dt) or dt <= 0.):
        raise ValueError("previous poses require positive elapsed simulation time")
    frames = _relative_frames(poses, tip_xyz)
    channels = [q[:, :14]/math.pi, q[:, 14:16]/.035,
                (target[:, :14]-q[:, :14])/.5, (target[:, 14:16]-q[:, 14:16])/.035,
                v[:, :14]/2., v[:, 14:16]/.2, v[:, 16:19]/.3, v[:, 19:22]/2.]
    for offset, rotation in frames:
        channels.extend((offset/.1, rotation[:, :, :2].reshape(n, 6)))
    if previous_poses is None:
        channels.append(q.new_zeros((n, 13)))
    else:
        previous = _relative_frames(previous_poses, previous_tip_xyz)
        for (offset, rotation), (old_offset, old_rotation) in zip(frames, previous, strict=True):
            spin = _rotvec(torch, _mm(rotation, old_rotation.transpose(-1, -2))) / dt
            channels.extend(((offset-old_offset)/(.3*dt), spin/2.))
        channels.append(q.new_ones((n, 1)))
    return torch.cat(channels, dim=-1)


def _network(outputs):
    return nn.Sequential(nn.Linear(OBS_DIM, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, outputs))


class AssemblyActorCritic(nn.Module):
    """Free joint policy. Its squashed Gaussian can select any in-range target."""

    def __init__(self):
        super().__init__()
        self.actor = _network(ACTION_DIM)
        self.critic = _network(1)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), -1.))
        nn.init.uniform_(self.actor[-1].weight, -.003, .003)
        nn.init.zeros_(self.actor[-1].bias)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    def _statistics(self, mean, raw):
        log_std = self.log_std.clamp(-5., 1.)
        base = -.5*((raw-mean)*torch.exp(-log_std)).square() - log_std - .5*math.log(2.*math.pi)
        log_jacobian = 2.*(math.log(2.)-raw-F.softplus(-2.*raw))
        logp = (base-log_jacobian).sum(-1)
        # We regularize the unsquashed Gaussian entropy (as in pickup PPO).
        entropy = (log_std+.5*math.log(2.*math.pi*math.e)).sum()
        return logp, entropy

    def sample(self, obs, deterministic=False, generator=None):
        mean = self.actor(obs)
        if deterministic:
            raw = mean
        else:
            noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
            raw = mean + self.log_std.clamp(-5., 1.).exp()*noise
        logp, _ = self._statistics(mean, raw)
        return raw.tanh(), raw, logp, self.value(obs)

    def evaluate(self, obs, raw):
        logp, entropy = self._statistics(self.actor(obs), raw)
        return logp, entropy, self.value(obs)


@torch.no_grad()
def masked_gae(reward, value, next_value, active, terminated, truncated, *, gamma, lam):
    """GAE at policy decision cadence. active marks world alive at decision entry.

    next_value is evaluated on that transition's real successor, before any
    reset. True terminals get no bootstrap. Time limits and the rollout edge
    bootstrap from the successor, but do not inherit advantages across resets.
    """
    if reward.ndim != 2 or min(reward.shape) < 1:
        raise ValueError("expected nonempty [decisions, worlds] reward")
    for channel in (value, next_value, active, terminated, truncated):
        if channel.shape != reward.shape or channel.device != reward.device:
            raise ValueError("GAE channels must share shape and device")
    if any(channel.dtype != torch.bool for channel in (active, terminated, truncated)):
        raise ValueError("active/terminated/truncated channels must be boolean")
    if not (0. <= gamma <= 1. and 0. <= lam <= 1.):
        raise ValueError("gamma and lambda must be in [0,1]")
    ended = terminated | truncated
    if (bool(((ended & ~active) | (terminated & truncated)).any())
            or bool((active[:-1] & ~active[1:] & ~ended[:-1]).any())):
        raise ValueError("end flag must identify the final active transition")
    if bool((active & (~torch.isfinite(reward) | ~torch.isfinite(value)
                       | (~terminated & ~torch.isfinite(next_value)))).any()):
        raise ValueError("nonfinite active reward, value or bootstrap")
    delta = torch.where(active, reward-value, 0.) + gamma*torch.where(active & ~terminated, next_value, 0.)
    continuation = active & ~ended
    adv = torch.empty_like(value)
    carry = torch.zeros_like(value[-1])
    for step in range(len(reward)-1, -1, -1):
        carry = delta[step] + gamma*lam*torch.where(continuation[step], carry, 0.)
        adv[step] = carry
    return adv, torch.where(active, value+adv, 0.)


def update_policy(policy, optimizer, records, *, epochs=3, minibatch=256, gamma=.99, lam=.95,
                  clip=.15, entropy_weight=.001, generator=None):
    """Train on active world-decisions only. generator, if supplied, lives on the policy device."""
    if (type(epochs) is not int or epochs < 1 or type(minibatch) is not int or minibatch < 1
            or not 0. < clip < 1. or not math.isfinite(entropy_weight) or entropy_weight < 0.):
        raise ValueError("invalid PPO epochs, minibatch, clip or entropy weight")

    def read(key):
        source = records[key]
        channel = source if isinstance(source, torch.Tensor) else torch.stack(source)
        return channel.detach()

    obs, raw, old_logp = (read(k) for k in ("obs", "raw", "logp"))
    reward, value, next_value = (read(k) for k in ("reward", "value", "next_value"))
    active, terminated, truncated = (read(k) for k in ("active", "terminated", "truncated"))
    if (obs.shape != (*reward.shape, OBS_DIM) or raw.shape != (*reward.shape, ACTION_DIM)
            or old_logp.shape != reward.shape or len({x.device for x in (obs, raw, old_logp, reward)}) != 1
            or reward.device != policy.log_std.device):
        raise ValueError("observation, action, log density and policy must share rollout shape and device")
    invalid_sample = (~torch.isfinite(obs).all(-1) | ~torch.isfinite(raw).all(-1) | ~torch.isfinite(old_logp))
    if bool((active & invalid_sample).any()):
        raise ValueError("nonfinite active PPO sample")
    advantage, returns = masked_gae(reward, value, next_value, active, terminated, truncated, gamma=gamma, lam=lam)
    obs = obs.flatten(0, 1)
    raw = raw.flatten(0, 1)
    old_logp = old_logp.flatten()
    ids = torch.nonzero(active.flatten(), as_tuple=False).flatten()
    if not len(ids):
        raise ValueError("PPO requires at least one active decision")
    advantage = advantage.flatten()[ids]
    returns = returns.flatten()[ids]
    if len(ids) > 1:
        advantage = (advantage-advantage.mean())/advantage.std(unbiased=False).clamp_min(1e-8)
    totals = reward.new_zeros((5,))
    steps = 0
    for _ in range(epochs):
        order = torch.randperm(len(ids), device=ids.device, generator=generator)
        for group in order.split(minibatch):
            selected = ids[group]
            logp, entropy, estimate = policy.evaluate(obs[selected], raw[selected])
            change = logp-old_logp[selected]
            ratio = change.exp()
            a = advantage[group]
            policy_loss = -torch.minimum(ratio*a, ratio.clamp(1.-clip, 1.+clip)*a).mean()
            value_loss = (estimate-returns[group]).square().mean()
            loss = policy_loss + .5*value_loss - entropy_weight*entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                kl = (ratio-1.-change).mean()
                clipped = ((ratio-1.).abs() > clip).to(ratio.dtype).mean()
                totals += len(group)*torch.stack((policy_loss, value_loss, entropy, kl, clipped))
            steps += 1
    visits = len(ids)*epochs
    measured = (totals / visits).cpu().tolist()
    names = ("policy_loss", "value_loss", "base_gaussian_entropy", "approx_kl", "clip_fraction")
    return dict(samples=len(ids), sample_visits=visits, optimizer_steps=steps,
                mean_gae_return=float(returns.mean()), **dict(zip(names, measured, strict=True)))
