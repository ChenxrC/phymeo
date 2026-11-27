"""Full-assembly motor rollouts on one resident MUSA batch."""

from collections import Counter

import numpy as np
import torch

from _panda_full_assembly_ppo import assembly_observation
from _panda_full_assembly_reward import FullAssemblyReward, ResidentAssemblyLoads
from _panda_grasp_insert_scene import TIP_Z
from _panda_pickup_rl_musa import _transport
from _panda_ppo_reach import ReachTask
from panda_pickup_from_reach import DT, KD, KP
from panda_pickup_musa_compare import handoff_reset
from phymeo.backends.mujoco_runtime import MuJoCoRuntime


class AssemblyFrames:
    def __init__(self, model, device):
        self.fk = ReachTask(torch, model, device)
        hole, entry = model.site("assembly_hole"), model.site("assembly_entry")
        part, tip = model.site("part_grasp_center"), model.site("assembly_pin_tip")
        for a, b in ((hole, entry), (part, tip)):
            if (int(a.bodyid[0]) != int(b.bodyid[0]) or not np.array_equal(a.quat, [1., 0., 0., 0.])
                    or not np.array_equal(a.quat, b.quat)):
                raise ValueError("unexpected fixed assembly site frames")
        if not np.allclose(tip.pos-part.pos, [0., 0., TIP_Z], atol=1e-12, rtol=0):
            raise ValueError("pin tip differs from reward geometry")
        self.offset = torch.as_tensor(entry.pos-hole.pos, dtype=torch.float32, device=device)

    def read(self, q):
        (hole, rot), hand, part = self.fk.poses(q)
        entry = (hole + (rot*self.offset).sum(-1), rot)
        return (entry, hand, part), part[0]+part[1][:, :, 2]*TIP_Z


@torch.no_grad()
def rollout(compiled, batch, policy, *, decisions, repeat, cache, training):
    model = compiled.mj_model
    device = next(policy.parameters()).device
    if device.type != "musa" or model.opt.timestep != DT or min(decisions, repeat) < 1:
        raise ValueError("resident assembly requires MUSA and the declared 2 ms physical step")
    worlds = len(batch.rows)
    keys = tuple(range(worlds))
    initial = {i: handoff_reset(row) for i, row in enumerate(batch.rows)}

    def tensor(values):
        return torch.as_tensor(np.asarray(values).copy(), dtype=torch.float32, device=device)

    target = tensor([s.target for s in batch.rows])
    joint_limits = model.jnt_range[model.actuator_trnid[:, 0]].copy()
    joint_limits[:14] += [.001, -.001]
    lo, hi = tensor(joint_limits.T)
    effort_limits = model.actuator_ctrlrange.copy()
    effort_limits[14:] = np.clip(effort_limits[14:], -20., 20.)
    elo, ehi = tensor(effort_limits.T)
    kp, kd = tensor(KP), tensor(KD)
    frames = AssemblyFrames(model, device)
    records = {k: [] for k in ("obs", "raw", "logp", "value", "reward", "active", "terminated",
                                "truncated", "next_value")} if training else {}
    alive = torch.ones(worlds, device=device, dtype=torch.bool)
    won = torch.zeros_like(alive)
    invalid = torch.zeros_like(alive)
    returns = torch.zeros_like(alive, dtype=torch.float32)
    ever = {k: won.clone() for k in ("hand_contact_seen", "seat_witness", "withdrawn", "holding")}
    count = torch.zeros_like(alive, dtype=torch.int32)
    with MuJoCoRuntime(compiled, mode="musa", initial_states=initial, world_keys=keys, cache_root=cache,
                       contact_capacity=64, constraint_capacity=256) as runtime, runtime.musa_resident() as bank:
        buffers = bank.reset()
        meta = bank.report()
        if ("S4000" not in meta["device_name"] or meta["device_index"] != device.index
                or bank.world_keys != keys):
            raise RuntimeError("unexpected GPU or resident world ordering")
        q, v, ctrl = [torch.empty(buffers[k].shape, dtype=torch.float32, device=device)
                      for k in ("qpos", "qvel", "ctrl")]
        bias = torch.zeros_like(v)
        bias[:, :16] = tensor([s.bias for s in batch.rows])
        buffers["qpos"].copy_to_torch(q)
        buffers["qvel"].copy_to_torch(v)
        if (not torch.equal(q[:, :23], tensor([initial[i].q for i in keys])) or
                not torch.equal(v[:, :22], tensor([initial[i].v for i in keys]))):
            raise RuntimeError("resident initial state differs from reset bank")
        reader = ResidentAssemblyLoads(torch, model, bank, device)
        reward = FullAssemblyReward(torch, reader.weight_n, DT)
        reward.reset(worlds, device)
        poses, tip = frames.read(q[:, :23])
        obs = assembly_observation(poses, q[:, :23], v[:, :22], target, tip_xyz=tip)
        begin = bank.report()
        for i in range(decisions):
            active = alive
            count += active.to(count.dtype)
            prev_poses, prev_tip = poses, tip
            action, raw, logp, value = policy.sample(obs, deterministic=not training)
            proposed = torch.cat((target[:, :14]+.02*action[:, :14], .0175*(action[:, 14:]+1.)), 1)
            target = torch.where(active[:, None], proposed.clamp(lo, hi), target)
            amount = torch.zeros_like(returns)
            for j in range(repeat):
                effort = kp*(target-q[:, :16])-kd*v[:, :16]+bias[:, :16]
                ctrl.copy_(effort.clamp(elo, ehi))
                buffers["ctrl"].copy_from_torch(ctrl)
                try:
                    buffers = bank.step()
                except RuntimeError as exc:
                    raise RuntimeError(f"assembly rollout rejected at physics input {i*repeat+j}: {exc}") from exc
                step, info = reward.step(poses=poses, qpos=q[:, :23], qvel=v[:, :22],
                                         action=action, ctrl=ctrl, loads=reader.read(), tick=i*repeat+j)
                invalid |= alive & ~info["valid"]
                amount += torch.where(alive, step, 0.)
                for key in ever:
                    ever[key] |= alive & info[key]
                won |= alive & info["new_success"]
                alive = alive & info["safe"] & ~info["success"]
                buffers["qpos"].copy_to_torch(q)
                buffers["qvel"].copy_to_torch(v)
                buffers["entry_bias"].copy_to_torch(bias)
                poses, tip = frames.read(q[:, :23])
            next_obs = assembly_observation(poses, q[:, :23], v[:, :22], target, tip_xyz=tip,
                                            previous_poses=prev_poses, previous_tip_xyz=prev_tip, dt=repeat*DT)
            returns += amount
            if training:
                values = dict(obs=obs, raw=raw, logp=logp, value=value, reward=amount, active=active,
                              terminated=active & ~alive, truncated=alive & (i == decisions-1),
                              next_value=policy.value(next_obs))
                for key, val in values.items():
                    records[key].append(val)
            obs = next_obs
            if decisions >= 100 and (i+1) % 100 == 0:
                print(f"decision {i+1}/{decisions}: active={int(alive.sum().item())} "
                      f"successful={int(won.sum().item())}", flush=True)
        if invalid.any().item() or not torch.isfinite(q).all().item() or not torch.isfinite(v).all().item():
            raise RuntimeError("invalid measured contact or nonfinite assembly rollout")
        state_bytes = sum(buf.numel()*buf.element_size() for buf in (q, v, bias, *reader.buffers.values()))
        transport = _transport(begin, bank.report(), decisions*repeat, worlds, state_bytes)
    success = won.cpu().tolist()
    stages = Counter(row.stage for row in batch.rows)
    wins = Counter(row.stage for row, ok in zip(batch.rows, success, strict=True) if ok)
    report = dict(worlds=worlds, successes=sum(success), success_rate=sum(success)/worlds,
                  by_start={s: dict(successes=wins[s], episodes=n) for s, n in stages.items()},
                  ever={k: int(t.sum().item()) for k, t in ever.items()}, active_decisions=int(count.sum().item()),
                  mean_return=float(returns.mean().item()), timeouts=int(alive.sum().item()),
                  safety_failures=int((~alive & ~won).sum().item()), transport=transport)
    return records, success, report
