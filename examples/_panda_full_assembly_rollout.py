"""Full-assembly motor rollouts on one resident MUSA batch."""

from collections import Counter

import numpy as np
import torch
from _panda_full_assembly_ppo import assembly_observation
from _panda_full_assembly_reward import (
    FullAssemblyReward,
    ReleaseDiagnostics,
    ReleaseProgress,
    ResidentAssemblyLoads,
)
from _panda_grasp_insert_scene import TIP_Z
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
def rollout(compiled, batch, policy, *, decisions, repeat, cache, training, release_curriculum=False,
            observation_callback=None):
    """Optionally shape training with measured release progress. Evaluation always uses the sparse award."""
    model = compiled.mj_model
    device = next(policy.parameters()).device
    if device.type != "musa" or model.opt.timestep != DT or min(decisions, repeat) < 1:
        raise ValueError("resident assembly requires MUSA and the declared 2 ms physical step")
    worlds = len(batch.rows)
    if not worlds:
        raise ValueError("empty assembly reset batch")
    keys = tuple(range(worlds))
    initial = {i: handoff_reset(row) for i, row in enumerate(batch.rows)}
    frames = AssemblyFrames(model, device)
    with MuJoCoRuntime(compiled, mode="musa", initial_states=initial, world_keys=keys, cache_root=cache,
                       contact_capacity=64, constraint_capacity=256) as runtime, runtime.musa_resident() as bank:
        buffers = bank.reset()
        meta = bank.report()
        if ("S4000" not in meta["device_name"] or meta["device_index"] != device.index
                or bank.world_keys != keys):
            raise RuntimeError("unexpected GPU or resident world ordering")
        reader = ResidentAssemblyLoads(torch, model, bank, device)
        reward = FullAssemblyReward(torch, reader.weight_n, DT)
        return _collect(model, bank, buffers, batch, initial, policy, frames, reader, reward,
                        decisions=decisions, repeat=repeat, training=training, release_curriculum=release_curriculum,
                        observation_callback=observation_callback)


def _masked_transport(begin, end, *, calls, worlds, observed, state_bytes, accepted, rejected):
    fields = ("resident_steps", "masked_steps", "accepted_world_steps", "isolated_world_steps",
              "inactive_world_steps", "resident_resets", "failed_batches", "uploaded_bytes",
              "downloaded_bytes", "status_downloaded_bytes", "explicit_readback_bytes", "torch_to_tyx_bytes",
              "tyx_to_torch_bytes", "tyx_to_tyx_bytes", "device_to_device_bytes", "launched_kernels",
              "completed_kernels")
    delta = {name: int(end[name] - begin[name]) for name in fields}
    row_calls = calls * worlds
    expected = dict(resident_steps=calls, masked_steps=calls, accepted_world_steps=accepted,
                    isolated_world_steps=rejected, inactive_world_steps=row_calls-accepted-rejected,
                    resident_resets=0, failed_batches=0, uploaded_bytes=0,
                    downloaded_bytes=4*row_calls, status_downloaded_bytes=4*row_calls,
                    explicit_readback_bytes=0, torch_to_tyx_bytes=4*(16+1)*row_calls,
                    tyx_to_torch_bytes=state_bytes*observed)
    for name, value in expected.items():
        if delta[name] != value:
            raise RuntimeError(f"assembly resident accounting differs for {name}: {delta[name]} vs {value}")
    if (delta["completed_kernels"] <= 0 or delta["launched_kernels"] != delta["completed_kernels"]
            or delta["device_to_device_bytes"] != sum(delta[n] for n in
                 ("torch_to_tyx_bytes", "tyx_to_torch_bytes", "tyx_to_tyx_bytes"))):
        raise RuntimeError("inconsistent assembly kernel completion or device-copy counters")
    return delta


@torch.no_grad()
def _collect(model, bank, buffers, batch, initial, policy, frames, reader, reward, *, decisions, repeat, training,
             release_curriculum=False, observation_callback=None):
    worlds = len(batch.rows)
    device = next(policy.parameters()).device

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
    records = {}
    alive = torch.ones(worlds, device=device, dtype=torch.bool)
    won = torch.zeros_like(alive)
    invalid = torch.zeros_like(alive)
    returns = torch.zeros_like(alive, dtype=torch.float32)
    ever = {k: won.clone() for k in ("hand_contact_seen", "seat_witness", "withdrawn", "holding")}
    count = torch.zeros_like(alive, dtype=torch.int32)
    terminal_tick = torch.full_like(count, -1)
    accepted_by_world = np.zeros(worlds, dtype=np.int32)
    failures = {}
    calls = observed = 0
    q, v = [torch.empty(buffers[k].shape, dtype=torch.float32, device=device) for k in ("qpos", "qvel")]
    bias = torch.zeros_like(v)
    bias[:, :16] = tensor([s.bias for s in batch.rows])
    buffers["qpos"].copy_to_torch(q)
    buffers["qvel"].copy_to_torch(v)
    if (not torch.equal(q[:, :23], tensor([initial[i].q for i in range(worlds)])) or
            not torch.equal(v[:, :22], tensor([initial[i].v for i in range(worlds)]))):
        raise RuntimeError("resident initial state differs from reset bank")
    reward.reset(worlds, device)
    diagnostics = ReleaseDiagnostics(torch, worlds, device)
    progress = ReleaseProgress(torch, worlds, device, reader.weight_n, DT) if training and release_curriculum else None
    aux_returns = torch.zeros_like(returns) if progress else None
    poses, tip = frames.read(q[:, :23])
    obs = assembly_observation(poses, q[:, :23], v[:, :22], target, tip_xyz=tip)
    begin = bank.report()
    for i in range(decisions):
        active = alive
        prev_poses, prev_tip = poses, tip
        action, raw, logp, value = policy.sample(obs, deterministic=not training)
        proposed = torch.cat((target[:, :14]+.02*action[:, :14], .0175*(action[:, 14:]+1.)), 1)
        target = torch.where(active[:, None], proposed.clamp(lo, hi), target)
        amount = torch.zeros_like(returns)
        aux_amount = torch.zeros_like(returns) if progress else None
        interrupted = None
        for j in range(repeat):
            tick = i*repeat+j
            effort = kp*(target-q[:, :16])-kd*v[:, :16]+bias[:, :16]
            ctrl = torch.where(alive[:, None], effort.clamp(elo, ehi), 0.)
            buffers["ctrl"].copy_from_torch(ctrl)
            try:
                buffers, codes = bank.step_masked(alive)
            except RuntimeError as exc:
                raise RuntimeError(f"assembly rollout rejected at physics input {tick}: {exc}") from exc
            calls += 1
            accepted = codes == 0
            rejected = (codes == 5) | (codes == 7)
            if codes.shape != (worlds,) or not (accepted | rejected | (codes == -1)).all():
                raise RuntimeError(f"unexpected masked resident statuses at input {tick}")
            accepted_by_world += accepted
            if rejected.any():
                rejected_worlds = np.flatnonzero(rejected).tolist()
                counts = Counter(codes[rejected].tolist())
                print(f"solver rejections {dict(counts)} at physics input {tick}: quarantined {len(rejected_worlds)} "
                      f"world(s), first={rejected_worlds[0]}", flush=True)
                for world in rejected_worlds:
                    if world in failures:
                        raise RuntimeError("resident attempted a quarantined world again")
                    failures[world] = dict(world=world, episode_id=batch.episode_ids[world],
                                           state_id=batch.rows[world].state_id, input_tick=tick,
                                           input_time_s=tick*DT, attempt_1based=tick+1,
                                           decision=i, substep=j, code=int(codes[world]))
                # Status already resides on the host. Only send a mask back on a new rejection.
                rejected_device = torch.as_tensor(rejected, device=device)
                alive = alive & ~rejected_device
                interrupted = rejected_device if interrupted is None else interrupted | rejected_device
            if not accepted.any():
                if alive.any().item():
                    raise RuntimeError("resident skipped a live assembly world")
                break
            observed += 1
            loads = reader.read()
            step, info = reward.step(poses=poses, qpos=q[:, :23], qvel=v[:, :22], action=action,
                                     ctrl=ctrl, loads=loads, tick=tick)
            if observation_callback is not None:
                # Borrowed, read-only solve inputs; q/v storage is refilled below.
                observation_callback(tick=tick, active=alive, info=info, poses=poses, qpos=q, qvel=v)
            diagnostics.observe(alive, info, tick)
            if progress:
                aux_amount += progress.observe(alive, info, poses, loads, v[:, :22])
            invalid |= alive & ~info["valid"]
            amount += torch.where(alive, step, 0.)
            for key in ever:
                ever[key] |= alive & info[key]
            won |= alive & info["new_success"]
            done = alive & (~info["safe"] | info["success"])
            terminal_tick = torch.where(done, tick, terminal_tick)
            alive = alive & ~done
            buffers["qpos"].copy_to_torch(q)
            buffers["qvel"].copy_to_torch(v)
            buffers["entry_bias"].copy_to_torch(bias)
            poses, tip = frames.read(q[:, :23])
        # A rejected substep has no complete action-repeat transition. Cut the
        # previous decision at its own already-measured successor for bootstrapping.
        if interrupted is not None:
            active = active & ~interrupted
            amount = torch.where(interrupted, 0., amount)
            if progress:
                aux_amount = torch.where(interrupted, 0., aux_amount)
            if training and i:
                records["truncated"][i-1] |= interrupted & records["active"][i-1]
        returns += amount
        if progress:
            amount += aux_amount
            aux_returns += aux_amount
        count += active.to(count.dtype)
        next_obs = assembly_observation(poses, q[:, :23], v[:, :22], target, tip_xyz=tip,
                                        previous_poses=prev_poses, previous_tip_xyz=prev_tip, dt=repeat*DT)
        if training:
            values = dict(obs=obs, raw=raw, logp=logp, value=value, reward=amount, active=active,
                          terminated=active & ~alive, truncated=alive & (i == decisions-1),
                          next_value=torch.where(alive, policy.value(next_obs), 0.))
            if not records:
                # PPO can consume these contiguous arrays directly, avoiding a second
                # full-size allocation to stack 750 decision slices at 4096 worlds.
                records = {k: val.new_empty((decisions, *val.shape)) for k, val in values.items()}
            for key, val in values.items():
                records[key][i].copy_(val)
        obs = next_obs
        if not alive.any().item():
            break
        if (i+1) % 100 == 0:
            print(f"decision {i+1}/{decisions}: active={int(alive.sum().item())} "
                  f"successful={int(won.sum().item())} solver_interruptions={len(failures)}", flush=True)
    if invalid.any().item() or not torch.isfinite(q).all().item() or not torch.isfinite(v).all().item():
        raise RuntimeError("invalid measured contact or nonfinite accepted assembly state")
    records = {k: val[:i+1] for k, val in records.items()}
    contact_fields = reader.buffers.values() if observed else ()
    state_bytes = sum(buf.numel()*buf.element_size() for buf in (q, v, bias, *contact_fields))
    transport = _masked_transport(begin, bank.report(), calls=calls, worlds=worlds, observed=observed,
                                  state_bytes=state_bytes, accepted=int(accepted_by_world.sum()), rejected=len(failures))

    # Every world starts at zero and accepts a contiguous prefix. Check physics,
    # PPO and episode accounting against independent resident status counts.
    last = terminal_tick.cpu().numpy()
    expected = np.where(last >= 0, last+1, decisions*repeat)
    decision_counts = (expected + repeat - 1)//repeat
    outcomes = won.cpu().tolist()
    for world, event in failures.items():
        if last[world] >= 0 or outcomes[world]:
            raise RuntimeError("resident rejected a physically retired world")
        expected[world] = event["input_tick"]
        decision_counts[world] = event["input_tick"]//repeat
        outcomes[world] = None
    if not np.array_equal(accepted_by_world, expected) or not np.array_equal(count.cpu().numpy(), decision_counts):
        raise RuntimeError("physical prefix or PPO decisions disagree with episode boundaries")
    successes = outcomes.count(True)
    completed = worlds-len(failures)
    true_terminals = int((last >= 0).sum())
    attempts = Counter(row.stage for row in batch.rows)
    wins = Counter(row.stage for row, ok in zip(batch.rows, outcomes, strict=True) if ok is True)
    interrupted_by_stage = Counter(batch.rows[w].stage for w in failures)
    interrupted_by_code = Counter(event["code"] for event in failures.values())
    completed_returns = returns.cpu().numpy()[[ok is not None for ok in outcomes]]
    report = dict(worlds=worlds, successes=successes, completed_episodes=completed,
                  success_rate=successes/completed if completed else None, true_terminals=true_terminals,
                  safety_failures=true_terminals-successes, timeouts=completed-true_terminals,
                  numerical_interruptions=len(failures), numerical_events=list(failures.values()),
                  numerical_interruptions_by_code={str(code): interrupted_by_code[code] for code in (5, 7)},
                  reproduced_world_2186_tick_537=failures.get(2186, {}).get("input_tick") == 537,
                  accepted_world_steps=int(accepted_by_world.sum()), active_decisions=int(decision_counts.sum()),
                  decision_batches=i+1, rejected_decisions=len(failures),
                  by_start={s: dict(successes=wins[s], attempts=n, episodes=n-interrupted_by_stage[s],
                                    numerical_interruptions=interrupted_by_stage[s]) for s, n in attempts.items()},
                  ever={k: int(t.sum().item()) for k, t in ever.items()},
                  mean_return=float(completed_returns.mean()) if completed else None, transport=transport)
    report["release_diagnostics"] = diagnostics.report(batch, outcomes, include_worlds=not training and worlds <= 64)
    report["reward_mode"] = "sparse_plus_release_progress" if progress else "sparse"
    report["mean_sparse_return"] = report["mean_return"]
    report["mean_auxiliary_return"] = 0. if completed else None
    if progress:
        accepted_aux = aux_returns.cpu().numpy()
        report["mean_auxiliary_return"] = (float(accepted_aux[[ok is not None for ok in outcomes]].mean())
                                           if completed else None)
        if completed:
            report["mean_return"] += report["mean_auxiliary_return"]
        report["release_progress"] = dict(contract=progress.contract, bound_worlds=int(progress.bound.sum().item()),
                                          revoked_worlds=int(progress.revoked.sum().item()),
                                          sum_on_complete_transitions=float(accepted_aux.sum()))
    return records, outcomes, report
