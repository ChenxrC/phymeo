"""On-policy pickup rollouts using the S4000's accepted resident physics and contact solves."""

import hashlib
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
import torch

from _panda_pickup_loads import PickupLoads
from _panda_pickup_rl_actor import pickup_features, rollout_action
from _panda_pickup_rl_evaluate import CONTACT_SOURCE, ResidentPickupTrace, _check_motor_model
from _panda_pickup_rl_reward import PickupFunnel, PickupRLReward, ResidentPickupLoads
from _panda_ppo_reach import ReachTask, _angle, _mm
from panda_pickup_from_reach import DT, KD, KP, sha
from panda_pickup_musa_compare import handoff_reset
from panda_state_ppo import model_digest, require_musa
from phymeo.backends.mujoco_runtime import MuJoCoRuntime
from phymeo.builders.mujoco_compiler import compile_mujoco_xml


def _synchronized_stamp(device):
    if torch.musa.current_device() == device.index:
        torch.musa.synchronize()
    else:
        torch.musa.synchronize(device)
    return perf_counter()


def _allocator_metric(name, device, errors):
    """Optional Torch allocator counters; TYX uses its own device allocations."""
    fn = getattr(torch.musa, name, None) or getattr(getattr(torch.musa, "memory", None), name, None)
    if not callable(fn):
        errors[name] = "unavailable"
        return None
    try:
        return fn(device)
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        errors[name] = str(error)
        return None


def _tensor_bytes(tensors):
    return sum(x.numel()*x.element_size() for x in tensors)


def _transport(begin, end, steps, worlds, state_bytes):
    fields = ("resident_steps", "accepted_world_steps", "resident_resets", "failed_batches",
              "uploaded_bytes", "downloaded_bytes", "status_downloaded_bytes", "explicit_readback_bytes",
              "torch_to_tyx_bytes", "tyx_to_torch_bytes", "tyx_to_tyx_bytes", "device_to_device_bytes",
              "launched_kernels", "completed_kernels")
    delta = {k: int(end[k]-begin[k]) for k in fields}
    expected = dict(resident_steps=steps, accepted_world_steps=steps*worlds, resident_resets=0, failed_batches=0,
                    uploaded_bytes=0, downloaded_bytes=4*steps*worlds, status_downloaded_bytes=4*steps*worlds,
                    explicit_readback_bytes=0, torch_to_tyx_bytes=4*16*steps*worlds,
                    tyx_to_torch_bytes=state_bytes*steps)
    for name, amount in expected.items():
        if delta[name] != amount:
            raise RuntimeError(f"resident transfer/step accounting differs at {name}: {delta[name]} vs {amount}")
    if (delta["completed_kernels"] <= 0 or delta["launched_kernels"] != delta["completed_kernels"]
            or delta["device_to_device_bytes"] != sum(delta[k] for k in
                    ("torch_to_tyx_bytes", "tyx_to_torch_bytes", "tyx_to_tyx_bytes"))):
        raise RuntimeError("inconsistent resident kernel completion or device-copy counters")
    return delta


@torch.no_grad()
def run_musa(domain, policy, *, decisions=160, repeat=8, mode="train", trace=False, cache=None, timing=False):
    """Return device PPO tensors, independent per-world evaluation scores, and a JSON-ready summary."""
    if mode not in ("train", "prior", "candidate"):
        raise ValueError("mode must be train, prior or candidate")
    if type(decisions) is not int or type(repeat) is not int or min(repeat, decisions) < 1:
        raise ValueError("expected positive integer decision and repeat counts")
    require_musa()
    device = next(policy.parameters()).device
    if device.type != "musa":
        raise ValueError("the resident learner and frozen policies must be on MUSA")
    if timing:
        started = _synchronized_stamp(device)
        allocator_errors = {}
        _allocator_metric("reset_peak_memory_stats", device, allocator_errors)
    steps, starts = decisions*repeat, domain.handoffs
    worlds = len(starts)
    capture = mode != "train" or bool(trace)
    if not worlds or (capture and steps < 2):
        raise ValueError("a nonempty world batch and at least two solved inputs for traces are required")
    compiled = compile_mujoco_xml(domain.xml, require_asset=False)
    model = compiled.mj_model
    digest = model_digest(model)
    if (digest != model_digest(domain.model) or model.opt.timestep != DT
            or model.opt.integrator != mj.mjtIntegrator.mjINT_EULER):
        raise ValueError("compiled pickup model differs from the declared 2 ms Euler domain")
    loads = PickupLoads(model)
    _check_motor_model(model, loads)
    joints = model.actuator_trnid[:, 0]
    if (not np.array_equal(model.jnt_qposadr[joints], np.arange(16))
            or not np.array_equal(model.actuator_gear, np.tile([1., 0., 0., 0., 0., 0.], (16, 1)))):
        raise ValueError("pickup requires the ordered sixteen unit-gear joint motors")
    fk = ReachTask(torch, model, device)
    reward_fn = PickupRLReward(torch, loads.weight_n, DT, up=loads.up, device=device)
    keys = tuple(range(worlds))
    initial = {w: handoff_reset(starts[w]) for w in keys}

    def tensor(array):
        return torch.as_tensor(np.ascontiguousarray(array), device=device, dtype=torch.float32)

    target = tensor(np.stack([s.target for s in starts]))
    first_bias = tensor(np.stack([s.bias for s in starts]))
    limits = np.array(model.jnt_range[joints], copy=True)
    limits[:14] += [.001, -.001]
    low, high = (tensor(col) for col in limits.T)
    effort_limit = np.array(model.actuator_ctrlrange, copy=True)
    effort_limit[14:, 0] = np.maximum(effort_limit[14:, 0], -20.)
    effort_limit[14:, 1] = np.minimum(effort_limit[14:, 1], 20.)
    effort_low, effort_high = (tensor(col) for col in effort_limit.T)
    kp, kd = tensor(KP), tensor(KD)
    trace_dir = Path(trace) if isinstance(trace, (str, Path)) else None
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=False)
    records = {k: [] for k in ("obs", "raw", "logp", "value", "reward")} if mode == "train" else {}
    funnel = PickupFunnel(worlds, device, loads.weight_n, DT)
    previous = None
    returns = torch.zeros(worlds, dtype=torch.float32, device=device)
    with MuJoCoRuntime(compiled, mode="musa", initial_states=initial, world_keys=keys, cache_root=cache,
                       contact_capacity=64, constraint_capacity=256) as runtime, runtime.musa_resident() as bank:
        bank.reset()
        meta = bank.report()
        name = str(meta["device_name"])
        if (meta["device_index"] != device.index or "S4000" not in name or "S4000" not in torch.musa.get_device_name(device.index)
                or bank.world_keys != keys or bank.timestep != DT):
            raise RuntimeError("actual S4000 or ordered resident pickup world batch differs")
        buffers = bank.buffers()
        q, v, ctrl = (torch.empty(buffers[k].shape, dtype=torch.float32, device=device)
                      for k in ("qpos", "qvel", "ctrl"))
        bias = torch.zeros_like(v)
        bias[:, :16].copy_(first_bias)
        clock = torch.empty(buffers["time"].shape, dtype=torch.float32, device=device) if capture else None
        buffers["qpos"].copy_to_torch(q)
        buffers["qvel"].copy_to_torch(v)
        if capture:
            buffers["time"].copy_to_torch(clock)
        if (not torch.equal(q[:, :23], tensor(np.stack([initial[w].q for w in keys])))
                or not torch.equal(v[:, :22], tensor(np.stack([initial[w].v for w in keys])))):
            raise RuntimeError("resident reset differs from declared physical handoff")
        poses = fk.poses(q[:, :23])
        origin = poses[2][0].clone()
        reward_fn.reset(origin)
        reader = ResidentPickupLoads(torch, model, bank, device)
        recorder = ResidentPickupTrace(model, bank, steps) if capture else None
        begin = bank.report()
        if timing:
            loop_started = _synchronized_stamp(device)
        for decision in range(decisions):
            features = pickup_features(torch, poses, q[:, :23], target, origin[:, 2])
            obs = policy.observation(features, v[:, :22])
            action, previous = rollout_action(policy, obs, mode, records, previous)
            target[:, :14] += .02 * action[:, :14]
            target[:, 14:] = .0175 * (action[:, 14:] + 1.)
            target = torch.maximum(low, torch.minimum(high, target))
            decision_reward = torch.zeros_like(returns)
            for substep in range(repeat):
                # q, v, poses and clock remain the physical input until the
                # accepted contact forces have been measured and recorded.
                _, (wrist, hand_r), (part, pin_r) = poses
                local = (hand_r * (part-wrist).unsqueeze(-1)).sum(-2)
                angle = _angle(torch, _mm(hand_r.transpose(-1, -2), pin_r))
                effort = kp*(target-q[:, :16]) - kd*v[:, :16] + bias[:, :16]
                ctrl.copy_(torch.maximum(effort_low, torch.minimum(effort_high, effort)))
                buffers["ctrl"].copy_from_torch(ctrl)
                buffers = bank.step()
                normal, vertical = reader.read()
                step_reward, info = reward_fn.step(normal, vertical, part, wrist, local, angle)
                funnel.update(info)
                decision_reward += step_reward
                if recorder is not None:
                    recorder.append(decision*repeat + substep, clock, q[:, :23], v[:, :22], ctrl, target, action,
                                    normal, vertical, reader.world_force(), part, wrist, local)
                buffers["qpos"].copy_to_torch(q)
                buffers["qvel"].copy_to_torch(v)
                buffers["entry_bias"].copy_to_torch(bias)
                if capture:
                    buffers["time"].copy_to_torch(clock)
                if decision != decisions-1 or substep != repeat-1:
                    poses = fk.poses(q[:, :23])
            returns += decision_reward
            if mode == "train":
                records["reward"].append(decision_reward)
            if timing and decision == 0:
                # The first actual decision also constructs the shape-dependent
                # contact and trace workspaces. Its samples remain in the rollout.
                first_finished = _synchronized_stamp(device)
        if timing:
            loop_finished = first_finished if decisions == 1 else _synchronized_stamp(device)
        end = bank.report()
        reads = [q, v, bias, *reader.raw.values()]
        if capture:
            reads.append(clock)
        state_bytes = sum(x.numel()*x.element_size() for x in reads)
        counters = _transport(begin, end, steps, worlds, state_bytes)
        if not bool((torch.isfinite(returns).all() & torch.isfinite(q).all() & torch.isfinite(v).all()).cpu()):
            raise RuntimeError("nonfinite resident pickup trajectory")
        traces, scores = recorder.finish() if capture else ([], [])
    if mode == "train":
        scores = []
    summary = dict(backend="mujoco-tyx-musa-resident", mode=mode, worlds=worlds, decisions=decisions, repeat=repeat,
                   timestep_s=DT, physical_steps_per_world=steps, physics_world_steps=steps*worlds,
                   policy_transitions=decisions*worlds, mean_return=float(returns.mean().cpu()),
                   returns=returns.cpu().tolist(), reward_success_worlds=int(reward_fn.succeeded.sum().cpu()),
                   scored_success_worlds=sum(s["success"] for s in scores) if scores else None,
                   contact_source=CONTACT_SOURCE, policy_device=str(device), device_name=name,
                   model_sha256=hashlib.sha256(domain.xml.encode()).hexdigest(),
                   frozen_model_sha256=digest, transport=counters, funnel=funnel.summary())
    if trace_dir is not None:
        files = []
        for w, trace_arrays in enumerate(traces):
            path = trace_dir / f"world-{w:03d}.npz"
            np.savez_compressed(path, **trace_arrays)
            files.append(dict(file=path.name, sha256=sha(path)))
        summary["trace_files"] = files
    elif trace:
        summary["traces"] = [{k: a.tolist() for k, a in row.items()} for row in traces]
    stacked = {k: torch.stack(values) for k, values in records.items()}
    if timing:
        finished = _synchronized_stamp(device)
        # A backend without resettable counters cannot attribute lifetime
        # peaks to this invocation. Leave those fields empty in that case.
        reset_ok = "reset_peak_memory_stats" not in allocator_errors
        allocated = _allocator_metric("max_memory_allocated", device, allocator_errors) if reset_ok else None
        reserved = _allocator_metric("max_memory_reserved", device, allocator_errors) if reset_ok else None
        summary["timing"] = dict(
            setup_seconds=loop_started - started, first_decision_seconds=first_finished - loop_started,
            rollout_seconds=loop_finished - loop_started, steady_decisions=decisions-1,
            steady_seconds=loop_finished - first_finished if decisions > 1 else None,
            finish_seconds=finished - loop_finished, total_seconds=finished - started,
            torch_peak_allocated_bytes=allocated, torch_peak_reserved_bytes=reserved,
            torch_allocator_api_errors=allocator_errors, tyx_live_payload_at_loop_end_bytes=end["live_payload_bytes"],
            tyx_session_reset_storage_bytes=end["reset_storage_bytes"],
            contact_raw_copy_bytes_per_physics_step=_tensor_bytes(reader.raw.values()),
            state_and_contact_copy_bytes_per_physics_step=state_bytes,
            contact_slots=int(reader.raw["normal_rows"].shape[1]), contact_capacity=int(reader.raw["contact_map"].shape[1]),
            contact_reader_live_tensor_bytes=(_tensor_bytes(reader.raw.values()) +
                _tensor_bytes(x for x in vars(reader).values() if isinstance(x, torch.Tensor))),
            reward_state_tensor_bytes=_tensor_bytes(x for x in vars(reward_fn).values() if isinstance(x, torch.Tensor)),
            funnel_state_tensor_bytes=_tensor_bytes((funnel.ever, funnel.maximum)),
            trace_device_tensor_bytes=_tensor_bytes(recorder.channels.values()) if recorder is not None else 0,
            ppo_stacked_tensor_bytes=_tensor_bytes(stacked.values()),
            clock="host perf_counter after device synchronization at setup, rollout and finish boundaries",
            rollout_scope="device FK, policy, PD, accepted physics, contact reduction, reward and any per-step trace recording",
            finish_scope="acceptance accounting, optional trace scoring/writing, runtime close and PPO stacking",
            memory_scope="Torch peaks cover the invocation and include pre-existing Torch allocations and cache; TYX reports its own live payload.",
        )
    return stacked, scores, summary
