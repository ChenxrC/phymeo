"""Time one disposable S4000 resident pickup PPO update at a single world count."""
import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import time


HERE = Path(__file__).resolve().parent
SEED, GROUP, BATCH = 271145, 0, 1000
PPO = dict(arm_std=.006, finger_std=.006, arm_rho=0., lr=2e-5, epochs=3, minibatch=256)


def _text(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def host_snapshot():
    """Account for process cgroup limits, including ceilings on ancestor cgroups."""
    meminfo = {}
    for line in _text(Path("/proc/meminfo")).splitlines():
        key, _, value = line.partition(":")
        if key in ("MemTotal", "MemAvailable"):
            meminfo[key] = int(value.split()[0]) * 1024
    memberships = {}
    for line in _text(Path("/proc/self/cgroup")).splitlines():
        _, controllers, group = line.split(":", 2)
        for controller in controllers.split(","):
            memberships[controller] = group
    levels = []
    quota = []
    for line in _text(Path("/proc/self/mountinfo")).splitlines():
        pre, _, post = line.partition(" - ")
        fields, details = pre.split(), post.split()
        if len(details) < 3 or details[0] not in ("cgroup", "cgroup2"):
            continue
        v2 = details[0] == "cgroup2"
        mount, root = Path(fields[4]), Path(fields[3])
        for ctl in ("memory", "cpu"):
            if not v2 and ctl not in details[2].split(","):
                continue
            group = memberships.get("" if v2 else ctl)
            if group is None:
                continue
            try:
                relative = Path(group).relative_to(root)
            except ValueError:
                relative = Path(".")   # Container-visible mount root.
            directory = mount if ".." in relative.parts else mount / relative
            while True:
                if ctl == "memory":
                    limit = _text(directory / ("memory.max" if v2 else "memory.limit_in_bytes"))
                    used = _text(directory / ("memory.current" if v2 else "memory.usage_in_bytes"))
                    if limit.isdecimal() and int(limit) < (1 << 60):
                        levels.append(dict(directory=str(directory), limit_bytes=int(limit),
                                           used_bytes=int(used) if used.isdecimal() else None))
                else:
                    pair = (_text(directory / "cpu.max").split() if v2 else
                            [_text(directory / "cpu.cfs_quota_us"), _text(directory / "cpu.cfs_period_us")])
                    if len(pair) == 2 and pair[0].isdecimal() and pair[1].isdecimal() and int(pair[1]) > 0:
                        quota.append(int(pair[0]) / int(pair[1]))
                if directory == mount:
                    break
                directory = directory.parent
    available = [max(0, v["limit_bytes"]-v["used_bytes"]) for v in levels if v["used_bytes"] is not None]
    if "MemAvailable" in meminfo:
        available.append(meminfo["MemAvailable"])
    return dict(host_available_bytes=meminfo.get("MemAvailable"), host_total_bytes=meminfo.get("MemTotal"),
                cgroup_memory_levels=levels, cgroup_hard_limit_bytes=min((v["limit_bytes"] for v in levels), default=None),
                available_to_process_bytes=min(available, default=None), logical_cpus=os.cpu_count(),
                affinity_cpus=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                cpu_quota_cores=min(quota, default=None))


def prefix_hashes(rows):
    """Every prefix uses the same ordered reset digest formula as the domain manifest."""
    h = hashlib.sha256()
    result = {}
    for i, row in enumerate(rows, 1):
        if row["world"] != i-1:
            raise ValueError("Domain reset rows are out of order")
        h.update(bytes.fromhex(row["reset_sha256"]))
        result[str(i)] = h.hexdigest()
    return result


def timings(worlds, decisions, repeat, rollout_s, update_s, timing):
    measured = dict(rollout_including_setup_s=rollout_s, ppo_update_s=update_s,
                    rollout_and_update_s=rollout_s+update_s)
    if min(rollout_s, update_s) <= 0.:
        raise ValueError("Expected positive synchronized timing intervals")
    measured.update(resident=timing,
                    rollout_physics_world_steps_per_s=worlds*decisions*repeat/rollout_s,
                    end_to_end_physics_world_steps_per_s=worlds*decisions*repeat/(rollout_s+update_s),
                    end_to_end_policy_transitions_per_s=worlds*decisions/(rollout_s+update_s))
    if decisions > 1:
        steady = timing["steady_seconds"]
        if timing["steady_decisions"] != decisions-1 or steady <= 0.:
            raise ValueError("Resident steady timing must cover every decision after the first")
        measured["steady_physics_world_steps_per_s"] = worlds*(decisions-1)*repeat/steady
    return measured


def run(args):
    import mujoco as mj
    import numpy as np
    from _panda_pickup_rl_actor import PRIOR_SHA256, ResidualPickupActorCritic
    from _panda_pickup_rl_domains import make_batch
    from _panda_pickup_rl_musa import run_musa
    from _panda_pickup_rl_optimize import update_policy
    from panda_pickup_long_train import _actor_hash
    from panda_pickup_ppo import save_json
    from panda_state_ppo import require_musa
    from phymeo.backends._mujoco_tyx_runtime import MuJoCoTyxRuntime

    if min(args.worlds, args.decisions, args.repeat) < 1 or args.worlds*args.decisions < 2:
        raise ValueError("Positive dimensions and at least two PPO transition samples required")
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "result.json"
    report = dict(schema="panda-pickup-single-worker-scale-v1", status="starting",
                  worlds=args.worlds, decisions=args.decisions, action_repeat=args.repeat,
                  seed=SEED, group=GROUP, batch=BATCH, ppo=PPO, prior_sha256=PRIOR_SHA256,
                  cache=str(args.cache) if args.cache else None, pid=os.getpid(),
                  scope="Short horizon throughput at the first long-run training domain, one temporary optimizer update.")
    save_json(path, report)
    start = time.perf_counter()
    try:
        torch = require_musa()
        torch.musa.set_device(0)
        name = torch.musa.get_device_name(0)
        if "S4000" not in name:
            raise ValueError(f"Expected S4000, found {name}")
        torch.set_num_threads(1)
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.musa.manual_seed_all(SEED)
        actor = ResidualPickupActorCritic.from_student(args.handoffs / "student.npz", "musa:0",
                                                       arm_std=PPO["arm_std"], finger_std=PPO["finger_std"], arm_rho=0.)
        optimizer = torch.optim.Adam(actor.parameters(), lr=PPO["lr"])
        xml = args.scene.read_text(encoding="utf8")
        domain = make_batch(xml, args.handoffs, "train", GROUP, args.worlds, batch=BATCH)
        prefixes = prefix_hashes(domain.manifest["rows"])
        digest = domain.manifest["resets_sha256"]
        if prefixes[str(args.worlds)] != digest:
            raise RuntimeError("Ordered physical inputs differ from domain digest")
        # The installed runtime matters: older constructors retain a full
        # native arena per world. Inspect one MjData only, before opening it.
        scratch = mj.MjData(domain.model)
        native_bytes = int(scratch.nbuffer) + int(scratch.narena)
        del scratch
        try:
            code = inspect.getsource(MuJoCoTyxRuntime._initial_data)
        except (OSError, TypeError):
            code = ""
        compact = "return self._mirror_layout.capture(native)" in code
        signature = mj.mjtState.mjSTATE_INTEGRATION
        mirror_bytes = int(mj.mj_stateSize(domain.model, signature)) * 8
        native_reservation = native_bytes + args.worlds*mirror_bytes if compact else args.worlds*native_bytes
        host = host_snapshot()
        source_hashes = {}
        for fn in (run_musa, make_batch, update_policy, ResidualPickupActorCritic, MuJoCoTyxRuntime):
            source_path = inspect.getsourcefile(fn)
            if source_path:
                source_hashes[Path(source_path).name] = hashlib.sha256(
                    Path(source_path).read_text(encoding="utf-8").encode()).hexdigest()
        prefix_sizes = [2**i for i in range(args.worlds.bit_length())]
        prefix_sizes.append(args.worlds)
        report.update(status="preflight", device=name, versions=dict(torch=str(torch.__version__), mujoco=mj.__version__),
                      source_sha256=source_hashes, host=host, compact_host_mirrors_detected=compact,
                      one_native_data_buffer_plus_arena_bytes=native_bytes,
                      native_state_reservation_estimate_bytes=native_reservation,
                      model_sha256=domain.manifest["xml_sha256"], source_handoff_sha256=domain.manifest["source_sha256"],
                      actor_initial_sha256=_actor_hash(actor.checkpoint()), resets_sha256=digest,
                      ordered_reset_prefix_sha256={str(n): prefixes[str(n)] for n in prefix_sizes},
                      rng_scope="Fixed seed and identical initial-state prefixes; batched random draws may change trajectories across world counts.")
        save_json(path, report)
        available = host["available_to_process_bytes"]
        if available is not None and native_reservation >= available:
            raise MemoryError("Native host state reservation exceeds currently available host/cgroup memory")
        torch.musa.synchronize()
        begin = time.perf_counter()
        records, _, stats = run_musa(domain, actor.train(), decisions=args.decisions, repeat=args.repeat,
                                     mode="train", cache=args.cache, timing=True)
        torch.musa.synchronize()
        rollout_end = time.perf_counter()
        metrics = update_policy(torch, actor, optimizer, records, epochs=PPO["epochs"], minibatch=PPO["minibatch"])
        torch.musa.synchronize()
        update_end = time.perf_counter()
        count = args.worlds*args.decisions
        steps = count*args.repeat
        counters = stats["transport"]
        if (counters["accepted_world_steps"] != steps or counters["status_downloaded_bytes"] != 4*steps
                or metrics["samples"] != count or metrics["actor_max_parameter_change"] <= 0.
                or not all(math.isfinite(v) for v in metrics.values()) or not math.isfinite(stats["mean_return"])):
            raise RuntimeError("PPO or accepted resident physics metrics do not match the requested workload")
        report.update(status="passed", timing=timings(args.worlds, args.decisions, args.repeat,
                      rollout_end-begin, update_end-rollout_end, stats["timing"]),
                      ledger=dict(policy_transitions=count, physics_world_steps=steps, transport=counters),
                      mean_return=stats["mean_return"], optimization=metrics,
                      actor_updated_sha256=_actor_hash(actor.checkpoint()),
                      pre_rollout_seconds=begin-start, overall_seconds=update_end-start,
                      including_domain_and_preflight_physics_world_steps_per_s=steps/(update_end-start))
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        save_json(path, report)
    print(json.dumps(dict(worlds=args.worlds, **report["timing"]), allow_nan=False), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--decisions", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True, help="new directory for this single worker")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--scene", type=Path, default=HERE/"checkpoints/panda-reach-factors-s4000/scene.xml")
    parser.add_argument("--handoffs", type=Path, default=HERE/"checkpoints/panda-pickup-from-reach-s4000")
    run(parser.parse_args())
