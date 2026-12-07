"""Same-output direct/real-Graph fixed-tree benchmark; no run occurs on import.

python -m phymeo.sim._device_graph_benchmark --output NEW.json

Default: three independent frozen Models, 100 warmup + 5 paired 1000-step runs.
Each timed step includes identical Control lowering, real physics, all-world
Q/V/drive/generalized-effort readback and application output storage. Checkpoint
costs are a separate measured boundary, never mixed into physical-step P95.
"""

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, perf_counter_ns, time_ns

import numpy as np

from ._builder import ModelBuilder
from ._device_benchmark import FIELDS, _counter_delta, _trace_digest
from ._device_graph import DeviceGraphBatch
from ._device_smoke import _jsonable, _positive, _tyx_metadata


def _latency(samples):
    values = np.asarray(samples, dtype=np.int64)
    if values.ndim != 1 or not values.size or np.any(values <= 0):
        raise ValueError("latencies must be nonempty positive nanoseconds")
    return {"samples_ns": values.tolist(), "count": int(values.size),
            "p50_ms": float(np.quantile(values, .5, method="inverted_cdf")) / 1e6,
            "p95_ms": float(np.quantile(values, .95, method="inverted_cdf")) / 1e6}


def _inputs(worlds):
    asset = Path(__file__).with_name("arm.urdf")
    models, packets = [], {}
    for i, world in enumerate(worlds):
        builder = ModelBuilder(world_key=world)
        arm = builder.add_urdf(asset, name="arm")
        builder.set_drive(arm, kp=[10, 10], kd=[1, 1], effort_limit=[12, 8])
        model = builder.finalize()
        control = model.control()
        control.set_joint_targets(arm, q=[0, 0], feedforward=[.1 + i / 32, .2 - i / 64])
        models.append(model)
        packets[world] = control.freeze()
    return tuple(models), packets


def _packet_record(packet):
    return {name: _jsonable(getattr(packet, name)) for name in (
        "model_id", "world_keys", "world_drive_starts", "target_q", "target_qd",
        "feedforward", "effort_limit",
    )}


def _frame_equal(left, right):
    return all(
        (left[w].tick, left[w].time_s) == (right[w].tick, right[w].time_s)
        and all(getattr(left[w], field).tobytes() == getattr(right[w], field).tobytes()
                for field in FIELDS)
        for w in left
    )


def _checkpoints(owner, packets, count):
    save_ns, restore_ns = [], []
    before = owner.diagnostics()["batch"]
    for _ in range(count):
        started = perf_counter_ns()
        saved = owner.checkpoint()
        save_ns.append(perf_counter_ns() - started)
        next_frame = owner.advance(packets)
        started = perf_counter_ns()
        owner.restore(saved)
        restore_ns.append(perf_counter_ns() - started)
        replayed = owner.advance(packets)
        if not all(next_frame.accepted.values()) or not all(replayed.accepted.values()) or not _frame_equal(
            next_frame.frames, replayed.frames
        ):
            raise AssertionError("checkpoint restore/replay physical outputs differ")
    after = owner.diagnostics()["batch"]
    return {"scope": "owned HOST full-state checkpoint; restore includes verification readback",
            "repetitions": count, "save": _latency(save_ns), "restore": _latency(restore_ns),
            "replay_all_output_bits_equal": True,
            "counters_including_two_qualification_steps_per_repetition": _counter_delta(before, after)}


def _measure(models, packets, *, route, repetition, steps, warmup, dt, cache_root,
             checkpoint_repetitions, emit):
    wall_start = time_ns()
    emit({"event": "route_started", "route": route, "repetition": repetition,
          "wall_time_ns": wall_start, "pid": os.getpid()})
    started = perf_counter()
    owner = DeviceGraphBatch(models, timestep=dt, execution=route,
                             joint_limits="metadata_only", cache_root=cache_root)
    construction_s = perf_counter() - started
    primary = None
    report = None
    try:
        first_s = None
        for i in range(warmup):
            started = perf_counter()
            result = owner.advance(packets)
            if not all(result.accepted.values()):
                raise AssertionError("warmup physics rejected")
            if i == 0:
                first_s = perf_counter() - started
        keys = owner.world_keys
        values = np.empty((steps, len(keys), len(FIELDS), models[0].nv), np.float32)
        ticks = np.empty((steps, len(keys)), np.int64)
        times = np.empty((steps, len(keys)), np.float64)
        ends = np.empty(steps + 1, np.int64)
        before = owner.diagnostics()["batch"]
        measured_start = time_ns()
        emit({"event": "measurement_started", "route": route, "repetition": repetition,
              "wall_time_ns": measured_start, "pid": os.getpid()})
        started = perf_counter()
        ends[0] = perf_counter_ns()
        for i in range(steps):
            result = owner.advance(packets)
            if not all(result.accepted.values()):
                raise AssertionError("measured physics rejected")
            for j, world in enumerate(keys):
                frame = result.frames[world]
                ticks[i, j], times[i, j] = frame.tick, frame.time_s
                for k, field in enumerate(FIELDS):
                    values[i, j, k] = getattr(frame, field)
            ends[i + 1] = perf_counter_ns()
        elapsed = perf_counter() - started
        measured_end = time_ns()
        emit({"event": "measurement_completed", "route": route, "repetition": repetition,
              "wall_time_ns": measured_end, "pid": os.getpid()})
        after = owner.diagnostics()["batch"]
        expected = np.broadcast_to(np.arange(warmup + 1, warmup + steps + 1)[:, None], ticks.shape)
        if not np.array_equal(ticks, expected) or not np.isfinite(values).all():
            raise AssertionError("invalid timed physical trajectory")
        counters = _counter_delta(before, after)
        counters["graph_replays"] = after["graph_replays"] - before["graph_replays"]
        if counters["graph_replays"] != (steps if route == "graph" else 0):
            raise AssertionError("real graph replay count differs from the execution request")
        if (counters["delta"]["completed_steps"] != steps
                or counters["delta"]["accepted_world_steps"] != steps * len(keys)
                or counters["delta"]["rejected_world_steps"]):
            raise AssertionError("batch publication counters differ from measured physics")
        checkpoint = _checkpoints(owner, packets, checkpoint_repetitions)
        trace = (ticks, times, values)
        report = {
            "route": route, "construction_s": construction_s, "first_advance_s": first_s,
            "elapsed_s": elapsed, "steps_per_s": steps / elapsed,
            "world_steps_per_s": steps * len(keys) / elapsed,
            "step_latency": _latency(np.diff(ends)), "counters": counters,
            "measurement_wall_time_ns": [measured_start, measured_end],
            "owner_wall_start_ns": wall_start, "pid": os.getpid(),
            "trace_sha256": _trace_digest(trace), "checkpoint": checkpoint,
            "stats_before": before, "stats_after": after,
            "memory": {
                "instrumented_owned_buffer_bytes": after["device_owned_bytes"],
                "process_peak_bytes": None,
                "scope": "buffer payload only; CUDA graph/driver allocations excluded",
                "process_peak_scope": "exact peak unavailable; optional WDDM query maxima are separately reported",
            },
            "final_measured": {w: {"tick": int(ticks[-1, j]), "time_s": float(times[-1, j]),
                                   **{field: values[-1, j, k].tolist() for k, field in enumerate(FIELDS)}}
                               for j, w in enumerate(keys)},
        }
        return report, trace
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            owner.close()
        except Exception as cleanup:
            if primary is None:
                raise
            primary.add_note(f"graph benchmark cleanup failed: {cleanup!r}")
        wall_end = time_ns()
        if report is not None:
            report["owner_wall_end_ns"] = wall_end
        emit({"event": "route_closed", "route": route, "repetition": repetition,
              "wall_time_ns": wall_end, "pid": os.getpid()})


def run(*, repetitions=5, steps=1000, warmup=100, checkpoint_repetitions=10,
        dt=1 / 1024, cache_root=None, emit=None):
    for name, value in (("repetitions", repetitions), ("steps", steps), ("warmup", warmup),
                        ("checkpoint_repetitions", checkpoint_repetitions)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    publish = (lambda event: None) if emit is None else emit
    models, packets = _inputs((17, 42, 91))
    manifest = {
        "schema": "phymeo-fixed-tree-graph-same-output-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.executable, "python_version": platform.python_version(), "pid": os.getpid(),
        "platform": platform.platform(), "tyx": _tyx_metadata(),
        "source_module": str(Path(__file__).resolve()),
        "source_module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "models": [{"world": m.world_keys[0], "model_id": m.model_id, "build_key": m.build_key,
                    "asset_sha256": m.instances[0].record.source_sha256,
                    "control": _packet_record(packets[m.world_keys[0]])} for m in models],
        "repetitions": repetitions, "steps": steps, "warmup": warmup,
        "requested_dt_s": dt, "effective_dt_s": float(np.float32(dt)),
        "scope": "FP32 fixed-R/P, no-contact, metadata-only limits; existing legacy TYX profile",
        "timed": "same Control lowering + same real physics + full 3-world 4-field readback + equal application writes",
        "fields": FIELDS, "latency": "completed synchronous end-to-end steps; nearest-rank P95",
        "budget": {"paired_throughput_drop_max_fraction": .05,
                   "observed_process_memory_increase_max_fraction": .10,
                   "origin": "H06 suggested budgets; this report does not change earlier measurements",
                   "absolute_speed_sla": None},
        "memory_sampling": "optional --wddm-memory; no process peak inferred from payload bytes",
        "checkpoint_repetitions": checkpoint_repetitions,
    }
    publish({"event": "manifest", "data": manifest})
    records = []
    for repetition in range(1, repetitions + 1):
        order = ("direct", "graph") if repetition % 2 else ("graph", "direct")
        reports, traces = {}, {}
        for route in order:
            reports[route], traces[route] = _measure(
                models, packets, route=route, repetition=repetition, steps=steps,
                warmup=warmup, dt=dt, cache_root=cache_root,
                checkpoint_repetitions=checkpoint_repetitions, emit=publish,
            )
            publish({"event": "route_completed", "repetition": repetition, "data": reports[route]})
        parity = all(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
                     for a, b in zip(traces["direct"], traces["graph"], strict=True))
        publish({"event": "pair_parity", "repetition": repetition, "all_output_bits_equal": parity})
        if not parity:
            raise AssertionError("direct/graph physical outputs differ; timing comparison unqualified")
        drop = 1 - reports["graph"]["steps_per_s"] / reports["direct"]["steps_per_s"]
        records.append({"repetition": repetition, "order": order, "routes": reports,
                        "all_output_bits_equal": True, "throughput_drop_fraction": drop,
                        "within_suggested_5_percent_budget": drop <= .05})
    summary = {}
    for route in ("direct", "graph"):
        summary[route] = {
            "median_steps_per_s": float(np.median([r["routes"][route]["steps_per_s"] for r in records])),
            "pooled_latency": _latency(np.concatenate([
                r["routes"][route]["step_latency"]["samples_ns"] for r in records
            ])),
            "d2h_bytes_each_repetition": [r["routes"][route]["counters"]["instrumented_d2h_bytes"] for r in records],
            "synchronizations_each_repetition": [r["routes"][route]["counters"]["instrumented_synchronizations"] for r in records],
        }
    summary["median_paired_throughput_drop_fraction"] = float(np.median([r["throughput_drop_fraction"] for r in records]))
    return {**manifest, "status": "completed", "physical_parity": "passed", "repetitions_data": records,
            "summary": summary, "process_memory_budget_status": "awaiting independent WDDM samples"}


def _attach_memory(result, sampler, start_ns, end_ns):
    """Join only after the sampler has stopped, so pipe latency loses no samples."""
    result["memory_sampling"] = sampler.report(start_ns, end_ns)
    result["memory_sampling"]["collection_effect"] = (
        "CIM runs concurrently outside timed Python code; its host scheduling cost is included in both routes"
    )
    result["memory_sampling"]["comparison_limitation"] = (
        "sequential owners share one process/driver context; retained allocator caches and earlier graph allocations "
        "may contribute; per-route observations are not isolated session allocation or guaranteed peaks"
    )
    outcomes = []
    for pair in result.get("repetitions_data", []):
        peaks = {}
        for route, record in pair["routes"].items():
            measurement = sampler.report(*record["measurement_wall_time_ns"])
            record["memory"]["wddm_measurement"] = measurement
            record["memory"]["wddm_owner_lifetime"] = sampler.report(
                record["owner_wall_start_ns"], record["owner_wall_end_ns"],
            )
            peaks[route] = measurement["peak_dedicated_bytes"]
        available = peaks["direct"] is not None and peaks["direct"] > 0 and peaks["graph"] is not None
        increase = peaks["graph"] / peaks["direct"] - 1 if available else None
        within = increase <= .10 if available else None
        pair["memory_comparison"] = {
            "scope": "dedicated process memory observed maxima during paired measurement windows",
            "direct_bytes": peaks["direct"], "graph_bytes": peaks["graph"],
            "increase_fraction": increase, "within_suggested_10_percent_budget": within,
            "exact_peak_budget_verified": False,
        }
        outcomes.append(within)
    result["process_memory_budget_status"] = (
        "unavailable_for_one_or_more_pairs" if not outcomes or any(v is None for v in outcomes)
        else "observed_samples_within_budget_exact_peak_unproven" if all(outcomes)
        else "observed_samples_exceed_budget"
    )


def _finish_memory(result, sampler, start_ns):
    if sampler is None:
        return
    end_ns = time_ns()
    try:
        sampler.stop()
        _attach_memory(result, sampler, start_ns, end_ns)
    except Exception as error:
        result["memory_sampling"] = {"status": "failed", "error": str(error),
                                     "raw_samples_path": str(sampler.output)}
        result["process_memory_budget_status"] = "unavailable_sampler_error"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=_positive, default=5)
    parser.add_argument("--steps", type=_positive, default=1000)
    parser.add_argument("--warmup", type=_positive, default=100)
    parser.add_argument("--checkpoint-repetitions", type=_positive, default=10)
    parser.add_argument("--dt", type=float, default=1 / 1024)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--wddm-memory", action="store_true",
                        help="sample this Python PID on CUDA ordinal 0's exact LUID; no whole-device substitution")
    parser.add_argument("--memory-period", type=float, default=.25,
                        help="requested sleep between CIM queries in seconds (actual gaps are reported)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.output.resolve()
    journal = path.with_suffix(path.suffix + ".progress.jsonl")
    memory_path = path.with_suffix(path.suffix + ".memory.jsonl")
    if path.exists() or journal.exists() or (args.wddm_memory and memory_path.exists()):
        raise FileExistsError("choose new output and journal paths; evidence is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    sampler = None
    if args.wddm_memory:
        from ._device_graph_memory import WindowsProcessMemory

        sampler = WindowsProcessMemory(memory_path, period_s=args.memory_period)
    memory_start = time_ns()
    with journal.open("x", encoding="utf-8") as stream:
        def emit(event):
            stream.write(json.dumps(_jsonable(event), ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()

        try:
            if sampler is not None:
                sampler.start()
                emit({"event": "memory_sampler_started", "pid": sampler.pid,
                      "adapter": sampler.adapter, "raw_samples_path": str(memory_path),
                      "requested_period_s": sampler.period_s, "wall_time_ns": time_ns()})
            result = run(repetitions=args.repetitions, steps=args.steps, warmup=args.warmup,
                         checkpoint_repetitions=args.checkpoint_repetitions, dt=args.dt,
                         cache_root=args.cache_root, emit=emit)
        except BaseException as error:
            result = {"schema": "phymeo-fixed-tree-graph-same-output-v1", "status": "failed",
                      "error_type": type(error).__name__, "error": str(error),
                      "progress": str(journal), "notes": getattr(error, "__notes__", [])}
            _finish_memory(result, sampler, memory_start)
            with path.open("x", encoding="utf-8") as output:
                json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
            raise
        _finish_memory(result, sampler, memory_start)
    if sampler is not None and memory_path.exists():
        result["memory_raw_sha256"] = hashlib.sha256(memory_path.read_bytes()).hexdigest()
    result["progress"] = str(journal)
    result["progress_sha256"] = hashlib.sha256(journal.read_bytes()).hexdigest()
    with path.open("x", encoding="utf-8") as output:
        json.dump(_jsonable(result), output, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({"output": str(path), "status": result["status"],
                      "physical_parity": result["physical_parity"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
