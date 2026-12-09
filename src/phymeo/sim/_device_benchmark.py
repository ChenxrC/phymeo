"""PR06-C: equal-output legacy-device versus DeviceTyx measurements, never HOST.

Example: python -m phymeo.sim._device_benchmark --mode cuda --output run.json
Defaults are five paired repetitions of 1000 measured steps after 100 warmup steps.
No benchmark executes at import. A backend failure is not replaced by another mode.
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

from ..backends._resident_tree_world import TreeWorldCheckpoint
from ..builders.scene_compiler import ArticulationWorld, SceneDeclaration, compile_scene
from ..core.validation import finite_real
from ._builder import ModelBuilder
from ._device_smoke import _jsonable, _positive, _tyx_metadata
from ._device_tyx import DeviceTyx
from ._host_common import prepare_host

FIELDS = ("q", "qd", "drive_effort", "generalized_applied")
EVENT_COUNTERS = (
    "device_allocations", "submitted_kernels", "launch_attempts", "synchronizations",
    "completed_steps", "accepted_world_steps", "rejected_world_steps", "failed_steps",
    "aborted_batch_steps", "recovery_sync_attempts",
)


class _LegacyDevice:
    """The existing device compiler with one explicit full snapshot on each step."""

    def __init__(self, model, mode, cache_root):
        self.spec = prepare_host(model)
        spec = self.spec
        self.scene = compile_scene(SceneDeclaration((ArticulationWorld(
            spec.world, spec.asset, spec.initial_state, robot_body=spec.body,
            kp=spec.kp, kd=spec.kd, effort_limit=spec.effort_limit,
            initial_control=spec.command(model.control().freeze()),
        ),)), backend=mode, cache_root=cache_root)
        try:
            tick, time, values = self._read()
            if tick != 0 or time != 0:
                raise AssertionError("legacy device did not initialize at step zero")
            np.testing.assert_array_equal(values[0], model.initial_q.astype(np.float32))
            np.testing.assert_array_equal(values[1], model.initial_qd.astype(np.float32))
        except BaseException as error:
            try:
                self.scene.close()
            except Exception as cleanup:
                error.add_note(f"legacy benchmark initialization cleanup failed: {cleanup!r}")
            raise

    def _read(self):
        snapshot = self.scene.snapshot((self.spec.world,))[self.spec.world]
        raw = snapshot.raw
        if type(raw) is not TreeWorldCheckpoint or raw.world != self.spec.world:
            raise TypeError("legacy device benchmark requires the actual fixed-tree checkpoint")
        if raw.tick != snapshot.tick:
            raise ValueError("legacy device snapshot and checkpoint ticks differ")
        arrays = tuple(np.asarray(value, dtype=np.float32) for value in (
            raw.position, raw.velocity, raw.applied_effort, raw.generalized_applied,
        ))
        return snapshot.tick, snapshot.time_s, arrays

    def advance(self, packet, dt):
        # Both routes lower the same D-order packet on every call and upload the
        # same complete command, even when the held input is unchanged.
        self.scene.set_controls({self.spec.world: self.spec.command(packet)})
        accepted = self.scene.step(dt)
        if dict(accepted) != {self.spec.world: True}:
            raise AssertionError("legacy device did not confirm exactly one accepted world")
        return self._read()

    def stats(self):
        return self.scene.stats()

    def close(self):
        self.scene.close()


class _PublicDevice:
    def __init__(self, model, mode, cache_root):
        self.owner = DeviceTyx(
            model, mode=mode, joint_limits="metadata_only", cache_root=cache_root,
        )

    def advance(self, packet, dt):
        frame = self.owner.advance(packet, dt)
        # advance already made the single physical snapshot. read_frame is a
        # cached publication; calling another scene.snapshot here would be unfair.
        return frame.tick, frame.time_s, tuple(getattr(frame, field) for field in FIELDS)

    def stats(self):
        return self.owner.stats()["compiled_scene"]

    def close(self):
        self.owner.close()


def _counter_delta(before, after):
    names = sorted(set(EVENT_COUNTERS) | {
        name for name in before
        if name.endswith(("_uploaded_bytes", "_downloaded_bytes", "_host_read_bytes", "_reads"))
    })
    values, unavailable = {}, []
    for name in names:
        if name not in before or name not in after:
            unavailable.append(name)
            continue
        a, b = before[name], after[name]
        if type(a) is not int or type(b) is not int or b < a:
            raise ValueError(f"invalid cumulative instrumented counter {name}")
        values[name] = b - a
    downloaded = {key: value for key, value in values.items() if key.endswith("_downloaded_bytes")}
    host_read = {key: value for key, value in values.items() if key.endswith("_host_read_bytes")}
    return {
        "delta": values, "unavailable": unavailable,
        "instrumented_d2h_bytes": sum(downloaded.values()), "d2h_categories": downloaded,
        "instrumented_host_read_bytes": sum(host_read.values()), "host_read_categories": host_read,
        "instrumented_synchronizations": values.get("synchronizations"),
    }


def _trace_digest(trace):
    digest = hashlib.sha256()
    for array in trace:
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _measure(model, packet, *, route, mode, steps, warmup, dt, cache_root, step_latency):
    factory = _LegacyDevice if route == "legacy_compile_scene" else _PublicDevice
    started = perf_counter()
    owner = factory(model, mode, cache_root)
    construction_s = perf_counter() - started
    primary_error = None
    try:
        started = perf_counter()
        owner.advance(packet, dt)
        first_advance_s = perf_counter() - started
        started = perf_counter()
        for _ in range(warmup - 1):
            owner.advance(packet, dt)
        remaining_warmup_s = perf_counter() - started
        # Allocate the equal application output sink before measuring either route.
        values = np.empty((steps, len(FIELDS), model.nq), dtype=np.float32)
        ticks = np.empty(steps, dtype=np.int64)
        times = np.empty(steps, dtype=np.float64)
        # Timestamp completed application outputs. No extra device synchronization.
        ends_ns = np.empty(steps + 1, dtype=np.int64) if step_latency else None
        before = _jsonable(owner.stats())
        measured_start_ns = time_ns()
        started = perf_counter()
        if ends_ns is not None:
            ends_ns[0] = perf_counter_ns()
        for i in range(steps):
            tick, time, fields = owner.advance(packet, dt)
            ticks[i], times[i] = tick, time
            for j, field in enumerate(fields):
                values[i, j] = field
            if ends_ns is not None:
                ends_ns[i + 1] = perf_counter_ns()
        elapsed = perf_counter() - started
        measured_end_ns = time_ns()
        after = _jsonable(owner.stats())
        # All inspections, hashes, statistics and serialization are outside timing.
        expected_ticks = np.arange(warmup + 1, warmup + steps + 1, dtype=np.int64)
        np.testing.assert_array_equal(ticks, expected_ticks)
        np.testing.assert_array_equal(times, expected_ticks * float(np.float32(dt)))
        if not np.isfinite(values).all():
            raise AssertionError("nonfinite physical output in measured trajectory")
        counters = _counter_delta(before["batch"], after["batch"])
        for key in ("completed_steps", "accepted_world_steps"):
            if counters["delta"].get(key) != steps:
                raise AssertionError(f"measured {key} does not equal requested steps")
        for key in ("failed_steps", "rejected_world_steps", "aborted_batch_steps"):
            if counters["delta"].get(key, 0):
                raise AssertionError(f"measured trajectory has nonzero {key}")
        trace = (ticks, times, values)
        report = {
            "route": route, "declaration_identity": before["declaration_identity"],
            "construction_s": construction_s, "first_advance_s": first_advance_s,
            "remaining_warmup_s": remaining_warmup_s,
            "measurement_wall_time_ns": [measured_start_ns, measured_end_ns],
            "measured_steps": steps, "elapsed_s": elapsed,
            "steps_per_s": steps / elapsed, "mean_step_s": elapsed / steps,
            "counters": counters,
            "memory": {
                "instrumented_owned_bytes_before": before["batch"].get("device_owned_bytes"),
                "instrumented_owned_bytes_after": after["batch"].get("device_owned_bytes"),
                "peak_device_memory_bytes": None,
                "peak_availability": "not_sampled",
                "reason": "endpoints are live owned buffers, not a peak or driver/process VRAM total; independent sampling is required",
            },
            "trace_sha256": _trace_digest(trace),
            "final": {"tick": int(ticks[-1]), "time_s": float(times[-1]),
                      **{field: values[-1, i].tolist() for i, field in enumerate(FIELDS)}},
            "stats_before": before, "stats_after": after,
        }
        if ends_ns is not None:
            samples = np.diff(ends_ns)
            report["step_latency_ns"] = {
                "samples": samples.tolist(),
                "p95": int(np.quantile(samples, 0.95, method="inverted_cdf")),
            }
        return report, trace
    except BaseException as error:
        primary_error = error
        raise
    finally:
        try:
            owner.close()
        except Exception as cleanup:
            if primary_error is None:
                raise
            primary_error.add_note(f"benchmark owner cleanup failed: {cleanup!r}")


def _parity(first, second):
    exact = all(a.tobytes() == b.tobytes() for a, b in zip(first, second, strict=True))
    errors = np.max(np.abs(first[2].astype(np.float64) - second[2].astype(np.float64)), axis=(0, 2))
    return {"all_output_bits_equal": exact,
            "per_field_max_abs": dict(zip(FIELDS, errors.tolist(), strict=True))}


def _benchmark_inputs():
    builder = ModelBuilder(world_key=17)
    asset_path = Path(__file__).with_name("arm.urdf")
    arm = builder.add_urdf(asset_path, name="arm")
    builder.set_drive(arm, kp=[10, 10], kd=[1, 1], effort_limit=[12, 8])
    model = builder.finalize()
    control = model.control()
    control.set_joint_targets(arm, q=[0, 0], feedforward=[0.1, 0.2])
    return model, control.freeze(), asset_path


def run(*, mode, repetitions=5, steps=1000, warmup=100, dt=1 / 1024, cache_root=None,
        emit=None, step_latency=False):
    """Measure paired equal-output routes serially, retaining exact full-trajectory parity.

    emit receives completed-route and parity records after timed sections. This
    function never compares a device time with HOST or labels a JIT cache as AOT.
    """
    if mode not in ("interpret", "cuda"):
        raise ValueError("benchmark mode must be interpret or cuda; no HOST comparator")
    for name, value in (("repetitions", repetitions), ("steps", steps), ("warmup", warmup)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    dt = finite_real(dt, "dt")
    with np.errstate(over="ignore", invalid="ignore"):
        effective_dt = float(np.float32(dt))
    if dt <= 0 or not np.isfinite(effective_dt) or effective_dt <= 0:
        raise ValueError("dt must be positive finite FP32")
    publish = (lambda event: None) if emit is None else emit
    model, packet, asset_path = _benchmark_inputs()
    manifest = {
        "schema": "phymeo-device-same-output-benchmark-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode, "execution": "CPU interpreter" if mode == "interpret" else "CUDA",
        "precision": "float32", "authoring_precision": model.precision,
        "joint_limits": "metadata_only", "contact_mode": "none", "world": 17,
        "repetitions": repetitions, "steps_per_repetition_per_route": steps, "warmup_steps": warmup,
        "full_5x1000_protocol": repetitions == 5 and steps == 1000,
        "requested_dt_s": dt, "effective_dt_s": effective_dt,
        "model_fingerprint": model.fingerprint, "build_key": model.build_key,
        "asset_source": str(asset_path.resolve()), "asset_sha256": model.instances[0].record.source_sha256,
        "input": {"q": model.initial_q.tolist(), "qd": model.initial_qd.tolist(),
                  "kp": [10, 10], "kd": [1, 1], "effort_limit": [12, 8],
                  "target_q": packet.target_q.tolist(), "target_qd": packet.target_qd.tolist(),
                  "feedforward": packet.feedforward.tolist()},
        "output": {"fields": list(FIELDS), "dtype": "float32", "shape_per_field": [model.nq],
                   "tick_dtype": "int64", "time_dtype": "float64", "frequency": "every step"},
        "measurement_scope": "packet lowering + control upload + one physical step + full snapshot + equal trajectory sink",
        "step_latency": "CPU wall time between completed outputs; nearest-rank P95"
                        if step_latency else "not sampled",
        "excluded": "authoring, construction, warmup, stats calls, parity checks, hashing, JSON and cleanup",
        "cache_root": None if cache_root is None else str(Path(cache_root).resolve()),
        "compilation": "jit", "cache_state": "unclassified; shared path; no cache deletion or AOT claim",
        "python": sys.executable, "python_version": platform.python_version(), "platform": platform.platform(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "physical_device_identity": "not exposed by these runtime stats; attach executor device inventory if required",
        "tyx": _tyx_metadata(), "source_module": str(Path(__file__).resolve()),
        "source_module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    publish({"event": "manifest", "data": manifest})
    repetitions_out, ratios = [], []
    names = ("legacy_compile_scene", "device_tyx")
    for repetition in range(repetitions):
        order = names if repetition % 2 == 0 else tuple(reversed(names))
        reports, traces = {}, {}
        for route in order:
            publish({"event": "route_started", "repetition": repetition + 1, "route": route})
            report, trace = _measure(
                model, packet, route=route, mode=mode, steps=steps, warmup=warmup, dt=dt,
                cache_root=cache_root, step_latency=step_latency,
            )
            reports[route], traces[route] = report, trace
            publish({"event": "route_completed", "repetition": repetition + 1, "data": report})
        if reports[names[0]]["declaration_identity"] != reports[names[1]]["declaration_identity"]:
            raise AssertionError("the two routes compiled different physical declarations")
        parity = _parity(traces[names[0]], traces[names[1]])
        publish({"event": "pair_parity", "repetition": repetition + 1, "data": parity})
        if not parity["all_output_bits_equal"]:
            raise AssertionError("same-device output bits differ; performance comparison is not qualified")
        ratio = reports[names[1]]["elapsed_s"] / reports[names[0]]["elapsed_s"]
        ratios.append(ratio)
        repetitions_out.append({"repetition": repetition + 1, "order": list(order),
                                "routes": reports, "parity": parity,
                                "public_over_legacy_wall_ratio": ratio})
    summary = {}
    for route in names:
        rates = [item["routes"][route]["steps_per_s"] for item in repetitions_out]
        summary[route] = {"steps_per_s": rates, "median_steps_per_s": float(np.median(rates)),
                          "min_steps_per_s": min(rates), "max_steps_per_s": max(rates)}
        if step_latency:
            samples = np.concatenate([
                item["routes"][route]["step_latency_ns"]["samples"] for item in repetitions_out
            ])
            summary[route]["timed_steps"] = len(samples)
            summary[route]["pooled_p95_ms"] = int(
                np.quantile(samples, 0.95, method="inverted_cdf")
            ) / 1e6
    summary["public_over_legacy_wall_ratio_median"] = float(np.median(ratios))
    return {**manifest, "status": "passed", "repetitions_data": repetitions_out, "summary": summary,
            "limits": [
                "synchronous end-to-end interface throughput, not device-kernel or training throughput",
                "instrumented transfer/synchronization counters do not cover uninstrumented driver work",
                "interpret host-read bytes and CUDA D2H bytes have different physical meanings",
                "peak device memory is not measured; endpoint buffer counts cannot establish it",
                "construction/first-step times have unclassified cache state and order effects",
            ]}


def _sample_one_route(route, *, output, steps, warmup, dt, cache_root):
    """Sample one process and CUDA adapter. Use a new interpreter for its comparator."""
    from ._device_graph_memory import WindowsProcessMemory

    output.parent.mkdir(parents=True, exist_ok=True)
    raw = output.with_suffix(output.suffix + ".memory.jsonl")
    if output.exists() or raw.exists():
        raise FileExistsError("choose new memory evidence paths")
    model, packet, asset = _benchmark_inputs()
    sampler = WindowsProcessMemory(raw)
    try:
        sampler.start()
        report, _ = _measure(model, packet, route=route, mode="cuda", steps=steps,
                             warmup=warmup, dt=dt, cache_root=cache_root, step_latency=False)
    finally:
        sampler.stop()
    measurement = sampler.report(*report["measurement_wall_time_ns"])
    result = {
        "schema": "phymeo-single-route-process-memory-v1", "route": route,
        "pid": os.getpid(), "steps": steps, "warmup": warmup, "dt": dt,
        "asset_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
        "model_fingerprint": model.physical_fingerprint, "build_key": model.build_key,
        "environment": _tyx_metadata(), "trace_sha256": report["trace_sha256"],
        "counters": report["counters"], "memory": measurement, "final": report["final"],
        "samples_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
    print(json.dumps({"output": str(output), "route": route, "samples": measurement["sample_count"],
                      "observed_peak_dedicated_bytes": measurement["peak_dedicated_bytes"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("interpret", "cuda"))
    parser.add_argument("--memory-route", choices=("legacy_compile_scene", "device_tyx"),
                        help="measure one route in this process with independent WDDM sampling")
    parser.add_argument("--repetitions", type=_positive, default=5)
    parser.add_argument("--steps", type=_positive, default=1000)
    parser.add_argument("--warmup", type=_positive, default=100)
    parser.add_argument("--dt", type=float, default=1 / 1024)
    parser.add_argument("--step-latency", action="store_true",
                        help="retain each complete synchronous step latency and report pooled P95")
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.memory_route:
        if args.mode != "cuda" or args.step_latency:
            parser.error("--memory-route requires CUDA without throughput/latency collection")
        _sample_one_route(args.memory_route, output=output, steps=args.steps,
                          warmup=args.warmup, dt=args.dt, cache_root=args.cache_root)
        return
    progress = output.with_suffix(output.suffix + ".progress.jsonl")
    if output.exists() or progress.exists():
        raise FileExistsError("choose a new output name; benchmark evidence is never overwritten")
    output.parent.mkdir(parents=True, exist_ok=True)
    events = []
    with progress.open("x", encoding="utf-8") as stream:
        def emit(event):
            events.append(event)
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()

        try:
            result = run(mode=args.mode, repetitions=args.repetitions, steps=args.steps,
                         warmup=args.warmup, dt=args.dt, cache_root=args.cache_root, emit=emit,
                         step_latency=args.step_latency)
        except BaseException as error:
            result = {"schema": "phymeo-device-same-output-benchmark-v1", "status": "failed",
                      "error_type": type(error).__name__, "error": str(error),
                      "notes": getattr(error, "__notes__", []),
                      "completed_events": events, "progress": str(progress)}
            with output.open("x", encoding="utf-8") as target:
                json.dump(result, target, ensure_ascii=False, indent=2, allow_nan=False)
            raise
    with output.open("x", encoding="utf-8") as target:
        json.dump(result, target, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({"status": result["status"], "output": str(output), "summary": result["summary"]},
                     ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
