"""Small real TYX run and bounded synchronous measurements; no device autodetection.

Run ``python -m phymeo.sim._device_smoke --mode interpret --compare-host``.
CUDA is selected explicitly with --mode cuda. Failure exits nonzero, without fallback.
"""

import argparse
import json
import platform
import sys
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from time import perf_counter

import numpy as np

from ._builder import ModelBuilder
from ._device_tyx import DeviceTyx

COUNTERS = (
    "device_allocations", "device_owned_bytes", "control_uploaded_bytes",
    "status_downloaded_bytes", "snapshot_downloaded_bytes", "tree_state_reads",
    "submitted_kernels", "synchronizations", "completed_steps", "accepted_world_steps",
    "rejected_world_steps", "failed_steps",
)


def _jsonable(value):
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _tyx_metadata():
    distribution = metadata.distribution("tyx-compute")
    direct = distribution.read_text("direct_url.json")
    return {"version": distribution.version, "direct_url": None if direct is None else json.loads(direct)}


def _positive(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def run(*, mode, steps=4, warmup=1, dt=1 / 1024, cache_root=None, compare_host=False):
    """Return actual measurements; construction/imports, first advance and later steps differ.

    Later-step wall times include held-control upload, synchronization and complete
    readback. They exclude authoring, warmup, HOST reference and JSON serialization.
    No measurement is described as a device-kernel-only time or training throughput.
    """
    if (type(steps) is not int or steps <= 0 or type(warmup) is not int or warmup <= 0):
        raise ValueError("steps and warmup must be positive integers")
    started = perf_counter()
    builder = ModelBuilder(world_key=17)
    arm = builder.add_urdf(Path(__file__).with_name("arm.urdf"), name="arm")
    builder.set_drive(arm, kp=[10, 10], kd=[1, 1], effort_limit=[12, 8])
    model = builder.finalize()
    control = model.control()
    control.set_joint_targets(arm, q=[0, 0], feedforward=[0.1, 0.2])
    packet = control.freeze()
    authoring_s = perf_counter() - started
    started = perf_counter()
    device = DeviceTyx(model, mode=mode, joint_limits="metadata_only", cache_root=cache_root)
    construction_s = perf_counter() - started
    frames = []
    durations = []
    with device:
        for index in range(warmup):
            started = perf_counter()
            frames.append(device.advance(packet, dt))
            elapsed = perf_counter() - started
            if index == 0:
                first_s = elapsed
        before = device.stats()["compiled_scene"]["batch"]
        for _ in range(steps):
            started = perf_counter()
            frames.append(device.advance(packet, dt))
            durations.append(perf_counter() - started)
        after = device.stats()["compiled_scene"]["batch"]
        counters = {key: after[key] - before[key] for key in COUNTERS if key in before and key in after}
        final_stats = device.stats()
        # Independently inspect reset while the owner is still live. Its costs and
        # allocations are outside the step timing/counter interval above.
        reset = device.reset()
        if reset.tick != 0 or reset.generation != 1 or reset.time_s != 0:
            raise AssertionError("smoke reset did not return a new step-zero generation")
        np.testing.assert_array_equal(reset.q, model.initial_q.astype(np.float32))
        np.testing.assert_array_equal(reset.qd, model.initial_qd.astype(np.float32))
    expected = steps + warmup
    if frames[-1].tick != expected or len(frames) != expected:
        raise AssertionError("smoke did not produce one frame per requested step")
    reference = None
    if compare_host:
        from ._host_batch import HostBatch

        host = HostBatch(model)
        errors = []
        try:
            for native in frames:
                baseline = host.advance(packet, native.effective_dt_s)
                if baseline.tick != native.tick or baseline.time_s != native.time_s:
                    raise AssertionError("HOST/device physical clocks differ")
                errors.append({
                    "q_max_abs": float(np.max(np.abs(baseline.q - native.q))),
                    "qd_max_abs": float(np.max(np.abs(baseline.qd - native.qd))),
                })
                np.testing.assert_allclose(native.q, baseline.q, rtol=3e-5, atol=2e-7)
                np.testing.assert_allclose(native.qd, baseline.qd, rtol=3e-5, atol=2e-7)
        finally:
            host.close()
        reference = {"backend": "host", "dt": "same effective dt", "rtol": 3e-5,
                     "atol": 2e-7, "per_frame_error": errors}
    frame = frames[-1]
    return _jsonable({
        "schema": "phymeo-sim-device-smoke-v1", "status": "passed",
        "python": sys.executable, "python_version": platform.python_version(),
        "source_module": str(Path(__file__).resolve()), "tyx": _tyx_metadata(),
        "mode": mode, "execution": "CPU interpreter" if mode == "interpret" else "CUDA",
        "model_fingerprint": model.fingerprint, "asset_sha256": model.instances[0].record.source_sha256,
        "world_count": 1, "precision": "float32", "contact_mode": "none",
        "joint_limits": "metadata_only", "compilation": "jit", "cache_state": "unclassified",
        "cache_root": None if cache_root is None else str(Path(cache_root).resolve()),
        "warmup_steps": warmup, "measured_steps": steps, "requested_dt_s": dt,
        "effective_dt_s": frame.effective_dt_s,
        "timings_s": {"authoring": authoring_s, "construction_including_lazy_runtime_import": construction_s,
                      "first_advance": first_s, "later_advances": durations,
                      "later_advance_median": float(np.median(durations)),
                      "later_advance_p95": float(np.percentile(durations, 95))},
        "measurement_scope": "control upload + one original step + sync + complete FP32 readback",
        "counter_delta_measured_steps": counters, "stats_before_reset": final_stats,
        "final": {"runtime_id": frame.runtime_id, "generation": frame.generation,
                  "tick": frame.tick, "time_s": frame.time_s, "q": frame.q, "qd": frame.qd,
                  "drive_effort": frame.drive_effort, "generalized_applied": frame.generalized_applied},
        "reset": {"generation": reset.generation, "tick": reset.tick, "time_s": reset.time_s},
        "host_comparison": reference,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("interpret", "cuda"))
    parser.add_argument("--steps", type=_positive, default=4)
    parser.add_argument("--warmup", type=_positive, default=1)
    parser.add_argument("--dt", type=float, default=1 / 1024)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--compare-host", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(mode=args.mode, steps=args.steps, warmup=args.warmup, dt=args.dt,
                 cache_root=args.cache_root, compare_host=args.compare_host)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
