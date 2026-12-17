"""Time one Panda startup per process. Each nested timing includes its children."""
import argparse
import json
import time
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import numpy as np
from benchmark_articulated_contact import build, run
from tyx.backends import cuda_runtime as cuda
from tyx.graph import Graph
from tyx.kernel import KernelFunction

from phymeo.backends._articulated_plan import MotionPlan
from phymeo.backends._coupled_graph import CoupledGraph
from phymeo.backends._elastic_workspace import ElasticWorkspace
from phymeo.backends._phycore_graph import PreparedStepGraphs
from phymeo.backends.phycore_runtime import PhyCoreRuntime
from phymeo.sim._phycore import SolverPhyCore


def profile(tyx, method, block, steps, gap_ms):
    """Instrument startup only. No extra GPU synchronizations in the timed path."""
    stats = defaultdict(lambda: {"calls": 0, "seconds": 0.})
    stack = []

    def meter(owner, method_name, label):
        original = getattr(owner, method_name)

        @wraps(original)
        def measure(*args, **kwargs):
            stack.append(label)
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = time.perf_counter()-start
                entry = stats["/".join(stack)]
                entry["calls"] += 1
                entry["seconds"] += elapsed
                stack.pop()

        scope.enter_context(patch.object(owner, method_name, measure))

    scene = build("pad", block)
    with ExitStack() as scope:
        for cls, name in ((SolverPhyCore, "solver"), (PhyCoreRuntime, "runtime"),
                          (CoupledGraph, "plan"), (ElasticWorkspace, "elastic"), (MotionPlan, "motion")):
            meter(cls, "__init__", name)
        meter(PreparedStepGraphs, "prepare", "standalone")
        meter(PhyCoreRuntime, "_enqueue_step_work", "rigid")
        meter(Graph, "__exit__", "instantiate")
        meter(KernelFunction, "_lower_for_fingerprint", "lower")
        meter(KernelFunction, "_compile_gpu_module", "module")
        meter(cuda, "_compile_to_cubin", "nvrtc")
        meter(cuda.CompiledCudaKernel, "__init__", "load")
        data = run(scene, method, tyx, True, steps, gap_ms)
    return {"timings": dict(stats), "first_ms": float(data["ms"][0]),
            "hot_ms_p50_p95_max": np.percentile(data["ms"][5:], [50, 95, 100]).tolist()}, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tyx", action="store_true")
    parser.add_argument("--method", choices=("xpbd", "vbd"), default="xpbd")
    parser.add_argument("--cloth", action="store_true")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--gap-ms", type=float, default=8.)
    parser.add_argument("--output", type=Path, required=True, help="Prefix for JSON timings and NPZ traces")
    args = parser.parse_args()
    if args.steps < 6 or not np.isfinite(args.gap_ms) or args.gap_ms < 0:
        parser.error("expected at least 6 steps and a finite nonnegative pause")
    report, traces = profile(args.tyx, args.method, not args.cloth, args.steps, args.gap_ms)
    report["backend"] = "mujoco_tyx" if args.tyx else "native"
    report["method"] = args.method
    report["mesh"] = "cloth" if args.cloth else "block"
    report["gap_ms"] = args.gap_ms
    np.savez(f"{args.output}.npz", **traces)
    Path(f"{args.output}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["backend"], "first ms", report["first_ms"], "hot P50/P95/max", report["hot_ms_p50_p95_max"])
