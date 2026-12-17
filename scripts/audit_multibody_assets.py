"""Probe unmodified articulation assets through the public SolverPhyCore path."""

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np

from phymeo import sim

FORMATS = {".xml": "mjcf", ".urdf": "urdf", **dict.fromkeys((".usd", ".usda", ".usdc", ".usdz"), "usd")}


def failure(stage, exc):
    return {"stage": stage, "error": type(exc).__name__, "detail": str(exc)}


def run_backend(model, backend):
    stage = "bind"
    try:
        with sim.solvers.SolverPhyCore(model, use_mujoco_tyx=backend != "phycore_cuda") as solver:
            expected = "phycore_cuda" if backend == "phycore_cuda" else "mujoco_tyx"
            if solver.backend != expected:
                raise RuntimeError(f"requested {expected}, loaded {solver.backend}")
            stage = "step"
            start, out = model.state(), model.state()
            receipt = solver.step(start, out, model.control(), dt=.001)
            if receipt.status != sim.StepStatus.ACCEPTED:
                raise RuntimeError(f"{receipt.status}: {receipt.reason}")
            stage = "read"
            q, v = out.joint_q, out.joint_qd
            if not q.size or not v.size:
                raise ValueError("no published dynamic joint coordinates to qualify")
            if out.time != (.001,) or not np.isfinite(q).all() or not np.isfinite(v).all():
                raise ValueError("invalid time or nonfinite published coordinates")
            state = {"backend": solver.backend, "time_s": out.time[0], "q": q.tolist(), "v": v.tolist()}
            try:
                poses = model.kinematics("asset").published_transforms(out, 0)
                if not poses:
                    raise ValueError("no named body transforms")
                for name, pose in poses.items():
                    if pose.shape != (4, 4) or not np.isfinite(pose).all():
                        raise ValueError(f"{name}: invalid world transform")
                    rotation = pose[:3, :3]
                    if not (np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=2e-5)
                            and abs(np.linalg.det(rotation) - 1) <= 2e-5
                            and np.array_equal(pose[3], (0, 0, 0, 1))):
                        raise ValueError(f"{name}: invalid rigid transform")
            except Exception as exc:
                return {**state, **failure("pose", exc)}
            return {**state, "stage": "read", "world_transforms": {k: v.tolist() for k, v in poses.items()}}
    except Exception as exc:
        return failure(stage, exc)


def audit(path):
    report = {"file": str(path), "format": FORMATS[path.suffix.lower()]}
    try:
        report["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        builder = sim.ModelBuilder()
        getattr(builder, "add_" + report["format"])(path, name="asset")
    except Exception as exc:
        return {**report, **failure("import", exc)}

    from tyx.compat import warp as wp
    engines = {}
    for device, names in (("cpu", ("tyx_llvm",)), ("cuda:0", ("tyx_cuda", "phycore_cuda"))):
        try:
            model = builder.finalize(device=device)
        except Exception as exc:
            engines.update({name: failure("finalize", exc) for name in names})
            continue
        with wp.use_cpu_mode("cpu_llvm"):
            for name in names:
                engines[name] = run_backend(model, name)
    return {**report, "engines": engines}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="files or directories (recursively scanned)")
    parser.add_argument("--output", required=True, type=Path, help="JSON results by file and backend")
    args = parser.parse_args()
    files = set()
    for item in args.inputs:
        if not item.exists():
            parser.error(f"missing input: {item}")
        if item.is_dir():
            files.update(p for p in item.rglob("*") if p.is_file() and p.suffix.lower() in FORMATS)
        else:
            if item.suffix.lower() not in FORMATS:
                parser.error(f"unsupported file extension: {item}")
            files.add(item)
    if not files:
        parser.error("no articulation files found")
    # A failed specialization can affect later launches in the same TYX process.
    # File results must be independent of discovery order.
    with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as workers:
        rows = workers.map(audit, sorted(files), chunksize=1)
    args.output.write_text(json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    passed = sum("engines" in row and all("error" not in result for result in row["engines"].values())
                 for row in rows)
    print(f"{passed}/{len(rows)} assets reached first-step state and pose readback on all three backends")
    return int(passed != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
