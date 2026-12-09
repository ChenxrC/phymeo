"""Reproducible H08 build and compiler-free consumption from an installed wheel.

Build: python -m phymeo.sim._aot_smoke export --bundle NEW --target sm_89 --output NEW.json
Load:  python -I -m phymeo.sim._aot_smoke consume --bundle B --reference BUILD.json --output NEW.json
The consume command installs compiler/import/process guards before loading any
CUBIN. --require-no-tyx additionally requires TYX to be absent, not just blocked.
"""

import argparse
import hashlib
import importlib.abc
import importlib.util
import json
import sys
from pathlib import Path

from ._aot import AotDevice, ModelBundle, export_model_bundle
from ._builder import ModelBuilder

FIELDS = ("q", "qd", "drive_effort", "generalized_applied")


def inputs():
    builder = ModelBuilder(world_key=17)
    arm = builder.add_urdf(Path(__file__).with_name("arm.urdf"), name="arm")
    builder.set_drive(arm, kp=[10, 10], kd=[1, 1], effort_limit=[12, 8])
    model = builder.finalize()
    return model, arm


def packet(model, arm, step):
    control = model.control()
    control.set_joint_targets(arm, q=[0, 0], feedforward=[0.1 + (step % 7) / 1024, 0.2])
    return control.freeze()


def frame_bytes(frame):
    return b"".join(getattr(frame, field).tobytes() for field in FIELDS)


class _NoCompiler(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("tyx", "llvmlite", "clang") or "nvrtc" in fullname.lower():
            raise ImportError("H08 strict consumer forbids compiler module: " + fullname)
        return None


def forbid_compilation(*, require_no_tyx=False):
    present = importlib.util.find_spec("tyx") is not None
    if require_no_tyx and present:
        raise RuntimeError("TYX must be absent in this isolated consumer")
    if any(k == "tyx" or k.startswith("tyx.") or "nvrtc" in k.lower() for k in sys.modules):
        raise RuntimeError("compiler already imported before strict consumer guard")
    sys.meta_path.insert(0, _NoCompiler())

    def audit(event, args):
        if event in ("subprocess.Popen", "os.system", "os.posix_spawn", "os.spawn"):
            raise RuntimeError("strict AOT consumer forbids process-based compilation")
        if (
            event == "ctypes.dlopen"
            and args
            and any(
                token in str(args[0]).lower() for token in ("nvrtc", "nvptxcompiler", "nvjitlink")
            )
        ):
            raise RuntimeError("strict AOT consumer forbids compiler/linker DLL")

    sys.addaudithook(audit)
    return dict(
        tyx_installed=present,
        compiler_imports_blocked=True,
        child_processes_blocked=True,
        nvrtc_library_blocked=True,
    )


def run(
    operation,
    *,
    bundle_path,
    output,
    target=None,
    reference=None,
    steps=1000,
    dt=1 / 1024,
    cache_root=None,
    require_no_tyx=False,
    expected_sha256=None,
):
    if type(steps) is not int or not 1 <= steps <= 100000:
        raise ValueError("steps must be in [1,100000]")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    guard = None
    if operation == "consume":
        guard = forbid_compilation(require_no_tyx=require_no_tyx)
        bundle = ModelBundle.load(bundle_path, expected_sha256=expected_sha256)
        model = bundle.build_model()
        arm = model.instances[0].handle
    else:
        model, arm = inputs()
    if operation == "export":
        bundle = export_model_bundle(
            model, bundle_path, target=target, joint_limits="metadata_only", cache_root=cache_root
        )
        from ._device_tyx import DeviceTyx

        owner = DeviceTyx(model, mode="cuda", joint_limits="metadata_only", cache_root=cache_root)
    elif operation == "consume":
        owner = AotDevice(model, bundle, joint_limits="metadata_only")
    else:
        raise ValueError("unknown operation")
    trace = hashlib.sha256()
    step_hashes = []
    try:
        initial = owner.read_frame()
        for step in range(steps):
            frame = owner.advance(packet(model, arm, step), dt)
            data = frame_bytes(frame)
            trace.update(data)
            step_hashes.append(hashlib.sha256(data).hexdigest())
        result = dict(
            schema="phymeo-aot-fixed-tree-smoke-v1",
            operation=operation,
            manifest_sha256=bundle.sha256,
            target=bundle.target,
            physics_fingerprint=model.physical_fingerprint,
            build_key=model.build_key,
            steps=steps,
            dt=dt,
            initial_tick=initial.tick,
            final_tick=frame.tick,
            final_time_s=frame.time_s,
            trace_sha256=trace.hexdigest(),
            per_step_sha256=step_hashes,
            final={field: getattr(frame, field).tolist() for field in FIELDS},
            consumer_guard=guard,
            imported_tyx=any(k == "tyx" or k.startswith("tyx.") for k in sys.modules),
        )
        if operation == "consume":
            result["runtime"] = owner.diagnostics()
            owner.reset()
            replay = owner.advance(packet(model, arm, 0), dt)
            if hashlib.sha256(frame_bytes(replay)).hexdigest() != step_hashes[0]:
                raise AssertionError("reset did not reproduce the complete first step")
            result["reset_replay_exact"] = True
        if reference is not None:
            previous = json.loads(Path(reference).read_text(encoding="utf-8"))
            for key in (
                "manifest_sha256",
                "target",
                "physics_fingerprint",
                "build_key",
                "steps",
                "dt",
                "final_tick",
                "final_time_s",
                "trace_sha256",
                "per_step_sha256",
                "final",
            ):
                if result[key] != previous[key]:
                    raise AssertionError("AOT/direct mismatch: " + key)
            result["reference_sha256"] = hashlib.sha256(Path(reference).read_bytes()).hexdigest()
            result["all_steps_all_four_fields_bitwise_equal"] = True
    finally:
        owner.close()
    if operation == "consume":
        result["closed_runtime"] = owner.diagnostics()
        if (
            result["closed_runtime"]["owned_device_bytes"]
            or result["closed_runtime"]["loaded_modules"]
        ):
            raise AssertionError("AOT device resources remain owned after close")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("export", "consume"))
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target")
    parser.add_argument("--reference")
    parser.add_argument("--expected-sha256")
    parser.add_argument("--require-no-tyx", action="store_true")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--dt", type=float, default=1 / 1024)
    parser.add_argument("--cache-root")
    args = parser.parse_args()
    run(
        args.operation,
        bundle_path=args.bundle,
        output=args.output,
        target=args.target,
        reference=args.reference,
        steps=args.steps,
        dt=args.dt,
        cache_root=args.cache_root,
        require_no_tyx=args.require_no_tyx,
        expected_sha256=args.expected_sha256,
    )


if __name__ == "__main__":
    main()
