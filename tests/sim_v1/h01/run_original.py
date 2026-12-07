"""Run the preserved HTML HOST code against an installed wheel, from any directory.

python -I <absolute-path-to-this-file> --adapter host_robot
Only the source's relative URDF path is provisioned in a fresh temporary CWD.
No project directory is inserted into sys.path. The host_robot source is executed
unchanged. host_batch performs precisely the adapter switch authorized by the
paragraph immediately below the original example, and reports that distinction.
"""

import argparse
from hashlib import sha256
from importlib.resources import files
import json
import os
from pathlib import Path
import tempfile


HOST_SHA256 = "e0a65ed07015e7896bc13f1a348c46b11db716d073e4217524250481cc3910c9"
ASSET_SHA256 = "a909b3ff3d5aeb9a217a81e993d91661ba303e557d533fc88f79769767980d76"
BODY_SHA256 = "8fd3b3073528eff7de210d3cff4175275008f28bc096e5b667b5ac816a111391"
DEVICE_SHA256 = "43e18ae02f4691a41346e2bc91b25372c20b7e51eeb368375952a14d63ae6fb8"


def run_original(*, adapter="host_robot"):
    if adapter not in ("host_robot", "host_batch"):
        raise ValueError("the original HOST example supports host_robot or host_batch")
    script = Path(__file__).with_name("original_target_host.py")
    source = script.read_bytes().replace(b"\r\n", b"\n")
    if sha256(source).hexdigest() != HOST_SHA256:
        raise ValueError("the preserved original HOST source changed")
    asset = files("phymeo.sim").joinpath("arm.urdf").read_bytes()
    if sha256(asset).hexdigest() != ASSET_SHA256:
        raise ValueError("the installed arm differs from the HTML reference asset")
    code = source.decode("utf-8")
    if adapter == "host_batch":
        original = 'adapter="host_robot"'
        if code.count(original) != 1:
            raise ValueError("the documented adapter switch is not unambiguous")
        code = code.replace(original, 'adapter="host_batch"')
    previous = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="phymeo-html-host-") as folder:
        workspace = Path(folder)
        target = workspace / "tests/reference_newton/robot/arm.urdf"
        target.parent.mkdir(parents=True)
        target.write_bytes(asset)
        scope = {"__name__": "__main__", "__file__": str(script)}
        try:
            os.chdir(workspace)
            exec(compile(code, str(script), "exec"), scope)
        finally:
            os.chdir(previous)
    snapshot = scope["snapshot"]
    return {
        "adapter": adapter,
        "source_variant": "verbatim" if adapter == "host_robot" else "documented adapter switch",
        "source_sha256": HOST_SHA256,
        "asset_sha256": ASSET_SHA256,
        "imported_module": scope["ph"].__file__,
        "world_keys": list(snapshot.world_keys),
        "tick": snapshot.stamps[0].tick,
        "time_s": snapshot.time[0],
        "fields": list(snapshot.fields),
        "joint_q": snapshot.joint_q.tolist(),
        "joint_qd": snapshot.joint_qd.tolist(),
        "accepted": list(scope["receipt"].accepted),
    }


def run_original_body():
    """Execute the exact body fragment with its explicit outer CPU context."""
    import phymeo as ph

    script = Path(__file__).with_name("original_body_shape.py")
    source = script.read_bytes().replace(b"\r\n", b"\n")
    if sha256(source).hexdigest() != BODY_SHA256:
        raise ValueError("the preserved original body source changed")
    scope = {"ph": ph, "builder": ph.ModelBuilder(), "device": "cpu"}
    exec(compile(source.decode("utf-8"), str(script), "exec"), scope)
    model = scope["model"]
    body = model.instance(scope["box"]).record.asset
    return {
        "source_variant": "verbatim body fragment; explicit CPU outer context",
        "source_sha256": BODY_SHA256, "imported_module": ph.__file__,
        "device": model.device, "nq": model.nq, "nv": model.nv, "nd": model.nd,
        "initial_q": model.initial_q.tolist(), "mass_kg": body.properties.mass,
        "com_m": body.properties.com, "inertia_com_kg_m2": body.properties.inertia_com,
        "shape_names": [shape.name for shape in body.shapes],
    }


def run_original_device():
    """Run the exact second target fragment, with its declared CUDA outer context.

    Only the first fragment's untouched authoring prefix supplies ph/builder/arm;
    its HOST solver is never constructed. No source imports or fallback are used.
    """
    script = Path(__file__).with_name("original_target_mujoco.py")
    source = script.read_bytes().replace(b"\r\n", b"\n")
    host = script.with_name("original_target_host.py").read_bytes().replace(b"\r\n", b"\n")
    if sha256(source).hexdigest() != DEVICE_SHA256 or sha256(host).hexdigest() != HOST_SHA256:
        raise ValueError("the preserved original device fragment or authoring prefix changed")
    marker = 'model = builder.finalize(device="cpu")'
    code = host.decode("utf-8")
    if code.count(marker) != 1:
        raise ValueError("the original authoring prefix is not unambiguous")
    prefix = code.split(marker)[0]
    asset = files("phymeo.sim").joinpath("arm.urdf").read_bytes()
    if sha256(asset).hexdigest() != ASSET_SHA256:
        raise ValueError("the installed arm differs from the HTML reference asset")
    previous = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="phymeo-html-device-") as folder:
        workspace = Path(folder)
        target = workspace / "tests/reference_newton/robot/arm.urdf"
        target.parent.mkdir(parents=True)
        target.write_bytes(asset)
        scope = {"__name__": "__main__", "__file__": str(script), "device": "cuda"}
        try:
            os.chdir(workspace)
            exec(compile(prefix, str(script.with_name("original_target_host.py")), "exec"), scope)
            exec(compile(source.decode("utf-8"), str(script), "exec"), scope)
        finally:
            os.chdir(previous)
    snapshot, evidence = scope["snapshot"], scope["solver"].diagnostics
    if (snapshot.stamps[0].tick != 1000 or evidence["attempted_steps"] != 1000
            or evidence["backend"] != "mujoco-tyx-cuda"
            or evidence["last_step"]["backend"] != "mujoco-tyx-cuda"
            or evidence["contact_mode"] != "internal" or evidence["native_geometry_count"] != 1
            or evidence["geometry"][0]["source_name"] != "tool/marker"):
        raise RuntimeError("the original device run did not produce the required CUDA evidence")
    return {
        "source_variant": "verbatim device fragment; unchanged HOST authoring prefix; device=cuda",
        "source_sha256": DEVICE_SHA256, "authoring_source_sha256": HOST_SHA256,
        "asset_sha256": ASSET_SHA256, "imported_module": scope["ph"].__file__,
        "world_keys": list(snapshot.world_keys), "tick": snapshot.stamps[0].tick,
        "time_s": snapshot.time[0], "fields": list(snapshot.fields),
        "joint_q": snapshot.joint_q.tolist(), "joint_qd": snapshot.joint_qd.tolist(),
        "accepted": list(scope["receipt"].accepted), "evidence": evidence,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", choices=("host", "body", "device"), default="host")
    parser.add_argument("--adapter", choices=("host_robot", "host_batch"), default="host_robot")
    args = parser.parse_args()
    if args.example != "host" and args.adapter != "host_robot":
        parser.error("only the HOST example selects a HOST solver adapter")
    if args.example == "device":
        result = run_original_device()
    elif args.example == "body":
        result = run_original_body()
    else:
        result = run_original(adapter=args.adapter)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
