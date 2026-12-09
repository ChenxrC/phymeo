"""Capture the two public HOST paths on the original PR00 inputs."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import phymeo as ph
from phymeo.builders.scene_compiler import ArticulationWorld, SceneDeclaration, compile_scene
from phymeo.training.resident_stepper import PhysicsStepFailure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def load_inputs():
    manifest = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    resource = ROOT / manifest["asset"]["path"]
    if hashlib.sha256(resource.read_bytes()).hexdigest() != manifest["asset"]["sha256"]:
        raise ValueError("PR00 input URDF differs from the recorded asset")
    return manifest, resource


def _frame(observation, address, *, q, v, time_s, tick):
    joint = observation.robots[address]
    return {
        "tick": tick,
        "time_s": time_s,
        "q": q.tolist(),
        "v": v.tolist(),
        "drive_effort": joint.drive_effort.tolist(),
        "contact_effort": joint.contact_effort.tolist(),
    }


def capture(route, case):
    spec, resource = load_inputs()
    world, body = spec["world"], spec["robot_body"]
    address = (world, body)
    initial = ph.RobotState(np.array(spec["q0"], dtype=float), np.array(spec["v0"], dtype=float))
    gains = {key: np.array(spec[key], dtype=float) for key in ("kp", "kd", "effort_limit")}
    cmd = ph.RobotCommand(
        target_q=np.array(spec["target_q"], dtype=float),
        feedforward=np.array(spec["cases"][case], dtype=float),
    )
    if route == "direct":
        builder = ph.ContactSceneBuilder(gravity=spec["gravity_m_s2"])
        builder.add_urdf(body, resource, world=world, robot_state=initial, **gains)
        scene = builder.build(backend=spec["backend"])
    elif route == "compiled":
        asset = ph.load_urdf(resource, gravity=spec["gravity_m_s2"])
        declaration = ArticulationWorld(world, asset, initial, robot_body=body, **gains)
        scene = compile_scene(SceneDeclaration((declaration,)), backend=spec["backend"])
    else:
        raise ValueError(f"unknown HOST route {route!r}")

    def snapshot():
        if route == "compiled":
            row = scene.snapshot()[world]
            return _frame(row.raw, address, q=row.q, v=row.v, time_s=row.time_s, tick=row.tick)
        obs = scene.observe()
        state = scene.state
        joint = state.robots[address]
        return _frame(obs, address, q=joint.q, v=joint.v, time_s=state.time_s, tick=obs.step_number)

    with scene:
        frames = [snapshot()]
        acceptance = []
        failure = None
        if route == "compiled":
            scene.set_controls({world: cmd})
        for attempt in range(1, spec["max_attempts"] + 1):
            try:
                if route == "direct":
                    scene.step(spec["dt_s"], actions={body: cmd})
                else:
                    mask = scene.step(spec["dt_s"])
                    if dict(mask) != {world: True}:
                        raise AssertionError(f"unexpected publication mask {mask}")
            except (ValueError, PhysicsStepFailure) as exc:
                failure = {"attempt": attempt, "type": type(exc).__name__, "message": str(exc)}
                if isinstance(exc, PhysicsStepFailure):
                    failure.update(
                        cause=str(exc.__cause__),
                        acceptance_known=exc.acceptance_known,
                        accepted_worlds={
                            str(key): value for key, value in exc.accepted_worlds.items()
                        },
                        physics_accepted=exc.physics_accepted,
                        needs_reset=scene.needs_reset,
                    )
                after = snapshot()
                if after != frames[-1]:
                    raise AssertionError("rejected step changed the last confirmed frame") from exc
                acceptance.append(False)
                break
            acceptance.append(True)
            frames.append(snapshot())
    return {
        "route": route,
        "case": case,
        "frames": frames,
        "accepted": acceptance,
        "failure": failure,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the four full traces")
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    for case in ("weak", "limit"):
        for route in ("direct", "compiled"):
            trace = capture(route, case)
            raw = json.dumps(trace, separators=(",", ":"), allow_nan=False).encode("utf-8")
            (out / f"{case}-{route}.json.gz").write_bytes(gzip.compress(raw, mtime=0))
            print(case, route, trace["frames"][-1], trace["failure"])


if __name__ == "__main__":
    main()
