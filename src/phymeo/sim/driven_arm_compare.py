"""Compare the packaged, driven arm on HOST and MuJoCo-TYX from one frozen scene."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import ModelBuilder, SolverOptions, solvers


def run(*, mode, steps=8):
    """Advance the same named joints under the same position, velocity and effort commands."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    dt = 1 / 512
    builder = ModelBuilder(world_key=17)
    arm = builder.add_urdf(Path(__file__).with_name("arm.urdf"), name="arm")
    builder.set_initial_state(arm, q=[0.125, -0.03125], qd=[0.03125, 0.015625])
    builder.set_drive(arm, kp=[10, 8], kd=[1, 0.5], effort_limit=[12, 8])
    model = builder.finalize()
    control = model.control()
    control.set_joint_targets(arm, q=[0.1875, 0], qd=[0, -0.03125], feedforward=[0.125, 0.25])

    host_in, host_out = model.state(), model.state()
    native_in, native_out = model.state(), model.state()
    peak_delta = {"joint_q": 0.0, "joint_qd": 0.0, "drive_effort": 0.0}
    options = SolverOptions(contact_mode="none", precision="float32")
    with (
        solvers.SolverArticulation(model, adapter="host_robot") as host,
        solvers.SolverMuJoCo(model, mode=mode, timestep=dt, options=options) as native,
    ):
        for tick in range(1, steps + 1):
            for solver, current, output in (
                (host, host_in, host_out),
                (native, native_in, native_out),
            ):
                receipt = solver.step(current, output, control, contacts=None, dt=dt)
                if receipt.accepted != (True,):
                    raise RuntimeError(f"{type(solver).__name__} at step {tick}: {receipt.reason}")
                if output.stamps[0].tick != tick or output.time != (tick * dt,):
                    raise RuntimeError(f"{type(solver).__name__} published an unexpected frame")
            for field in peak_delta:
                delta = np.abs(getattr(host_out, field) - getattr(native_out, field))
                peak_delta[field] = max(peak_delta[field], float(delta.max()))
            host_in, host_out = host_out, host_in
            native_in, native_out = native_out, native_in
    return {
        "host": "host_robot",
        "device": f"mujoco-tyx-{mode}",
        "world": arm.world,
        "steps": steps,
        "time_s": host_in.time[0],
        "joint_names": list(model.instance(arm).record.asset.joint_names),
        "host_final_q": host_in.joint_q.tolist(),
        "device_final_q": native_in.joint_q.tolist(),
        "max_absolute_difference": peak_delta,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("interpret", "cuda"), required=True)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(mode=args.mode, steps=args.steps), indent=2))


if __name__ == "__main__":
    main()
