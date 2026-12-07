"""Run the packaged two-joint arm through either public HOST adapter."""

import argparse
import json
from pathlib import Path

from . import ModelBuilder, solvers


def run(urdf, *, adapter, case, steps):
    if steps <= 0:
        raise ValueError("steps must be positive")
    b = ModelBuilder(world_key=17)
    arm = b.add_urdf(urdf, name="arm")
    b.set_initial_state(arm, q=[0, 0], qd=[0, 0])
    b.set_drive(arm, kp=[10, 10], kd=1, effort_limit=[12, 8])
    model = b.finalize()
    a, out, control = model.state(), model.state(), model.control()
    control.set_joint_targets(arm, q=[0, 0], feedforward={"weak": [0.1, 0.2], "limit": [1, 2]}[case])
    with solvers.SolverArticulation(model, adapter=adapter) as solver:
        for attempt in range(1, steps + 1):
            receipt = solver.step(a, out, control, dt=0.001)
            if not all(receipt.accepted):
                break
            a, out = out, a
        frame = solver.observe()
    return dict(adapter=adapter, case=case, attempts=attempt, status=receipt.status.value,
                world=frame.world_keys[0], tick=frame.stamps[0].tick, time_s=frame.time[0],
                q=frame.joint_q.tolist(), qd=frame.joint_qd.tolist(), reason=receipt.reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", choices=("host_robot", "host_batch"), default="host_robot")
    parser.add_argument("--case", choices=("weak", "limit"), default="weak")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--urdf", type=Path, default=Path(__file__).with_name("arm.urdf"))
    args = parser.parse_args()
    print(json.dumps(run(args.urdf, adapter=args.adapter, case=args.case, steps=args.steps)))


if __name__ == "__main__":
    main()
