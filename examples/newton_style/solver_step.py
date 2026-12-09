"""Run a two-particle distance constraint and a two-joint arm with the same loop."""

import argparse
from pathlib import Path

from phymeo import sim
from phymeo.sim import arm_host


def particles(device):
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    builder.add_ground_plane()
    a = builder.add_particle((0, 0, 0.125), inverse_mass=0)
    b = builder.add_particle((1, 0, 0.125), inverse_mass=1, velocity=(0, 0, -4))
    builder.add_distance_constraint(a, b, rest_length=1)
    model = builder.finalize(device=device)
    return model, model.control()


def arm():
    builder = sim.ModelBuilder(world_key=17)
    robot = builder.add_urdf(Path(arm_host.__file__).with_name("arm.urdf"), name="arm")
    builder.set_drive(robot, kp=10, kd=1, effort_limit=[12, 8])
    model = builder.finalize()
    control = model.control()
    control.set_joint_targets(robot, q=[0, 0], feedforward=[1, 2])
    return model, control


def run_steps(solver: sim.Solver, state, control, *, dt, steps):
    """Return the last accepted state (or the initial input) and the last outcome."""
    if steps < 1:
        raise ValueError("steps must be positive")
    for _ in range(steps):
        result = solver.step(state, control, dt=dt)
        if result.status is not sim.StepStatus.ACCEPTED:
            break
        state = result.state
    return state, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particle-device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    model, control = particles(args.particle_device)
    with sim.solvers.SolverXPBD(model, iterations=1) as solver:
        initial = model.state()
        state, rejected = run_steps(solver, initial, control, dt=0.125, steps=1)
        if rejected.status is not sim.StepStatus.REJECTED or state is not initial:
            raise RuntimeError("expected a retryable rejection at dt=0.125")
        print(rejected.report.backend, rejected.status, rejected.reason)
        state, result = run_steps(solver, state, control, dt=0.001, steps=2)
        if result.status is not sim.StepStatus.ACCEPTED:
            raise RuntimeError(result.reason)
        print(result.report.backend, result.status, "particle z (m)", state.position[:, 2])
    model, control = arm()
    with sim.solvers.SolverArticulation(model) as solver:
        state, result = run_steps(solver, model.state(), control, dt=0.001, steps=2)
        print("host_robot", result.status, "time (s)", state.time, "joint q (rad)", state.joint_q)


if __name__ == "__main__":
    main()
