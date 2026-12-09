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


def arm(device="cpu"):
    builder = sim.ModelBuilder(world_key=17)
    robot = builder.add_urdf(Path(arm_host.__file__).with_name("arm.urdf"), name="arm")
    builder.set_drive(robot, kp=10, kd=1, effort_limit=[12, 8])
    model = builder.finalize(device=device)
    control = model.control()
    control.set_joint_targets(robot, q=[0, 0], feedforward=[1, 2])
    return model, control


def run_steps(solver: sim.Solver, state, out, control, *, dt, steps):
    """Swap the two caller-owned buffers only after a complete accepted step."""
    if steps < 1:
        raise ValueError("steps must be positive")
    for _ in range(steps):
        receipt = solver.step(state, out, control, None, dt=dt)
        if receipt.status is not sim.StepStatus.ACCEPTED:
            break
        state, out = out, state
    return state, out, receipt


def run_joint_xpbd(device):
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    robot = builder.add_urdf(Path(arm_host.__file__).with_name("arm.urdf"), actuated_joints=("yaw",))
    model = builder.finalize(device=device)
    tool = model.lookup(robot, "link", "tool")
    control = model.control()
    control.set_joint_targets(robot, feedforward=(2.0,))
    with sim.solvers.SolverXPBD(model) as solver:
        a, _, receipt = run_steps(solver, model.state(), model.state(), control, dt=0.001, steps=1)
        if receipt.status is not sim.StepStatus.ACCEPTED:
            raise RuntimeError(receipt.reason)
        xyz, xyzw = sim.link_pose(model, a.snapshot(), tool)
        print(solver.capabilities.backend, receipt.status, "q", a.joint_q, "qd", a.joint_qd)
        print("tool xyz (m)", tuple(map(float, xyz)), "xyzw", tuple(map(float, xyzw)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-device", choices=("cpu", "cuda:0"))
    parser.add_argument("--particle-device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--phycore", choices=("cpu", "cuda", "tyx-cuda"))
    args = parser.parse_args()
    if args.joint_device:
        run_joint_xpbd(args.joint_device)
        return
    if args.phycore:
        from contextlib import nullcontext

        from tyx.compat import warp as wp

        device = "cpu" if args.phycore == "cpu" else "cuda:0"
        model, control = arm(device)
        solver_type = sim.solvers.SolverPhyCore
        with wp.use_cpu_mode("cpu_llvm") if device == "cpu" else nullcontext():
            with solver_type(model, use_mujoco_tyx=args.phycore != "cuda") as solver:
                a, out, rejected = run_steps(solver, model.state(), model.state(), control, dt=.002, steps=1)
                if rejected.status is not sim.StepStatus.REJECTED:
                    raise RuntimeError("expected compiled timestep rejection")
                a, out, receipt = run_steps(solver, a, out, control, dt=.001, steps=2)
                if receipt.status is not sim.StepStatus.ACCEPTED:
                    raise RuntimeError(receipt.reason)
                print(solver.backend, device, receipt.status, a.joint_q)
        return

    model, control = particles(args.particle_device)
    with sim.solvers.SolverXPBD(model, iterations=1) as solver:
        initial, target = model.state(), model.state()
        a, out, receipt = run_steps(solver, initial, target, control, dt=.125, steps=1)
        if receipt.status is not sim.StepStatus.REJECTED or a is not initial or out is not target:
            raise RuntimeError("expected a retryable rejection at dt=0.125")
        print(solver.capabilities.backend, receipt.status, receipt.reason)
        a, out, receipt = run_steps(solver, a, out, control, dt=.001, steps=2)
        if receipt.status is not sim.StepStatus.ACCEPTED:
            raise RuntimeError(receipt.reason)
        print(solver.capabilities.backend, receipt.status, "particle z (m)", a.position[:, 2])
    model, control = arm()
    with sim.solvers.SolverArticulation(model) as solver:
        a, out, receipt = run_steps(solver, model.state(), model.state(), control, dt=.001, steps=2)
        if receipt.status is not sim.StepStatus.ACCEPTED:
            raise RuntimeError(receipt.reason)
        print("host_robot", receipt.status, "time (s)", a.time, "joint q", a.joint_q)


if __name__ == "__main__":
    main()
