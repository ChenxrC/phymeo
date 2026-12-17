"""Control a URDF revolute joint using the explicit motor / SolverPhyCore loop."""

import argparse
from pathlib import Path

from phymeo import sim
from phymeo.actuation import PID, CurrentDutyLimit, DCMotor, FixedGear, Signal
from phymeo.sim.solvers import SolverPhyCore


def run(device="cpu", steps=1000):
    dt = 0.001
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    robot = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    yaw = builder.lookup(robot, "joint", "yaw")

    servo = builder.add_actuator(
        joint=yaw,
        name="yaw_servo",
        controller=PID(kp=1.0, ki=0.4, kd=0.08, integral_max=0.035, output=Signal.DUTY),
        model=DCMotor(kt=0.2, resistance=2.0, supply_voltage=24.0),
        transmission=FixedGear(ratio=8.0),
        limits=CurrentDutyLimit(max_current=4.0, max_duty=0.85),
    )

    model = builder.finalize(device=device)
    state_in, state_out = model.state(), model.state()
    control = model.control()
    dof = model.joint_dof(yaw)

    print("step  target_rad  joint_rad  motor_A  motor_Nm  requested_Nm  joint_Nm")
    with SolverPhyCore(model, timestep=dt, use_mujoco_tyx=True) as solver:
        for step in range(steps):
            # Joint-side radians. The registered transmission handles the motor-side conversion.
            target = 0.08 if step < steps // 2 else -0.04
            control.set_position(servo, target)
            servo.step(state_in, state_out, control, dt=dt)
            # Inspect or edit this step’s actuator contribution before advancing mechanics.
            requested = control.joint_f[dof]
            result = solver.step(state_in, state_out, control, dt=dt)

            if result.status is not sim.StepStatus.ACCEPTED:
                raise RuntimeError(f"{result.status} at step {step}: {result.reason}")

            state_in, state_out = state_out, state_in
            if step in (0, steps // 2 - 1, steps // 2, steps - 1):
                sample = state_in.actuator(servo)
                joint_torque = solver.observe_joint_effort(state_in, yaw).drive
                angle = state_in.joint_q[yaw.local_index]  # One fixed-base arm in this example.
                print(
                    f"{step + 1:4d}  {target:10.4f}  {angle:9.5f}  "
                    f"{sample.electrical.motor_current:7.3f}  {sample.effort:8.3f}  {requested:12.3f}  "
                    f"{joint_torque:8.3f}"
                )
    return state_in.snapshot()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--steps", type=int, default=1000)
    options = parser.parse_args()
    run(options.device, options.steps)
