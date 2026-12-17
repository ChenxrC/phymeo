"""One drive, five controller substeps, one mechanical publication per interval."""

from pathlib import Path

from phymeo import actuation as ac
from phymeo import coupling, sim
from phymeo.sim.solvers import SolverArticulation, SolverCoupled

builder = sim.ModelBuilder(gravity=(0, 0, 0))
robot = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
yaw = builder.lookup(robot, "joint", "yaw")
motor = builder.add_actuator(
    ac.Actuator(controller=ac.PID(kp=100, ki=2, kd=2), backend=ac.Host()),
    joint=yaw,
    timestep=0.0002,
)
model = builder.finalize()
control = model.control()
control.set_position(motor, 0.1)

for method in (
    coupling.GaussSeidel(),
    coupling.GaussSeidel(average_effort=True),
    coupling.Jacobi(),
    coupling.Jacobi(
        motion_predictor=coupling.DMDc(window=20),
        effort_predictor=coupling.DMDc(window=20),
        interpolation=coupling.Hermite(),
    ),
    coupling.FixedPoint(average_effort=True, relaxation=coupling.Aitken()),
):
    state_in, state_out = model.state(), model.state()
    with SolverArticulation(model, timestep=0.001) as mechanics:
        solver = SolverCoupled(
            solver=mechanics,
            actuators=[motor],
            method=method,
        )
        for step in range(10):
            result = solver.step(state_in, state_out, control)
            if result.status is not sim.StepStatus.ACCEPTED:
                raise RuntimeError(result.reason)
            state_in, state_out = state_out, state_in
            if step in (0, 9):
                sample = state_in.actuator(motor)
                print(
                    type(method).__name__,
                    f"mechanical={state_in.time[0]:.4f}s drive={sample.time:.4f}s",
                    f"shaft={sample.effort:.5f} Nm joint={state_in.drive_effort[0]:.5f} Nm",
                    result.diagnostics["coupling"],
                )
