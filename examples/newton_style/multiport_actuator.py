"""One Modelica pressure supply, one cylinder and one rotary motor on the same arm."""

from argparse import ArgumentParser
from pathlib import Path

from phymeo import actuation as ac
from phymeo import sim


def build(fmu):
    drive_model = ac.ExternalModel(
        type_id="demo.shared_hydraulic_drive",
        backend=ac.FMI.restartable(fmu, state={"pressure": "initialPressure"}),
        mechanical_ports={"lift": ac.TranslationalPort(), "swing": ac.RotationalPort()},
        inputs={
            "lift_valve": ac.InputPort("liftValve", signal=ac.Signal.VALVE_OPENING),
            "swing_valve": ac.InputPort("turnValve", signal=ac.Signal.VALVE_OPENING),
            "lift.position": ac.InputPort("rodPosition"),
            "lift.velocity": ac.InputPort("rodSpeed"),
            "swing.velocity": ac.InputPort("shaftSpeed"),
        },
        outputs={
            "lift.force": ac.OutputPort("rodForce"),
            "swing.torque": ac.OutputPort("shaftTorque"),
            "pump_pressure": ac.OutputPort("pressure", signal=ac.Signal.PRESSURE),
        },
    )

    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    base = builder.lookup(arm, "link", "base")
    boom = builder.lookup(arm, "link", "boom")
    yaw = builder.lookup(arm, "joint", "yaw")
    a = builder.add_site(body=base, name="base_pin", position=(0.25, -0.80, 0.125))
    b = builder.add_site(body=boom, name="boom_pin", position=(0.40, 0, 0))

    drive = builder.add_actuator(
        model=drive_model,
        timestep=0.0005,
        transmissions={
            "lift": ac.PointToPoint(a, b, zero_length=0.50),
            "swing": ac.FixedGear(yaw, ratio=2),
        },
    )
    return builder.finalize(), drive


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("fmu", type=Path, help="Trusted SharedHydraulicDrive.fmu")
    args = parser.parse_args()
    model, drive = build(args.fmu)
    state, out, control = model.state(), model.state(), model.control()
    control.set_actuator(drive, lift_valve=0.6, swing_valve=0.4)
    with sim.solvers.SolverArticulation(model, timestep=0.001) as solver:
        for step in range(3):
            # Both ports share the same FMU state and advance together.
            for _ in range(2):
                drive.step(state, out, control)
            sample = out.actuator(drive)
            # These two projected loads remain editable before the mechanical step.
            print(
                f"step {step + 1}  drive t={sample.time:.4f} s  pressure {sample.outputs['pump_pressure']:.2f} Pa  "
                f"lift {sample.ports['lift'].effort:.4f} N  "
                f"swing {sample.ports['swing'].effort:.4f} N m  "
                f"joint {control.joint_f}  site {control.site_f}"
            )
            receipt = solver.step(state, out, control)
            if receipt.status is not sim.StepStatus.ACCEPTED:
                raise RuntimeError(receipt.reason)
            state, out = out, state


if __name__ == "__main__":
    main()
