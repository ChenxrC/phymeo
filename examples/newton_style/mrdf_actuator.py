"""Run a trusted four-axis DualWheelRobot electrical MRDF on four test joints."""

from argparse import ArgumentParser
from pathlib import Path

from phymeo import actuation, sim


def build(backend, *, controller=None, device="cpu"):
    axes = ("left_wheel", "right_wheel", "left_hip", "right_hip")
    inputs = {
        "duty": actuation.InputPort("duty", source="controller.duty" if controller else "command")
    }
    outputs = {"bus_voltage": actuation.OutputPort("busVoltage")}
    for i, axis in enumerate(axes, start=1):
        inputs[f"{axis}.position"] = actuation.InputPort(f"axes[{i}]")
        # This export labels the four angular speeds as rad. The actual unit is rad/s.
        inputs[f"{axis}.velocity"] = actuation.InputPort(f"axes[{i + 4}]", unit="rad/s")
        outputs[f"{axis}.torque"] = actuation.OutputPort(f"torque[{i}]")

    electrical = actuation.ExternalModel(
        type_id="example.four_axis_drive",
        backend=backend,
        mechanical_ports={axis: actuation.RotationalPort() for axis in axes},
        inputs=inputs,
        outputs=outputs,
    )
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    rig = builder.add_urdf(Path(__file__).with_name("four_rotors.urdf"))
    transmissions = {}
    for axis in axes:
        joint = builder.lookup(rig, "joint", axis)
        transmissions[axis] = actuation.Direct(joint)

    drive = builder.add_actuator(
        model=electrical,
        controller=controller,
        timestep=0.000125,
        transmissions=transmissions,
    )
    return builder.finalize(device=device), drive


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", type=Path, help="DualWheelRobot_Electrical_RotorElectrical_test.mrdf"
    )
    args = parser.parse_args()
    with actuation.MRDF(args.file, precision="float32") as backend:
        model, drive = build(backend)
        state, out, control = model.state(), model.state(), model.control()
        control.set_actuator(drive, duty=(0.6, 0.4, 0.5, 0.5, 0.4, 0.6, 0.2, 0.4, 0.6, 0.8))
        with sim.solvers.SolverArticulation(model, timestep=0.001) as solver:
            for _ in range(3):
                for _ in range(8):
                    drive.step(state, out, control)
                result = solver.step(state, out, control)
                if result.status is not sim.StepStatus.ACCEPTED:
                    raise RuntimeError(result.reason)
                state, out = out, state
                sample = state.actuator(drive)
                torque = {name: port.effort for name, port in sample.ports.items()}
                print(
                    f"t={sample.time:.6f} s  bus={sample.outputs['bus_voltage']:.5f} V  torque={torque}"
                )


if __name__ == "__main__":
    main()
