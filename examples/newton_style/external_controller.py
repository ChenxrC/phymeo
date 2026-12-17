"""One controller and two mechanical outputs. Run on CPU without external files.

The two replayable Python backends stand in for separate device files.
"""

from pathlib import Path

from phymeo import actuation as ac
from phymeo import coupling, sim
from phymeo.sim.solvers import SolverArticulation, SolverCoupled


class AxisSensor(ac.Encoder):
    def signals(self, state):
        # Normalize the example arm's yaw (1 rad) and slide (0.1 m) to full scale.
        yaw, slide = state.joint_q
        return {"axes": (yaw, slide / 0.1)}


class ControlLaw(ac.ExternalBackend):
    capabilities = ac.Host.capabilities

    def evaluate(self, inputs, memory, dt):
        outputs = {}
        for i in (1, 2):
            error = inputs[f"ref[{i}]"] - inputs[f"axes[{i}]"]
            outputs[f"u[{i}]"] = max(-1.0, min(1.0, error * 24.0 / inputs["bus"]))
        return ac.ExternalResult(outputs)


class DriveUnit(ac.ExternalBackend):
    capabilities = ac.Host.capabilities

    def evaluate(self, inputs, memory, dt):
        # Illustrative static gains, with one shared supply for the two axes.
        turn, lift = inputs["duty[1]"], inputs["duty[2]"]
        return ac.ExternalResult(
            {
                "torque": 2.0 * turn,
                "force": 10.0 * lift,
                "volts": 24.0 - abs(turn) - abs(lift),
            }
        )


controller = ac.ExternalController(
    backend=ControlLaw(),
    timestep=0.001,
    inputs={
        "target": ac.InputPort("ref", source="command", shape=(2,)),
        "axes": ac.InputPort("axes", source="sensor.axes", shape=(2,)),
        "bus_voltage": ac.InputPort("bus", source="model.bus_voltage", default=24.0),
    },
    outputs={"duty": ac.OutputPort("u", shape=(2,))},
)

device = ac.ExternalModel(
    type_id="example.two_axis_drive",
    backend=DriveUnit(),
    fixed_dt=0.000125,
    mechanical_ports={"turn": ac.RotationalPort(), "lift": ac.TranslationalPort()},
    inputs={"duty": ac.InputPort("duty", source="controller.duty")},
    outputs={
        "turn.torque": ac.OutputPort("torque"),
        "lift.force": ac.OutputPort("force"),
        "bus_voltage": ac.OutputPort("volts"),
    },
)


def main():
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    robot = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    drive = builder.add_actuator(
        controller=controller,
        model=device,
        sensor=AxisSensor(),
        transmissions={
            "turn": ac.Direct(builder.lookup(robot, "joint", "yaw")),
            "lift": ac.Direct(builder.lookup(robot, "joint", "slide")),
        },
    )
    model = builder.finalize()
    state, out, control = model.state(), model.state(), model.control()
    control.set_actuator(drive, target=(0.2, 0.4))

    with SolverArticulation(model, timestep=0.001) as mechanics:
        solver = SolverCoupled(mechanics, [drive], method=coupling.Explicit())
        for _ in range(3):
            result = solver.step(state, out, control)
            if result.status is not sim.StepStatus.ACCEPTED:
                raise RuntimeError(result.reason)
            state, out = out, state
            sample = state.actuator(drive)
            turn, lift = sample.outputs["controller.duty"]
            print(
                f"control={sample.controller_time * 1000:.0f} ms  "
                f"model={sample.time * 1000:.0f} ms  duty=({turn:.4f}, {lift:.4f})  "
                f"bus={sample.outputs['bus_voltage']:.3f} V  "
                f"turn={sample.ports['turn'].effort:.4f} N m  "
                f"lift={sample.ports['lift'].effort:.4f} N"
            )


if __name__ == "__main__":
    main()
