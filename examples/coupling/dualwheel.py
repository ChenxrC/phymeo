"""DualWheel W01. Two MRDFs, four motor shafts and a floating-base robot with contact."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from _common import accepted, parser, save
from _mechanics import XmlMechanics
from _prediction import AxisDMDc

from phymeo import actuation as ac
from phymeo import coupling, sim
from phymeo.sim.solvers import SolverCoupled

SHAFTS = {
    "left_wheel": "hinge1",
    "right_wheel": "hinge6",
    "left_hip": "left_motor_shaft",
    "right_hip": "right_motor_shaft",
}
ENCODERS = ("hinge1", "hinge6", "hinge5", "hinge10")


@dataclass(frozen=True, slots=True)
class ReleasedRoute(ac.ExternalBackend):
    """W01 publishes neutral PWM at release. Its first 1 ms update is due at t=1 ms."""

    law: ac.MRDF

    def port_metadata(self):
        ports = self.law.port_metadata()
        return {**ports, "inputs": {**ports["inputs"], "sampleTime": "s"}}

    def validate(self, descriptor):
        ports = {k: v for k, v in descriptor.inputs.items() if k != "time"}
        self.law.validate(SimpleNamespace(inputs=ports, outputs=descriptor.outputs))

    def initial_memory(self):
        return self.law.initial_memory()

    def evaluate(self, inputs, memory, dt):
        values = dict(inputs)
        if values.pop("sampleTime") == 0:
            duty = {f"duty[{i}]": 0.5 if i <= 6 else 0.0 for i in range(1, 11)}
            return ac.ExternalResult(duty, memory)
        return self.law.evaluate(values, memory, dt)


def route_controller(backend):
    return ac.ExternalController(
        backend=ReleasedRoute(backend),
        timestep=0.001,
        inputs={
            "time": ac.InputPort("sampleTime", source="time"),
            "axes": ac.InputPort("axes"),
            "normal": ac.InputPort("normal"),
            "geometry": ac.InputPort("geometry"),
            "bus_voltage": ac.InputPort("busVoltage", source="model.bus_voltage", default=7.3),
        },
        outputs={"duty": ac.OutputPort("duty")},
    )


def four_motors(backend):
    inputs = {"duty": ac.InputPort("duty", source="controller.duty")}
    outputs = {
        "bus_voltage": ac.OutputPort("busVoltage"),
        "left_current": ac.OutputPort("leftPhaseCurrent"),
        "right_current": ac.OutputPort("rightPhaseCurrent"),
        "left_iq": ac.OutputPort("leftIq"),
        "right_iq": ac.OutputPort("rightIq"),
    }
    for i, axis in enumerate(SHAFTS, 1):
        inputs[f"{axis}.position"] = ac.InputPort(f"axes[{i}]")
        # The delivered file labels all eight components as angles.
        inputs[f"{axis}.velocity"] = ac.InputPort(f"axes[{i + 4}]", unit="rad/s")
        outputs[f"{axis}.torque"] = ac.OutputPort(f"torque[{i}]")
    return ac.ExternalModel(
        type_id="dualwheel.four_motors",
        backend=backend,
        mechanical_ports={name: ac.RotationalPort() for name in SHAFTS},
        inputs=inputs,
        outputs=outputs,
    )


def wheel_positions(data):
    return np.stack([data.site(f"wheelTouch{i}").xpos for i in range(2)])


def sensors(data, origin):
    # The controller senses hip angles after reduction. The drive measures rotor angles.
    axes = [data.joint(name).qpos[0] for name in ENCODERS]
    axes.extend(data.joint(name).qvel[0] for name in ENCODERS)
    normal = [data.sensor(f"normal{i}").data[0] for i in range(2)]
    basis = data.body("bodybase").xmat.reshape(3, 3).T[:2]
    geometry = np.concatenate((basis.ravel(), (wheel_positions(data) - origin).ravel()))
    return dict(axes=axes, normal=normal, geometry=geometry)


def main():
    cli = parser(__doc__, steps=100)
    cli.add_argument("root", type=Path, help="legacy PhyMeo checkout")
    args = cli.parse_args()
    files = args.root / "artifacts/dualwheel-1/phyzoic-gui/wheel-current/DualWheel-W01/Case/models"
    mechanics = XmlMechanics(
        files / "robot.xml",
        SHAFTS.values(),
        timestep=0.001,
        integrator=mj.mjtIntegrator.mjINT_IMPLICITFAST,
        use_motors=True,
    )
    builder = sim.ModelBuilder()
    joints = mechanics.add_coordinates(builder)
    robot = mechanics.data[0]
    origin = wheel_positions(robot).mean(axis=0)
    origin[1] = 0.0  # y is the vertical axis in this XML

    with (
        ac.MRDF(files / "WheelRouteControl.mrdf", precision="float32") as law,
        ac.MRDF(
            files / "DualWheelRobot_Electrical_RotorElectrical_test.mrdf", precision="float32"
        ) as electrical,
    ):
        drive = builder.add_actuator(
            controller=route_controller(law),
            model=four_motors(electrical),
            transmissions={axis: ac.Direct(joints[name]) for axis, name in SHAFTS.items()},
            timestep=0.000125,
        )
        model = builder.finalize()
        state, out, control = model.state(), model.state(), model.control()

        def observe(frame):
            torque = [frame.actuator(drive).ports[axis].effort for axis in SHAFTS]
            return np.column_stack((frame.joint_q, frame.joint_qd, torque))

        predictor = AxisDMDc(observe, range(4), initial=observe(state))
        method = coupling.Jacobi(motion_predictor=predictor)
        solver = SolverCoupled(mechanics.bind(model), [drive], method=method)

        rows = []
        for _ in range(args.steps):
            measurements = sensors(robot, origin)
            control.set_actuator(drive, **measurements)
            result = solver.step(state, out, control)
            accepted(result)
            state, out = out, state

            sample = state.actuator(drive)
            outputs = sample.outputs
            row = dict(
                time_s=state.time[0],
                drive_s=sample.time,
                controller_s=sample.controller_time,
                bus_V=outputs["bus_voltage"],
                left_normal_N=measurements["normal"][0],
                right_normal_N=measurements["normal"][1],
                height_m=robot.body("bodybase").xpos[1],
            )
            for j, axis in enumerate(SHAFTS):
                row[f"{axis}_rad"] = state.joint_q[j]
                row[f"{axis}_Nm"] = sample.ports[axis].effort
                row[f"{axis}_applied_Nm"] = state.drive_effort[j]
            for j, value in enumerate(outputs["controller.duty"], 1):
                row[f"duty{j}"] = value
            for side in ("left", "right"):
                row[f"{side}_iq_A"] = outputs[f"{side}_iq"]
                for phase, value in zip("abc", outputs[f"{side}_current"], strict=True):
                    row[f"{side}_{phase}_A"] = value
            rows.append(row)
        save(args.csv, rows)
        print(
            f"DualWheel W01, t={row['time_s']:.6f} s, bus={row['bus_V']:.4f} V, "
            f"left wheel={row['left_wheel_Nm']:.6f} Nm, height={row['height_m']:.4f} m"
        )


if __name__ == "__main__":
    main()
