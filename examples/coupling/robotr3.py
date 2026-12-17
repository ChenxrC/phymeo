"""RobotR3. One six-port drive, a 1 ms electrical clock and 2 ms mechanical clock."""

import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from _common import accepted, parser, save
from _mechanics import XmlMechanics
from _prediction import AxisDMDc

from phymeo import actuation as ac
from phymeo import coupling, sim
from phymeo.actuation.transmissions import Transmission
from phymeo.sim.solvers import SolverCoupled

AXES = tuple(f"axis{i}" for i in range(1, 7))
FLANGES = tuple(f"q{i}" for i in range(1, 7))
ROTORS = ("theta1", "theta2", "theta3")


@dataclass(frozen=True, slots=True)
class MotorShaft(Transmission):
    """The original motor angles include a nonzero offset at mechanical q=0."""

    ratio: float
    origin: float

    def position_jacobian(self, q):
        return self.origin + self.ratio * q[0], (self.ratio,)


def six_motors(backend, mrdf):
    inputs, outputs = {}, {}
    if mrdf:
        inputs["angles"] = ac.InputPort("flangeAngle", source="command")
        inputs["rates"] = ac.InputPort("flangeSpeed", source="command")
        inputs["accelerations"] = ac.InputPort("flangeA", source="command")
    for i, axis in enumerate(AXES, 1):
        inputs[f"{axis}.position"] = ac.InputPort(f"motorPhi{i}" if mrdf else f"{axis}MotorAngle")
        inputs[f"{axis}.velocity"] = ac.InputPort(f"motorw{i}" if mrdf else f"{axis}MotorSpeed")
        outputs[f"{axis}.torque"] = ac.OutputPort(f"motorTau{i}" if mrdf else f"{axis}Torque")
    return ac.ExternalModel(
        type_id="robotr3.six_motors",
        backend=backend,
        mechanical_ports={axis: ac.RotationalPort() for axis in AXES},
        inputs=inputs,
        outputs=outputs,
    )


def main():
    cli = parser(__doc__, steps=24)
    cli.add_argument("root", type=Path, help="trusted legacy PhyMeo checkout")
    cli.add_argument("--drive", choices=("mrdf", "fmu"), default="mrdf")
    args = cli.parse_args()
    if args.steps > 928:
        cli.error("the supplied trajectory contains 928 complete 2 ms intervals")
    case = args.root / "test_data/20261123ForWangH/RobotR3-32"
    ports = json.loads((case / "models/ports.json").read_bytes())
    initial = np.asarray(ports["initial_feedback"])
    ratios = np.array([1.0, 1.0, 1.0, *ports["gear_ratio"][3:]])

    # The XML owns all nine mechanical coordinates and three elastic transmissions.
    mechanics = XmlMechanics(
        case / "models/RobotR3.xml",
        FLANGES + ROTORS,
        timestep=0.002,
        integrator=mj.mjtIntegrator.mjINT_RK4,
    )
    builder = sim.ModelBuilder()
    joints = mechanics.add_coordinates(builder)
    mrdf = args.drive == "mrdf"
    with ExitStack() as resources:
        if mrdf:
            file = case / "vendor/modelica/RobotR3_CoupleTest_FullRobotTest3_1.mrdf"
            backend = resources.enter_context(ac.MRDF(file))
            preload = np.zeros(6)
        else:
            from _r3_fmu import open_drive

            backend, preload = resources.enter_context(open_drive(args.root, initial))

        # Axes 1–3 have independent rotors. Axes 4–6 use signed gear ratios.
        shaft_names = ROTORS + FLANGES[3:]
        shafts = {
            axis: MotorShaft((joints[name],), float(ratios[i]), float(initial[i, 3]))
            for i, (axis, name) in enumerate(zip(AXES, shaft_names, strict=True))
        }
        drive = builder.add_actuator(
            model=six_motors(backend, mrdf), transmissions=shafts, timestep=0.001
        )
        model = builder.finalize()
        indices = [model.joint_dof(joints[name]) for name in shaft_names]

        def observe(state):
            torque = [state.actuator(drive).ports[axis].effort for axis in AXES]
            angle = initial[:, 3] + ratios * state.joint_q[indices]
            speed = ratios * state.joint_qd[indices]
            return np.column_stack((angle, speed, torque))

        def first_load(samples, control):
            if samples[drive].time == 0:
                control.joint_f[indices] = preload * ratios

        method = coupling.Jacobi(
            motion_predictor=AxisDMDc(observe, indices, scale=ratios), exchange=first_load
        )
        solver = SolverCoupled(mechanics.bind(model), [drive], method=method)
        state, out, control = model.state(), model.state(), model.control()
        rows = []
        for i in range(args.steps):
            if mrdf:
                # Flange measurements are held for both 1 ms steps. Rotor motion is interpolated.
                control.set_actuator(
                    drive,
                    angles=initial[:, 0] + state.joint_q[:6],
                    rates=state.joint_qd[:6],
                    accelerations=initial[:, 2] if i == 0 else mechanics.data[0].qacc[:6],
                )
            result = solver.step(state, out, control)
            accepted(result)
            state, out = out, state
            sample = state.actuator(drive)
            row = dict(time_s=state.time[0], drive_s=sample.time)
            for j, axis in enumerate(AXES):
                row[f"{axis}_rad"] = initial[j, 0] + state.joint_q[j]
                row[f"{axis}_Nm"] = sample.ports[axis].effort
                row[f"{axis}_applied_Nm"] = state.drive_effort[indices[j]] / ratios[j]
            rows.append(row)
        save(args.csv, rows)
        print(
            f"RobotR3 {args.drive}, t={row['time_s']:.6f} s, flange angles (rad)",
            [round(float(row[f"{axis}_rad"]), 7) for axis in AXES],
        )


if __name__ == "__main__":
    main()
