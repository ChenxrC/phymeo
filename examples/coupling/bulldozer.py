"""Bulldozer-4. Four independent mechanisms, each with a two-port hydraulic circuit."""

from pathlib import Path

import mujoco as mj
import numpy as np
from _common import accepted, parser, save
from _hydraulics import CYLINDERS, Closure4, CylinderStroke, hold_endpoint
from _mechanics import XmlMechanics
from _prediction import AxisDMDc

from phymeo import actuation as ac
from phymeo import coupling, sim
from phymeo.sim.solvers import SolverCoupled

WORLDS = (0, 1, 2, 3)
HYDRAULIC_DT = 50e-6
SUBSTEPS = 8


def hydraulic_circuit(backend, *, interval):
    inputs = {}
    if interval:
        inputs["start"] = ac.InputPort("segmentStart", source="time")
        inputs["inverse"] = ac.InputPort("inverseDuration", default=1 / HYDRAULIC_DT)
    for axis in CYLINDERS:
        if interval:
            for phase in ("Start", "End"):
                inputs[axis + phase] = ac.InputPort(axis + "Lever" + phase, unit="1")
            inputs[axis + ".mid_position"] = ac.InputPort(
                axis + "PosMid", source="motion.position", at=0.5
            )
            inputs[axis + ".mid_velocity"] = ac.InputPort(
                axis + "VMid", source="motion.velocity", at=0.5
            )
            inputs[axis + ".position"] = ac.InputPort(axis + "PosEnd")
            inputs[axis + ".velocity"] = ac.InputPort(axis + "VEnd")
        else:
            inputs[axis] = ac.InputPort(axis + "cmd", unit="1")
            inputs[axis + ".position"] = ac.InputPort(axis + "Pos_Input")
            inputs[axis + ".velocity"] = ac.InputPort(axis + "V_Input")

    return ac.ExternalModel(
        type_id="bulldozer.interval" if interval else "bulldozer.endpoint",
        backend=backend,
        mechanical_ports={k: ac.TranslationalPort() for k in CYLINDERS},
        inputs=inputs,
        outputs={k + ".force": ac.OutputPort(k + "Hyd_force_Output") for k in CYLINDERS},
    )


def main():
    cli = parser(__doc__, steps=32)
    cli.add_argument("root", type=Path, help="legacy PhyMeo checkout")
    cli.add_argument("--hydraulics", choices=("interval", "original"), default="interval")
    cli.add_argument("--method", choices=("zoh", "dmdc", "mean", "closure4"), default="closure4")
    args = cli.parse_args()
    interval = args.hydraulics == "interval"
    case = args.root / "test_data" / ("Bulldozer-4-MeanForce" if interval else "Bulldozer-4")
    file = (
        case
        / "vendor/modelica"
        / ("BulldozerHydIntervalMacro.mrdf" if interval else "BulldozerHydMacro.mrdf")
    )
    if not file.is_file():
        cli.error(f"missing {file}. The two hydraulic model packages have different inputs.")
    commands = np.fromfile(case / "models/commands.f32", dtype="<f4").reshape(-1, 2)
    if args.steps * SUBSTEPS > len(commands):
        cli.error("requested duration exceeds the supplied lever commands")
    mechanics = XmlMechanics(
        case / "models/mechanical/MechanicalPassive.xml",
        ("pitchSlide", "liftSlide"),
        timestep=SUBSTEPS * HYDRAULIC_DT,
        integrator=mj.mjtIntegrator.mjINT_IMPLICITFAST,
        use_motors=True,
    )
    builder = sim.ModelBuilder(world_keys=WORLDS)
    with ac.MRDF(file, solver_method="ExplicitRungeKutta4") as hydraulic:
        circuit = hydraulic_circuit(hydraulic, interval=interval)
        drives = []
        for world in WORLDS:
            joints = mechanics.add_coordinates(builder, world)
            drive = builder.add_actuator(
                model=circuit,
                timestep=HYDRAULIC_DT,
                transmissions={
                    "pitch": CylinderStroke((joints["pitchSlide"],)),
                    "lift": CylinderStroke((joints["liftSlide"],)),
                },
            )
            drives.append(drive)
        model = builder.finalize()
        state, out, control = model.state(), model.state(), model.control()

        def observe(frame):
            force = [-frame.actuator(d).ports[k].effort for d in drives for k in CYLINDERS]
            return np.column_stack((frame.joint_q, frame.joint_qd, force))

        motion = AxisDMDc(observe, range(model.nv), initial=observe(state))
        closure = None
        if args.method == "zoh":
            method = coupling.Jacobi()
        elif args.method == "dmdc":
            method = coupling.Jacobi(motion_predictor=motion, interpolation=hold_endpoint)
        elif args.method == "mean":
            method = coupling.GaussSeidel(
                average_effort=True,
                motion_predictor=coupling.Linear(),
                interpolation=coupling.Hermite(),
            )
        else:
            closure = Closure4(drives)
            method = coupling.Jacobi(motion_predictor=motion, effort_predictor=closure)

        solver = SolverCoupled(mechanics.bind(model), drives, method=method)
        rows = []
        for lift, pitch in commands[: args.steps * SUBSTEPS : SUBSTEPS].astype(float):
            if closure is not None:
                closure.set_command(pitch, lift)
            for drive in drives:
                if interval:
                    control.set_actuator(
                        drive, pitchStart=pitch, pitchEnd=pitch, liftStart=lift, liftEnd=lift
                    )
                else:
                    control.set_actuator(drive, pitch=pitch, lift=lift)

            result = solver.step(state, out, control)
            accepted(result)
            state, out = out, state
            info = result.diagnostics["coupling"]
            mean = {}
            if "mean_effort" in info:
                for (world, _, axis), value in zip(
                    info["effort_ports"], info["mean_effort"], strict=True
                ):
                    mean[world, axis] = -value
            for world, drive in enumerate(drives):
                sample = state.actuator(drive)
                row = dict(
                    time_s=state.time[world],
                    world=world,
                    drive_s=sample.time,
                    pitch_command=pitch,
                    lift_command=lift,
                )
                for j, axis in enumerate(CYLINDERS):
                    idx = 2 * world + j
                    row[f"{axis}_m"] = state.joint_q[idx]
                    row[f"{axis}_end_N"] = -sample.ports[axis].effort
                    row[f"{axis}_applied_N"] = state.drive_effort[idx]
                    if mean:
                        row[f"{axis}_mean_N"] = mean[world, axis]
                rows.append(row)
        save(args.csv, rows)
        print(
            f"Bulldozer-4 {args.method}, t={row['time_s']:.6f} s, "
            f"world 0 applied (N) pitch={rows[-4]['pitch_applied_N']:.4f}, lift={rows[-4]['lift_applied_N']:.4f}"
        )


if __name__ == "__main__":
    main()
