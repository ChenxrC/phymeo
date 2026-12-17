"""Replay identical rotor commands in independent Newton/Warp and PhyMeo/TYX processes.

Run 'newton', then 'tyx --device cuda:0' and 'tyx --device cpu' with a shared
--out directory. Compare using 'compare'. Newton 1.9 is only needed by the oracle.
"""

import argparse
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

DT = 0.001
GEAR = 3.0
INERTIA = 0.02
KT, RESISTANCE, VOLTAGE = 0.2, 2.0, 24.0
CASES = ("dc_pid", "dc_pd", "speed_pid")
STEPS = 1000
FIELDS = (
    "time",
    "target",
    "angle",
    "velocity",
    "joint_torque",
    "integral",
    "voltage",
    "motor_current",
)


def commands():
    for k in range(STEPS):
        target = 0.35 if k < 350 else (-0.20 if k < 700 else 0.0)
        # Keep user targets in joint space and convert both controllers identically.
        yield target, GEAR * target, 0.015 * np.sin(k * 0.047), 0.01 * np.cos(k * 0.061)


def gains(case):
    return dict(
        kp=1.0, kd=0.042, bias=0.0, **({} if case == "dc_pd" else dict(ki=0.4, integral_max=0.035))
    )


def newton_run(case, device):
    import newton
    import warp as wp
    from newton.actuators import (
        ActuatorControlPD,
        ActuatorControlPID,
        ClampingCurrentDuty,
        ClampingEffortSpeed,
        ClampingMaxEffort,
        MotorDC,
        OutputSpace,
        TransmissionFixed,
    )

    if newton.__version__ != "1.9.0":
        raise RuntimeError("use the reference newton==1.9.0")
    wp.init()
    dc = case.startswith("dc")
    with wp.ScopedDevice(device):
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        inertia = wp.mat33(INERTIA, 0.0, 0.0, 0.0, INERTIA, 0.0, 0.0, 0.0, INERTIA)
        link = b.add_link(mass=1.0, inertia=inertia)
        j = b.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z, armature=0.0)
        b.add_articulation([j])
        clamps = (
            [(ClampingCurrentDuty, dict(max_current=4.0, max_duty=0.85))]
            if dc
            else [
                (
                    ClampingEffortSpeed,
                    dict(saturation_effort=1.2, velocity_limit=12.0, max_motor_effort=0.8),
                ),
                (ClampingMaxEffort, dict(max_effort=0.65)),
            ]
        )
        b.add_actuator(
            ActuatorControlPD if case == "dc_pd" else ActuatorControlPID,
            index=b.joint_qd_start[j],
            output_space=OutputSpace.DUTY if dc else OutputSpace.EFFORT,
            motor=(MotorDC, dict(kt=KT, resistance=RESISTANCE, supply_voltage=VOLTAGE))
            if dc
            else None,
            transmission=(TransmissionFixed, dict(gear=GEAR)),
            clamping=clamps,
            **gains(case),
        )
        m = b.finalize(device=device)
        (drive,) = m.actuators
        a, out, control = m.state(), m.state(), m.control()
        current, candidate = drive.state(), drive.state()
        solver = newton.solvers.SolverFeatherstone(m)
        newton.eval_fk(m, m.joint_q, m.joint_qd, a)
        for k, (target, q, qd, ff) in enumerate(commands()):
            control.actuator_target_pos.fill_(q)
            control.actuator_target_vel.fill_(qd)
            control.actuator_feedforward.fill_(ff)
            control.joint_f.zero_()
            drive.step(a, control, current, candidate, dt=DT)
            solver.step(a, out, control, None, DT)
            a, out, current, candidate = out, a, candidate, current
            tau = float(control.joint_f.numpy()[0])
            integral = 0.0 if case == "dc_pd" else float(current.control_state.integral.numpy()[0])
            # Newton 1.9 keeps the post-clamp voltage in a private diagnostic buffer.
            voltage = float(drive._motor_voltage.numpy()[0]) if dc else 0.0
            yield (
                (k + 1) * DT,
                target,
                a.joint_q.numpy()[0],
                a.joint_qd.numpy()[0],
                tau,
                integral,
                voltage,
                tau / (GEAR * KT) if dc else 0.0,
            )


def make_rotor(path):
    link = f"""<inertial><mass value="1"/><inertia ixx="{INERTIA}" iyy="{INERTIA}"
               izz="{INERTIA}" ixy="0" ixz="0" iyz="0"/></inertial>"""
    path.write_text(
        f"""<robot name="rotor">
      <link name="base">{link}</link><link name="shaft">{link}</link>
      <joint name="spin" type="revolute">
        <parent link="base"/><child link="shaft"/><axis xyz="0 0 1"/>
        <limit lower="-3.14" upper="3.14" effort="100" velocity="1000"/>
      </joint></robot>""",
        encoding="utf-8",
    )


def tyx_run(case, device):
    from phymeo import actuation as ac
    from phymeo import sim

    dc = case.startswith("dc")
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    with TemporaryDirectory() as temp:
        path = Path(temp) / "rotor.urdf"
        make_rotor(path)
        h = b.add_urdf(path)
    controller = ac.PD if case == "dc_pd" else ac.PID
    spec = ac.Actuator(
        controller=controller(**gains(case), output_space="duty" if dc else "effort"),
        model=ac.DCMotor(KT, RESISTANCE, VOLTAGE) if dc else ac.IdealMotor(),
        transmission=ac.FixedGear(ratio=GEAR),
        limits=ac.CurrentDutyLimit(4.0, 0.85)
        if dc
        else (ac.EffortSpeedLimit(1.2, 12.0, 0.8), ac.EffortLimit(0.65)),
        backend=ac.NativeTYX(device),
    )
    drive = b.add_actuator(actuator=spec, joint=b.lookup(h, "joint", "spin"))
    model = b.finalize()
    a, out, u = model.state(), model.state(), model.control()
    with sim.solvers.SolverArticulation(model) as solver:
        for k, (target, q, qd, ff) in enumerate(commands()):
            u.set_actuator(drive, q=q, qd=qd, feedforward=ff)
            drive.step(a, out, u, dt=DT)
            receipt = solver.step(a, out, u, dt=DT)
            if receipt.status is not sim.StepStatus.ACCEPTED:
                raise RuntimeError(receipt.reason)
            a, out = out, a
            sample = a.actuator(drive)
            e = sample.electrical
            if dc:
                np.testing.assert_allclose(
                    e.terminal_voltage * e.motor_current,
                    e.supply_voltage * e.supply_current,
                    atol=5e-6,
                    rtol=2e-6,
                )
            yield (
                (k + 1) * DT,
                target,
                a.joint_q[0],
                a.joint_qd[0],
                a.drive_effort[0],
                sample.controller_memory[0] if sample.controller_memory else 0.0,
                e.terminal_voltage if dc else 0.0,
                e.motor_current if dc else 0.0,
            )


def compare(folder, case, tag):
    def data(engine):
        a = np.loadtxt(folder / f"{case}-{engine}.csv", delimiter=",", skiprows=1)
        if a.shape != (STEPS, len(FIELDS)) or not np.isfinite(a).all():
            raise ValueError("incomplete or nonfinite trace")
        return a

    ref, actual = data("newton"), data(tag)
    errors = np.max(np.abs(ref - actual), axis=0)
    print(case, tag, dict(zip(FIELDS, errors.tolist(), strict=True)))
    limits = np.array([0.0, 0.0, 2e-5, 2e-4, 2e-4, 2e-5, 1e-3, 4e-4])
    if np.any(errors > limits):
        raise AssertionError(f"rotor regression failed for {case}, {tag}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["newton", "tyx", "compare"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0", choices=["cpu", "cuda:0"])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    tag = "tyx-" + args.device.split(":")[0]
    if args.engine == "tyx":

        class NoWarp:
            @staticmethod
            def find_spec(fullname, path=None, target=None):
                if fullname.split(".")[0] in {"warp", "newton"}:
                    raise ImportError("the TYX candidate must run independently")

        sys.meta_path.insert(0, NoWarp())
    for case in CASES:
        if args.engine == "compare":
            compare(args.out, case, tag)
            continue
        engine = "newton" if args.engine == "newton" else tag
        run = newton_run if args.engine == "newton" else tyx_run
        rows = list(run(case, args.device))
        with (args.out / f"{case}-{engine}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows(rows)
        print(case, engine, len(rows), flush=True)


if __name__ == "__main__":
    main()
