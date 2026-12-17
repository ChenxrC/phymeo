"""Inspect the 14 inputs of a two-cylinder interval model without a vendor runtime.

The demo returns simple test forces. A real adapter sends pack_interval(...) to
the device and reads both force outputs. The two lever commands are held here.
"""

from pathlib import Path

from phymeo import actuation as ac
from phymeo import coupling, sim
from phymeo.sim.solvers import SolverArticulation, SolverCoupled


def cylinder_model(backend):
    axes = ("pitch", "lift")
    inputs = {
        "start": ac.InputPort("segmentStart", unit="s", source="time"),
        "pitch_valve": ac.InputPort("pitchLever", unit="1", source="command"),
        "lift_valve": ac.InputPort("liftLever", unit="1", source="command"),
    }
    for axis in axes:
        inputs[f"{axis}.mid_position"] = ac.InputPort(
            f"{axis}PosMid", source="motion.position", at=0.5
        )
        inputs[f"{axis}.mid_velocity"] = ac.InputPort(
            f"{axis}VMid", source="motion.velocity", at=0.5
        )
        inputs[f"{axis}.position"] = ac.InputPort(f"{axis}PosEnd")
        inputs[f"{axis}.velocity"] = ac.InputPort(f"{axis}VEnd")
    return ac.ExternalModel(
        type_id="demo.interval_hydraulics",
        backend=backend,
        fixed_dt=0.00005,
        mechanical_ports={k: ac.TranslationalPort() for k in axes},
        inputs=inputs,
        outputs={f"{k}.force": ac.OutputPort(f"{k}Hyd_force_Output") for k in axes},
    )


def pack_interval(inputs, dt):
    """Preserve the file's field order, independent of the public port names."""
    packet = {"segmentStart": inputs["segmentStart"], "inverseDuration": 1 / dt}
    for point in ("Mid", "End"):
        for axis in ("pitch", "lift"):
            for quantity in ("Pos", "V"):
                name = axis + quantity + point
                packet[name] = inputs[name]
    for point in ("Start", "End"):
        for axis in ("lift", "pitch"):
            packet[axis + "Lever" + point] = inputs[axis + "Lever"]
    return packet


class DemoBackend(ac.ExternalBackend):
    capabilities = ac.Host.capabilities

    def evaluate(self, inputs, memory, dt):
        packet = pack_interval(inputs, dt)
        print(
            f"t={packet['segmentStart'] * 1e6:3.0f} us  "
            f"pitch mid={packet['pitchPosMid']:.8f} m  end={packet['pitchPosEnd']:.8f} m  "
            f"lift mid={packet['liftPosMid']:.8f} m  end={packet['liftPosEnd']:.8f} m"
        )
        return ac.ExternalResult(
            {
                "pitchHyd_force_Output": 10 * packet["pitchLeverEnd"],
                "liftHyd_force_Output": 10 * packet["liftLeverEnd"],
            }
        )


def main():
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    builder.set_initial_state(arm, q=(0.0, 0.0), qd=(0.2, 0.1))
    base = builder.lookup(arm, "link", "base")
    boom = builder.lookup(arm, "link", "boom")
    tool = builder.lookup(arm, "link", "tool")
    pin = builder.add_site(body=base, name="pin", position=(0.25, -0.8, 0.125))
    rod = builder.add_site(body=boom, name="rod", position=(0.4, 0, 0))
    foot = builder.add_site(body=boom, name="foot", position=(0, 0, 0))
    tip = builder.add_site(body=tool, name="tip", position=(0.1, 0, 0))
    drive = builder.add_actuator(
        model=cylinder_model(DemoBackend()),
        transmissions={
            "pitch": ac.PointToPoint(pin, rod, zero_length=0.5),
            "lift": ac.PointToPoint(foot, tip, zero_length=0.5),
        },
    )
    model = builder.finalize()
    state, out, control = model.state(), model.state(), model.control()
    control.set_actuator(drive, lift_valve=0.4, pitch_valve=0.1)
    method = coupling.Jacobi(motion_predictor=coupling.Linear(), interpolation=coupling.Hermite())
    with SolverArticulation(model, timestep=0.0004) as mechanics:
        solver = SolverCoupled(mechanics, [drive], method=method)
        result = solver.step(state, out, control)
        if result.status is not sim.StepStatus.ACCEPTED:
            raise RuntimeError(result.reason)
        sample = out.actuator(drive)
        print(f"end={sample.time * 1e6:.0f} us  {len(sample.ports)} cylinders")


if __name__ == "__main__":
    main()
