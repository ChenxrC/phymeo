"""One pressure-driven lift and one screw-driven slide. Only the slide has a joint drive."""

from math import pi
from pathlib import Path

from phymeo import actuation as ac
from phymeo import sim


class PressureRam(ac.ExternalBackend):
    """Small illustrative pressure-area law with viscous friction, in SI units."""

    def evaluate(self, inputs, memory, dt):
        force = 1e-4 * inputs["dp"] - 1.0 * inputs["rod.v"]
        return ac.ExternalResult({"rod.f": force})


def main():
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"), actuated_joints=("slide",))
    base = builder.lookup(arm, "link", "base")
    boom = builder.lookup(arm, "link", "boom")
    slide = builder.lookup(arm, "joint", "slide")

    a = builder.add_site(body=base, name="base_pin", position=(0.25, -0.80, 0.125))
    b = builder.add_site(body=boom, name="boom_pin", position=(0.40, 0, 0))
    cylinder = ac.ExternalModel(
        type_id="demo.pressure_ram",
        mechanical_port=ac.TranslationalPort(),
        backend=PressureRam(),
        inputs={
            "pressure": ac.InputPort("dp", unit="Pa"),
            "position": ac.InputPort("rod.x", unit="m", source="motion"),
            "velocity": ac.InputPort("rod.v", unit="m/s", source="motion"),
        },
        outputs={"effort": ac.OutputPort("rod.f", unit="N")},
    )
    lift = builder.add_actuator(model=cylinder, transmission=ac.PointToPoint(a, b, zero_length=0.50))
    feed = builder.add_actuator(joint=slide, model=ac.IdealMotor(), transmission=ac.Screw(lead=0.01))

    model = builder.finalize()
    state, out, control = model.state(), model.state(), model.control()
    control.set_actuator(lift, pressure=50_000)
    # A 10 mm lead converts this shaft torque to 2 N along the slide.
    control.set_actuator(feed, effort=2 * 0.01 / (2 * pi))

    with sim.solvers.SolverArticulation(model) as solver:
        for step in range(100):
            for actuator in model.actuators:
                actuator.step(state, out, control, dt=0.001)
            receipt = solver.step(state, out, control, dt=0.001)
            if receipt.status is not sim.StepStatus.ACCEPTED:
                raise RuntimeError(receipt.reason)
            state, out = out, state
            if step in (0, 49, 99):
                ram = state.actuator(lift)
                print(f"step {step + 1:3d}  span {ram.line.length:.6f} m  "
                      f"ram {ram.effort:.5f} N  slide {state.drive_effort[1]:.3f} N  "
                      f"yaw {state.joint_q[0]:.6f} rad")


if __name__ == "__main__":
    main()
