"""An in-memory black box. No native plugin or optional motor runtime required."""

from dataclasses import dataclass
from pathlib import Path

from phymeo import actuation as ac
from phymeo import sim


@dataclass(frozen=True, slots=True)
class VoltageMotor(ac.ExternalBackend):
    """Replayable reference adapter. Mechanical speed is supplied in rad/s."""

    capabilities = ac.Capabilities(
        variable_dt=True, substepping=True, trial_step=True, rollback=True, reset=True
    )

    kt: float = 0.2
    resistance: float = 2.0

    def initial_memory(self):
        return (0.0,)

    def evaluate(self, inputs, memory, dt):
        current = (inputs["motor.V"] - self.kt * inputs["shaft.w"]) / self.resistance
        heat = memory[0] + current**2 * self.resistance * dt
        return ac.ExternalResult(
            outputs={"shaft.tau": self.kt * current, "motor.I": current, "loss.J": heat},
            memory=(heat,),
        )


def run():
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    joint = builder.lookup(arm, "joint", "yaw")

    motor = ac.ExternalModel(
        type_id="electrical.dc_motor",
        backend=VoltageMotor(),
        mechanical_port=ac.RotationalPort(),
        inputs={
            "voltage": ac.InputPort("motor.V", unit="V"),
            "velocity": ac.InputPort("shaft.w", unit="rad/s", source="motion"),
        },
        outputs={
            "effort": ac.OutputPort("shaft.tau", unit="N*m"),
            "motor_current": ac.OutputPort("motor.I", unit="A"),
            "heat": ac.OutputPort("loss.J", unit="J"),
        },
    )
    drive = builder.add_actuator(
        joint=joint,
        model=motor,
        controller=ac.PID(kp=15, ki=0.0, kd=0.08, output=ac.Signal.VOLTAGE),
        transmission=ac.FixedGear(ratio=8),
    )
    model = builder.finalize()
    state_in, state_out, control = model.state(), model.state(), model.control()
    motor_in, motor_out = drive.state(state_in), drive.state()
    control.set_position(drive, 0.08)
    with sim.solvers.SolverArticulation(model) as solver:
        # The drive can also read a predicted state_in.snapshot() here.
        drive.step(state_in, control, motor_in, motor_out, dt=0.001)
        receipt = solver.step(state_in, state_out, control, dt=0.001)
        if receipt.status is not sim.StepStatus.ACCEPTED:
            raise RuntimeError(receipt.reason)
        sample = state_out.actuator(drive)
        print(f"motor current: {sample.outputs['motor_current']:.3f} A")
        print(f"motor torque: {sample.effort:.3f} Nm")
        print(f"joint torque: {state_out.drive_effort[0]:.3f} Nm")
        print(f"copper loss: {sample.outputs['heat']:.6f} J")
        return sample


if __name__ == "__main__":
    run()
