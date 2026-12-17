"""Pack PhyMeo samples for the unchanged Newton explicit effort path.

Each thread owns its transient device buffers. The integral is reloaded from
the accepted frame on every call, including retries after a rejected step.
"""

from contextlib import nullcontext
from dataclasses import replace
from threading import local

import numpy as np

from ...backends._actuation_tyx import cuda, wp
from .._control import separate_control
from ..command import CommandOutput, DutyCommand, EffortCommand
from ..controllers import PID
from ..limits import CurrentDutyLimit, EffortLimit
from ..models import DCMotor
from ..sensors import Measurement
from ..state import ElectricalState
from ._newton.actuators.clamping.clamping_current_duty import ClampingCurrentDuty
from ._newton.actuators.clamping.clamping_effort_speed import ClampingEffortSpeed
from ._newton.actuators.clamping.clamping_max_effort import ClampingMaxEffort
from ._newton.actuators.controls.control_pd import ActuatorControlPD
from ._newton.actuators.controls.control_pid import ActuatorControlPID
from ._newton.actuators.effort_mode_explicit import _EffortModeExplicit
from ._newton.actuators.motor_dc import MotorDC
from ._newton.actuators.space import OutputSpace


def _fp32(values, name):
    with np.errstate(over="raise", invalid="raise"):
        array = np.asarray(values, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"non-finite NativeTYX {name}")
    return array


class NewtonBatch:
    """One component layout, with dynamic world selection and parameter values per slot."""

    def __init__(self, device):
        if device == "cuda:0" and not cuda.is_available():
            raise RuntimeError("NativeTYX cuda:0 requires an available TYX CUDA runtime")
        self.device = device
        self._scratch = local()

    def evaluate(self, rows, dt):
        # Do not allocate one cache entry for every possible subset of worlds.
        actuators = tuple(row[0] for row in rows)
        feedback = tuple(
            Measurement(
                previous.measured_position, previous.measured_velocity, previous.sensor_memory
            )
            if separate_control(a.controller)
            else a.measure(x, v, previous, dt)
            for a, _, x, v, previous in rows
        )
        mode = wp.use_cpu_mode("cpu_cpp") if self.device == "cpu" else nullcontext()
        with mode:
            work = getattr(self._scratch, "work", None)
            if work is None or work.actuators != actuators:
                work = _Workspace(actuators, wp.get_device(self.device))
                self._scratch.work = work
            return work.step(rows, feedback, dt)

    def sample_controller(self, actuator, command, x, v, memory, dt):
        """Launch the existing Newton control separately. Integrals always come from the frame."""
        mode = wp.use_cpu_mode("cpu_cpp") if self.device == "cpu" else nullcontext()
        with mode:
            if not hasattr(self._scratch, "controls"):
                self._scratch.controls = {}
            controls = self._scratch.controls
            if actuator not in controls:
                controls[actuator] = _Workspace(
                    (actuator,), wp.get_device(self.device), control_only=True
                )
            return controls[actuator].sample(command, x, v, memory, dt)


class _Workspace:
    def __init__(self, actuators, device, *, control_only=False):
        self.actuators = actuators
        self.device = device
        n = len(actuators)

        def array(values=None):
            data = np.zeros(n, np.float32) if values is None else _fp32(values, "parameters")
            return wp.array(data, dtype=float, device=device)

        def column(components, name, default=0.0):
            return array([getattr(item, name, default) for item in components])

        self.idx = wp.array(np.arange(n, dtype=np.uint32), dtype=wp.uint32, device=device)
        self.q, self.v, self.actual_v = array(), array(), array()
        self.target, self.rate, self.ff = array(), array(), array()
        self.raw, self.limited = array(), array()
        self.separate = separate_control(actuators[0].controller) and not control_only
        controls = [None if self.separate else s.controller for s in actuators]
        models = [s.model for s in actuators]
        dc = isinstance(models[0], DCMotor)
        common = dict(
            kp=column(controls, "kp"),
            kd=column(controls, "kd"),
            bias=column(controls, "bias"),
            output_space=OutputSpace.DUTY if dc else OutputSpace.EFFORT,
        )
        self.previous = self.next = None
        if isinstance(controls[0], PID):
            # Newton uses infinity for the unbounded integral option.
            caps = np.array(
                [c.integral_max if c.integral_max is not None else np.inf for c in controls],
                dtype=np.float32,
            )
            self.control = ActuatorControlPID(
                **common,
                ki=column(controls, "ki"),
                integral_max=wp.array(caps, dtype=float, device=device),
            )
            self.previous = self.control.State(integral=array())
            self.next = self.control.State(integral=array())
        else:
            # Open loop is a zero-gain Newton PD with a per-step feedforward signal.
            self.control = ActuatorControlPD(**common)
        self.control.finalize(device, n)
        if control_only:
            return

        self.motor = None
        self.supply = self.current = self.conductance = self.duty = self.voltage = None
        if dc:
            self.supply, self.current, self.conductance = array(), array(), array()
            self.duty, self.voltage = array(), array()
            self.motor = MotorDC(
                column(models, "kt"), column(models, "resistance"), column(models, "supply_voltage")
            )
            self.motor.finalize(device, n)
            self.motor.compute_supply_voltage(
                self.motor.supply_voltage, self.idx, self.supply, device=device
            )

        clamps = []
        for group in zip(*(s.limits for s in actuators), strict=True):
            if isinstance(group[0], CurrentDutyLimit):
                clamp = ClampingCurrentDuty(
                    column(group, "max_current"),
                    max_duty=column(group, "max_duty"),
                    min_voltage_estimate=column(group, "min_voltage_estimate"),
                    kt_estimate=array(),
                    resistance_estimate=array(),
                )
                clamp._use_motor_parameters(self.motor)
            elif isinstance(group[0], EffortLimit):
                clamp = ClampingMaxEffort(column(group, "max_effort"))
            else:
                clamp = ClampingEffortSpeed(
                    column(group, "saturation_effort"),
                    column(group, "velocity_limit"),
                    column(group, "max_motor_effort"),
                )
            clamps.append(clamp)
        self.mode = _EffortModeExplicit(
            self.control, self.motor, clamps, device, self.duty, self.voltage
        )

    def sample(self, command, x, v, memory, dt):
        step = float(_fp32(dt, "controller dt"))
        if step <= 0:
            raise ValueError("controller dt must be positive in FP32")
        for buf, value in (
            (self.q, x),
            (self.v, v),
            (self.target, command.q),
            (self.rate, command.qd),
            (self.ff, command.feedforward),
        ):
            buf.assign(_fp32([value], "controller input"))
        if self.previous is not None:
            self.previous.integral.assign(_fp32(memory, "integral"))
        self.control.compute(
            self.q,
            self.v,
            self.target,
            self.rate,
            self.ff,
            self.idx,
            self.idx,
            self.idx,
            self.idx,
            self.raw,
            self.previous,
            step,
            device=self.device,
        )
        if self.previous is not None:
            self.control.update_state(self.previous, self.next)
            memory = (float(self.next.integral.numpy()[0]),)
        value = float(self.raw.numpy()[0])
        output = (
            DutyCommand(value)
            if isinstance(self.actuators[0].model, DCMotor)
            else EffortCommand(value)
        )
        return CommandOutput(output, memory)

    def step(self, rows, feedback, dt):
        step = float(_fp32(dt, "dt"))
        if step <= 0:
            raise ValueError("dt must be positive in FP32")
        self.q.assign(_fp32([f.position for f in feedback], "measurement"))
        self.v.assign(_fp32([f.velocity for f in feedback], "measurement"))
        self.actual_v.assign(_fp32([row[3] for row in rows], "velocity"))
        commands = [row[1] for row in rows]
        if isinstance(commands[0], (EffortCommand, DutyCommand)):
            values = [c.duty if isinstance(c, DutyCommand) else c.effort for c in commands]
        else:
            self.target.assign(_fp32([c.q for c in commands], "target"))
            self.rate.assign(_fp32([c.qd for c in commands], "rate"))
            values = [c.feedforward for c in commands]
        self.ff.assign(_fp32(values, "feedforward"))
        if self.previous is not None:
            self.previous.integral.assign(
                _fp32([row[4].controller_memory[0] for row in rows], "integral")
            )
        force = self.mode.compute_force(
            None,
            self.q,
            self.v,
            self.target,
            self.rate,
            self.ff,
            self.idx,
            self.idx,
            self.idx,
            self.idx,
            self.raw,
            self.limited,
            self.previous,
            step,
            supply_voltage=self.supply,
            supply_current=self.current,
            actuator_indices=self.idx,
            motor_velocities=self.actual_v,
            motor_vel_indices=self.idx,
            supply_conductance=self.conductance,
        )
        if self.previous is not None:
            self.control.update_state(self.previous, self.next)
            integrals = _fp32(self.next.integral.numpy(), "PID result")
        raw = _fp32(self.raw.numpy(), "requested effort")
        efforts = raw if force is self.raw else _fp32(force.numpy(), "effort")
        if self.motor is not None:
            electrical = _fp32(
                [
                    a.numpy()
                    for a in (self.duty, self.supply, self.voltage, self.current, self.conductance)
                ],
                "motor output",
            )
        results = []
        for i, ((actuator, _, x, v, previous), measurement) in enumerate(
            zip(rows, feedback, strict=True)
        ):
            telemetry = None
            if self.motor is not None:
                duty, source, voltage, current, conductance = map(float, electrical[:, i])
                telemetry = ElectricalState(
                    duty, source, voltage, float(raw[i]) / actuator.model.kt, current, conductance
                )
            if actuator.controller is not None and not self.separate:
                output = ("duty", duty) if self.motor is not None else ("effort", float(raw[i]))
                previous = replace(
                    previous, controller_time=previous.time + dt, controller_outputs=(output,)
                )
            results.append(
                replace(
                    previous,
                    position=x,
                    velocity=v,
                    measured_position=measurement.position,
                    measured_velocity=measurement.velocity,
                    sensor_memory=measurement.memory,
                    requested_effort=float(raw[i]),
                    effort=float(efforts[i]),
                    electrical=telemetry,
                    controller_memory=previous.controller_memory
                    if self.previous is None
                    else (float(integrals[i]),),
                )
            )
        return results
