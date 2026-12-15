"""Reusable component definitions and instance-qualified mechanical bindings."""

from dataclasses import dataclass, field, replace

from ..core.validation import finite_real
from .backends import Backend, Host, NativeTYX
from .command import ActuatorCommand, CommandOutput, DutyCommand, EffortCommand
from .command_interfaces import CommandInterface
from .controllers import PD, PID, Controller
from .limits import EffortLimit, Limit
from .models import ActuatorModel, IdealMotor
from .power import IdealPowerSupply, PowerSupply
from .sensors import Encoder, Measurement, Sensor
from .signals import EffortMode, Signal
from .state import ActuatorOutput, ActuatorState, checked_memory
from .transmissions import Direct, Transmission


@dataclass(frozen=True, slots=True, kw_only=True)
class Actuator:
    """Reusable description of one scalar mechanical port, independent of its history."""

    model: ActuatorModel = field(default_factory=IdealMotor)
    transmission: Transmission = field(default_factory=Direct)
    sensor: Sensor = field(default_factory=Encoder)
    controller: Controller | None = None
    limits: Limit | tuple[Limit, ...] = ()
    power_supply: PowerSupply = field(default_factory=IdealPowerSupply)
    backend: Backend | None = None
    command_interface: CommandInterface | None = None
    effort_mode: EffortMode = EffortMode.EXPLICIT

    def __post_init__(self):
        for name, expected in (
            ("model", ActuatorModel),
            ("transmission", Transmission),
            ("sensor", Sensor),
            ("power_supply", PowerSupply),
        ):
            if not isinstance(getattr(self, name), expected):
                raise TypeError(f"{name} must be a {expected.__name__}")
        if self.controller is not None and not isinstance(self.controller, Controller):
            raise TypeError("controller must be a Controller")
        if self.command_interface is not None and not isinstance(
            self.command_interface, CommandInterface
        ):
            raise TypeError("command_interface requires a CommandInterface")
        object.__setattr__(self, "effort_mode", EffortMode(self.effort_mode))
        limits = (self.limits,) if isinstance(self.limits, Limit) else tuple(self.limits)
        if not all(isinstance(item, Limit) for item in limits):
            raise TypeError("expected actuator limits")
        object.__setattr__(self, "limits", limits)
        if self.backend is not None and not isinstance(self.backend, Backend):
            raise TypeError("backend must be a Backend")
        # An explicitly selected backend keeps its legacy command defaults.
        if (
            (self.backend is None or isinstance(self.model, IdealMotor))
            and type(self.controller) in (PD, PID)
            and self.controller.output is None
        ):
            descriptor = self.model.descriptor
            if descriptor is not None and descriptor.input_signal not in (None, Signal.CUSTOM):
                object.__setattr__(
                    self, "controller", replace(self.controller, output=descriptor.input_signal)
                )
        needs_tyx = any(
            getattr(stage, "requires_tyx", False)
            for stage in (self.controller, self.model, *limits)
        )
        use_tyx_pid = isinstance(self.model, IdealMotor) and getattr(
            self.controller, "prefers_tyx", False
        )
        if self.backend is None and not (needs_tyx or use_tyx_pid):
            object.__setattr__(self, "backend", Host())

    def execution_backend(self, device):
        """Choose the model device for built-in TYX components at finalization."""
        return NativeTYX(device) if self.backend is None else self.backend

    def bind(self, name, joint=None):
        transmission = self.transmission.bind(joint)
        return ActuatorHandle(name, replace(self, transmission=transmission))


def bind_actuator(
    value,
    *,
    name,
    joint=None,
    controller=None,
    motor=None,
    sensor=None,
    transmission=None,
    limits=None,
    effort_limit=None,
    command_interface=None,
    power_supply=None,
    effort_mode=None,
):
    """Normalize both the component API and existing declarations to a single binding."""
    if isinstance(value, Actuator):
        if any(
            item is not None
            for item in (
                controller,
                motor,
                sensor,
                transmission,
                limits,
                effort_limit,
                command_interface,
                power_supply,
                effort_mode,
            )
        ):
            raise ValueError("configure components on the Actuator or pass components separately")
        return value.bind(name, joint)
    if value is not None:
        if isinstance(value, Controller):
            if controller is not None:
                raise ValueError("provide the controller only once")
            controller = value
        else:
            if motor is not None:
                raise ValueError("provide the model only once, using model or motor")
            motor = value
    if motor is None and controller is None:
        raise ValueError("provide an actuator, motor or controller")
    if limits is not None and effort_limit is not None:
        raise ValueError("provide limits or effort_limit, not both")
    if motor is None:
        motor = IdealMotor()
    if effort_limit is not None:
        limits = EffortLimit(effort_limit)
    return Actuator(
        controller=controller,
        model=motor,
        command_interface=command_interface,
        power_supply=IdealPowerSupply() if power_supply is None else power_supply,
        effort_mode=EffortMode.EXPLICIT if effort_mode is None else effort_mode,
        sensor=Encoder() if sensor is None else sensor,
        transmission=Direct() if transmission is None else transmission,
        limits=() if limits is None else limits,
    ).bind(name, joint)


def _check_stage(result, expected, previous, label):
    if not isinstance(result, expected):
        raise TypeError(f"{label} must return {expected.__name__}")
    if len(result.memory) != len(previous):
        raise ValueError(f"{label} memory size changed during step")


@dataclass(frozen=True, slots=True, eq=False)
class ActuatorHandle:
    """Identity of a bound actuator. Mutable history belongs exclusively to State."""

    name: str
    definition: Actuator

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or self.name.strip() != self.name:
            raise ValueError("actuator requires a nonempty, unpadded name")
        if not self.transmission.joints:
            raise ValueError("actuator requires a bound transmission")

    @property
    def transmission(self):
        return self.definition.transmission

    @property
    def model(self):
        return self.definition.model

    @property
    def world(self):
        return self.transmission.joints[0].world_key

    def initialize(self, position, velocity, backend):
        spec = self.definition
        if spec.effort_mode is not EffortMode.EXPLICIT:
            raise NotImplementedError("the synchronous actuator path supports explicit effort only")
        backend.validate(spec.model)
        spec.model.validate()
        memory = checked_memory(spec.sensor.initial_memory())
        feedback = spec.sensor.sample(position, velocity, memory, 0.0)
        _check_stage(feedback, Measurement, memory, "sensor")
        command = spec.model.initial_command(position, velocity)
        if not isinstance(command, ActuatorCommand):
            raise TypeError("model initial_command must return an ActuatorCommand")
        controller_memory = ()
        if spec.controller is not None:
            if spec.model.descriptor is not None:
                expected = spec.model.descriptor.input_signal
                actual = getattr(spec.controller, "output", None)
                if actual is None:
                    actual = {EffortCommand: Signal.EFFORT, DutyCommand: Signal.DUTY}.get(
                        spec.controller.output_type
                    )
                if expected is None or actual != expected:
                    raise TypeError(
                        f"{self.name}: controller output type {actual} does not match "
                        f"model command {expected or 'requiring distinct input ports'}"
                    )
            if spec.controller.output_type is not spec.model.controller_command_type(command):
                raise TypeError("controller output type does not match model command")
            command = spec.controller.initial_command(feedback.position, feedback.velocity)
            if not isinstance(command, ActuatorCommand):
                raise TypeError("controller initial_command must return an ActuatorCommand")
            controller_memory = checked_memory(spec.controller.initial_memory())
        command_memory = ()
        if spec.command_interface is not None:
            command_memory = tuple(spec.command_interface.initial_memory(command))
            if any(type(item) is not type(command) for item in command_memory):
                raise TypeError(f"{self.name}: invalid command interface history")
        state = ActuatorState(
            self.name,
            self.world,
            position,
            velocity,
            memory=checked_memory(spec.model.initial_memory()),
            sensor_memory=feedback.memory,
            controller_memory=controller_memory,
            power_memory=checked_memory(spec.power_supply.initial_memory()),
            command_memory=command_memory,
            measured_position=feedback.position,
            measured_velocity=feedback.velocity,
        )
        return state, command

    def measure(self, position, velocity, previous, dt):
        feedback = self.definition.sensor.sample(position, velocity, previous.sensor_memory, dt)
        _check_stage(feedback, Measurement, previous.sensor_memory, "sensor")
        return feedback

    def evaluate(self, command, position, velocity, previous, dt):
        """Build one candidate. Only the controller consumes sensor measurements."""
        spec = self.definition
        feedback = self.measure(position, velocity, previous, dt)

        controller_memory = previous.controller_memory
        if spec.controller is not None:
            signal = spec.controller.compute(
                command, feedback.position, feedback.velocity, controller_memory, dt
            )
            _check_stage(signal, CommandOutput, controller_memory, "controller")
            if type(signal.command) is not spec.controller.output_type:
                raise TypeError("controller returned the wrong model input")
            command, controller_memory = (
                spec.model.controller_command(signal.command),
                signal.memory,
            )

        supply = spec.power_supply.apply(command, position, velocity, previous.power_memory, dt)
        _check_stage(supply, CommandOutput, previous.power_memory, "power supply")
        if type(supply.command) is not type(command):
            raise TypeError("power supply changed the model input type")
        output = spec.backend.evaluate(
            spec.model, supply.command, position, velocity, previous.memory, dt
        )
        _check_stage(output, ActuatorOutput, previous.memory, "actuator model")
        effort = output.effort
        for limit in spec.limits:
            effort = finite_real(limit.apply(effort, position, velocity), "limited effort")
        return ActuatorState(
            self.name,
            self.world,
            position,
            velocity,
            requested_effort=output.effort,
            effort=effort,
            memory=output.memory,
            telemetry=output.telemetry,
            sensor_memory=feedback.memory,
            controller_memory=controller_memory,
            power_memory=supply.memory,
            measured_position=feedback.position,
            measured_velocity=feedback.velocity,
        )
