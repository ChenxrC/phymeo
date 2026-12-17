"""A reusable actuator and its per-registration state."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, overload

from ..core.capabilities import Capabilities
from ..core.validation import finite_real
from .backends import Backend, Host, NativeTYX
from .command import ActuatorCommand, CommandOutput, DutyCommand, EffortCommand, PortCommand
from .command_interfaces import CommandInterface
from .controllers import PD, PID, Controller, ExternalController
from .limits import EffortLimit, Limit
from .models import ActuatorModel, ExternalModel, IdealMotor, PortMapping
from .power import IdealPowerSupply, PowerSupply
from .sensors import Encoder, Measurement, Sensor
from .signals import EffortMode, Signal
from .state import (
    ActuatorOutput,
    ElectricalState,
    LineSample,
    Memory,
    PortState,
    checked_memory,
    same_memory_layout,
)
from .transmissions import Direct, Transmission
from .transmissions.point_to_point import SiteTransmission

if TYPE_CHECKING:
    from ..sim._buffers import Control, State, StateSnapshot
    from ..sim._model import Model


def _world(transmission):
    if isinstance(transmission, SiteTransmission):
        return transmission.sites[0].world
    return transmission.joints[0].world_key if transmission.joints else None


class _ActuatorBuffer:
    """Caller-owned references to immutable samples, one per registration."""

    __slots__ = ("_members", "_model", "_samples")

    def __init__(self, members, model=None, samples=None):
        self._members = members
        self._model = model
        self._samples = samples

    def actuator(self, actuator: "Actuator") -> "Actuator.State":
        """Read one member of a batch, or retain a sample before reusing this buffer."""
        if self._samples is None:
            raise ValueError("empty actuator buffer; initialize it with actuator.state(state_in)")
        return self._samples[self._members.index(actuator)]

    def __getattr__(self, name):
        if name.startswith("_") or len(self._members) != 1:
            raise AttributeError(name)
        return getattr(self.actuator(self._members[0]), name)

    def _check(self, members, model):
        if self._members != members or (self._model is not None and self._model is not model):
            raise ValueError("actuator buffer belongs to a different actuator or model")


class _Steppable:
    __slots__ = ()

    def _schedule(self, state, duration, period):
        """Count whole ticks from accepted clocks, retaining any fractional remainder."""
        clocks = {
            (state.time[state.world_keys.index(a.world)], state.actuator(a).time)
            for a in self.members
        }
        if len(clocks) > 1:
            for member in self.members:
                yield from member._schedule(state, duration, period)
            return
        start, clock = clocks.pop()
        offset = clock - start
        h = duration if period is None else period
        if clock + h <= clock:
            raise ValueError("actuator period cannot advance its clock")
        count = 1
        if period is not None:
            ticks = (duration - offset) / h
            nearest = round(ticks)
            if math.isclose(ticks, nearest, rel_tol=0.0, abs_tol=1e-8):
                ticks = nearest
            count = max(0, math.floor(ticks))
        for member in self.members:
            fixed = getattr(member.model, "fixed_dt", None)
            if fixed is not None and h != fixed:
                raise ValueError(f"{member.name} requires dt={fixed}")
            if count > 1 and not member.model_capabilities.substepping:
                raise ValueError(f"{member.name} does not support substepping")
            controller = member.controller
            if (
                isinstance(controller, ExternalController)
                and not controller.capabilities.substepping
            ):
                from ._control import control_ticks

                updates = (
                    count
                    if controller.timestep is None
                    else len(
                        control_ticks(
                            state.actuator(member).controller_time,
                            start + duration,
                            controller.timestep,
                        )
                    )
                )
                if updates > 1:
                    raise ValueError(f"{member.name} controller does not support substepping")
        yield self, h, count, offset

    def state(self, source: "State | Model | None" = None) -> _ActuatorBuffer:
        """Allocate a drive buffer from a State or Model, or an empty output buffer.

        An empty input starts at the finalized model's initial actuator state.
        Reusing an output never changes the frame that seeded it.
        """
        from ..sim._buffers import State
        from ..sim._model import Model

        if source is None:
            return _ActuatorBuffer(self.members)
        if isinstance(source, State):
            model, samples = source._model, source.actuation
        elif isinstance(source, Model):
            model, samples = source, source.actuation.initial
        else:
            raise TypeError("actuator.state expects a model or simulation State")
        return _ActuatorBuffer(
            self.members, model, tuple(samples[model.actuation.index(a)] for a in self.members)
        )

    @overload
    def step(
        self,
        mechanical_state: "State | StateSnapshot",
        control: "Control",
        state_in: _ActuatorBuffer,
        state_out: _ActuatorBuffer,
        *,
        dt: float | None = None,
        worlds=None,
        motion_at=None,
    ) -> None: ...

    @overload
    def step(
        self,
        state_in: "State",
        state_out: "State",
        control: "Control",
        *,
        dt: float | None = None,
        worlds=None,
    ) -> None: ...

    def step(self, *args, dt=None, worlds=None, motion_at=None, **kwargs):
        """Advance with independent drive buffers or with frame-owned history.

        step(mechanical_state, control, state_in, state_out, *, dt=None, worlds=None)
        reads motion from a State or its editable snapshot. Swap drive buffers
        to continue, or keep the same input to retry the same interval. For
        model ports requesting intermediate motion, motion_at(fraction) can
        supply a snapshot of this frame. Otherwise the supplied pose is held.

        step(state_in, state_out, control, *, dt=None, worlds=None) is the original
        frame-owned form. Repeated calls continue from the pending output.
        """
        if dt is None:
            dt = self.timestep
            if dt is None:
                raise ValueError("set an actuator timestep or pass dt to step()")
        # Let Python bind each signature, including mixed positional/keyword calls.
        if len(args) + len(kwargs) == 4 or "mechanical_state" in kwargs:
            return self._step_independent(
                *args, dt=dt, worlds=worlds, motion_at=motion_at, **kwargs
            )
        if motion_at is not None:
            raise TypeError("motion_at requires independent drive buffers")
        return self._step_frame(*args, dt=dt, worlds=worlds, **kwargs)

    def _step_independent(
        self, mechanical_state, control, state_in, state_out, *, dt, worlds=None, motion_at=None
    ):
        from ..sim._buffers import Control

        if not isinstance(control, Control):
            raise TypeError("expected a model Control")
        if not isinstance(state_in, _ActuatorBuffer) or not isinstance(state_out, _ActuatorBuffer):
            raise TypeError("use actuator.state() for both drive buffers")
        if state_in is state_out:
            raise ValueError("actuator.step requires distinct drive buffers")
        from ..sim._actuation import step_independent

        step_independent(
            control, self.members, mechanical_state, state_in, state_out, dt, worlds, motion_at=motion_at
        )

    def _step_frame(self, state_in, state_out, control, *, dt, worlds=None):
        from ..sim._buffers import Control

        if not isinstance(control, Control):
            raise TypeError("expected a model Control")
        from ..sim._actuation import step_actuators

        step_actuators(control, self.members, state_in, state_out, dt, worlds)


@dataclass(frozen=True, slots=True, eq=False)
class _ActuatorBatch(_Steppable):
    """One vectorized call. Each member keeps its own command and State slot."""

    members: tuple["Actuator", ...]

    @property
    def timestep(self):
        return self.members[0].timestep


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Actuator(_Steppable):
    """One physical model with one shared state across its mechanical ports. Each registration binds a fresh immutable Actuator.

    Identity distinguishes registrations even when all components match.
    Each registration can advance with frame-owned or caller-owned history.
    """

    model: ActuatorModel = field(default_factory=IdealMotor)
    transmission: Transmission | SiteTransmission | None = None
    transmissions: Mapping[str, Transmission | SiteTransmission] | None = None
    sensor: Sensor = field(default_factory=Encoder)
    controller: Controller | None = None
    limits: Limit | tuple[Limit, ...] = ()
    power_supply: PowerSupply = field(default_factory=IdealPowerSupply)
    backend: Backend | None = None
    command_interface: CommandInterface | None = None
    effort_mode: EffortMode = EffortMode.EXPLICIT
    timestep: float | None = None
    name: str | None = field(default=None, init=False)

    @dataclass(frozen=True, slots=True)
    class State:
        """Last sampled motion, port effort, memory and elapsed drive time in seconds."""

        name: str
        world: int
        position: float | None
        velocity: float | None
        requested_effort: float | None = 0.0
        effort: float | None = 0.0
        memory: Memory = ()
        sensor_memory: tuple[float, ...] = ()
        controller_memory: Memory = ()
        power_memory: tuple[float, ...] = ()
        measured_position: float | None = 0.0
        measured_velocity: float | None = 0.0
        electrical: ElectricalState | None = None
        telemetry: tuple[tuple[str, float | tuple[float, ...]], ...] = ()
        command_memory: tuple = ()
        line: LineSample | None = None
        ports: Mapping[str, PortState] = PortMapping(())
        time: float = 0.0
        controller_time: float | None = None
        controller_outputs: tuple[tuple[str, float | tuple[float, ...]], ...] = ()
        controller_latch: ActuatorCommand | None = field(default=None, repr=False)

        @property
        def outputs(self):
            """Read-only SI measurements and the final mechanical effort of this step."""
            result = dict(self.telemetry)
            result.update((f"controller.{key}", value) for key, value in self.controller_outputs)
            if self.electrical is not None:
                result.update(
                    (f.name, getattr(self.electrical, f.name)) for f in fields(self.electrical)
                )
            if not self.ports:
                result["effort"] = self.effort
            return MappingProxyType(result)

    def __post_init__(self):
        for name, expected in (
            ("model", ActuatorModel),
            ("sensor", Sensor),
            ("power_supply", PowerSupply),
        ):
            if not isinstance(getattr(self, name), expected):
                raise TypeError(f"{name} must be a {expected.__name__}")
        fixed = getattr(self.model, "fixed_dt", None)
        h = fixed if self.timestep is None else self.timestep
        if h is not None:
            h = finite_real(h, "actuator timestep")
            if h <= 0:
                raise ValueError("actuator timestep must be positive")
            if fixed is not None and h != fixed:
                raise ValueError(f"actuator timestep conflicts with fixed_dt={fixed}")
            object.__setattr__(self, "timestep", h)
        if isinstance(self.model, ExternalModel) and isinstance(
            self.controller, ExternalController
        ):
            from ._control import resolve_connections

            model, controller = resolve_connections(self.model, self.controller)
            object.__setattr__(self, "model", model)
            object.__setattr__(self, "controller", controller)
        descriptor = self.model.descriptor
        ports = descriptor.mechanical_ports if descriptor is not None else None
        self._bind_transmissions(ports)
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
        if ports is not None:
            if self.controller is not None and not (
                isinstance(self.controller, ExternalController)
                or (len(ports) == 1 and isinstance(self.controller, (PD, PID)))
            ):
                raise ValueError("a scalar controller requires one mechanical port")
            if (
                limits
                or (
                    len(ports) > 1
                    and type(self.sensor) is not Encoder
                    and not isinstance(self.controller, ExternalController)
                    and not descriptor.sensor_inputs
                )
                or type(self.power_supply) is not IdealPowerSupply
            ):
                raise ValueError(
                    "named ports require compatible sensors and internal limits and supply"
                )
            if self.backend is not None and not isinstance(self.backend, Host):
                raise ValueError("named mechanical ports require Host execution")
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

    def _bind_transmissions(self, ports):
        if ports is None:
            if self.transmissions is not None:
                raise ValueError("transmissions requires a model with mechanical_ports")
            if self.transmission is None:
                object.__setattr__(self, "transmission", Direct())
            if not isinstance(self.transmission, (Transmission, SiteTransmission)):
                raise TypeError("transmission requires a joint or site transmission")
        else:
            if self.transmission is not None or not isinstance(self.transmissions, Mapping):
                raise ValueError("named mechanical ports require transmissions={...} only")
            missing = set(ports) - set(self.transmissions)
            extra = set(self.transmissions) - set(ports)
            if missing or extra:
                raise ValueError(f"invalid transmissions: missing {missing}, unknown {extra}")
            bindings = []
            for key in ports:
                t = self.transmissions[key]
                if not isinstance(t, (Transmission, SiteTransmission)):
                    raise TypeError(f"{key} requires a joint or site transmission")
                bindings.append((key, t.bind()))
            if len({_world(t) for _, t in bindings}) != 1:
                raise ValueError("mechanical ports of one actuator cannot cross worlds")
            object.__setattr__(self, "transmissions", PortMapping(tuple(bindings)))

    def execution_backend(self, device):
        """Choose the model device for built-in TYX components at finalization."""
        return NativeTYX(device) if self.backend is None else self.backend

    @property
    def model_capabilities(self) -> Capabilities:
        if isinstance(self.model, ExternalModel):
            return self.model.capabilities
        return NativeTYX.capabilities if self.backend is None else self.backend.capabilities

    @property
    def capabilities(self) -> Capabilities:
        """Expose only operations supported by both participants of a composed drive."""
        caps = self.model_capabilities
        if isinstance(self.controller, ExternalController):
            other = self.controller.capabilities
            if not isinstance(other, Capabilities):
                raise TypeError("controller capabilities must be Capabilities")
            return Capabilities(
                **{
                    key: getattr(caps, key) and getattr(other, key)
                    for key in Capabilities.__dataclass_fields__
                }
            )
        return caps

    def bind(self, name, joint=None) -> "Actuator":
        """Bind a fresh registration without changing the reusable actuator."""
        if not isinstance(name, str) or not name or name.strip() != name:
            raise ValueError("actuator requires a nonempty, unpadded name")
        if self.transmissions is not None:
            if joint is not None:
                raise ValueError("bind joints in transmissions and omit joint")
            bound = replace(self)
        else:
            transmission = self.transmission.bind(joint)
            if isinstance(transmission, Transmission) and not transmission.joints:
                raise ValueError("actuator requires a bound transmission")
            bound = replace(self, transmission=transmission)
        object.__setattr__(bound, "name", name)
        return bound

    @property
    def members(self):
        """Registrations processed by one step, in declaration order."""
        return (self,)

    @property
    def _connections(self):
        if self.transmissions is None:
            return ((None, self.transmission),)
        return self.transmissions.bindings

    @property
    def world(self):
        return _world(self._connections[0][1])

    def _port_state(self, position, velocity, memory, efforts, telemetry=()):
        if not isinstance(efforts, Mapping) or set(efforts) != set(self.transmissions):
            raise ValueError(
                f"{self.name}: expected one effort per port {tuple(self.transmissions)}"
            )
        ports = PortMapping(
            tuple(
                (k, PortState(position[k], velocity[k], efforts[k], efforts[k]))
                for k in self.transmissions
            )
        )
        return self.State(
            self.name,
            self.world,
            None,
            None,
            requested_effort=None,
            effort=None,
            measured_position=None,
            measured_velocity=None,
            memory=memory,
            telemetry=telemetry,
            ports=ports,
        )

    def _command_history(self, command):
        if self.command_interface is None:
            return ()
        history = tuple(self.command_interface.initial_memory(command))
        if any(type(item) is not type(command) for item in history):
            raise TypeError(f"{self.name}: invalid command interface history")
        return history

    def initialize(self, position, velocity, backend, binding=None):
        if self.effort_mode is not EffortMode.EXPLICIT:
            raise NotImplementedError("the synchronous actuator path supports explicit effort only")
        backend.validate(self.model)
        self.model.validate()
        if not isinstance(self.capabilities, Capabilities):
            raise TypeError("Backend.capabilities must be a Capabilities instance")
        command = self.model.initial_command(position, velocity)
        if not isinstance(command, ActuatorCommand):
            raise TypeError("model initial_command must return an ActuatorCommand")
        if binding is not None:
            state = (
                self._port_state(
                    position,
                    velocity,
                    checked_memory(self.model.initial_memory()),
                    dict.fromkeys(self.transmissions, 0.0),
                )
                if self.transmissions is not None
                else self.State(
                    self.name,
                    self.world,
                    position,
                    velocity,
                    memory=checked_memory(self.model.initial_memory()),
                )
            )
            state = replace(
                state,
                sensor_memory=checked_memory(self.sensor.initial_memory()),
                power_memory=checked_memory(self.power_supply.initial_memory()),
                controller_memory=checked_memory(self.controller.initial_memory()),
            )
            state = self.sample_feedback(position, velocity, state, 0.0)
            command = binding.initial_command(
                self.controller, state.measured_position, state.measured_velocity
            )
            return replace(state, command_memory=self._command_history(command)), command
        if self.transmissions is not None:
            state = self._port_state(
                position,
                velocity,
                checked_memory(self.model.initial_memory()),
                dict.fromkeys(self.transmissions, 0.0),
            )
            return replace(state, command_memory=self._command_history(command)), command

        memory = checked_memory(self.sensor.initial_memory())
        feedback = self.sensor.sample(position, velocity, memory, 0.0)
        _check_stage(feedback, Measurement, memory, "sensor")
        controller_memory = ()
        if self.controller is not None:
            if self.model.descriptor is not None:
                expected = self.model.descriptor.input_signal
                actual = getattr(self.controller, "output", None)
                if actual is None:
                    actual = {EffortCommand: Signal.EFFORT, DutyCommand: Signal.DUTY}.get(
                        self.controller.output_type
                    )
                if expected is None or actual != expected:
                    raise TypeError(
                        f"{self.name}: controller output type {actual} does not match "
                        f"model command {expected or 'requiring distinct input ports'}"
                    )
            if self.controller.output_type is not self.model.controller_command_type(command):
                raise TypeError("controller output type does not match model command")
            command = self.controller.initial_command(feedback.position, feedback.velocity)
            if not isinstance(command, ActuatorCommand):
                raise TypeError("controller initial_command must return an ActuatorCommand")
            controller_memory = checked_memory(self.controller.initial_memory())
        command_memory = self._command_history(command)
        state = self.State(
            self.name,
            self.world,
            position,
            velocity,
            memory=checked_memory(self.model.initial_memory()),
            sensor_memory=feedback.memory,
            controller_memory=controller_memory,
            power_memory=checked_memory(self.power_supply.initial_memory()),
            command_memory=command_memory,
            measured_position=feedback.position,
            measured_velocity=feedback.velocity,
        )
        return state, command

    def measure(self, position, velocity, previous, dt):
        feedback = self.sensor.sample(position, velocity, previous.sensor_memory, dt)
        _check_stage(feedback, Measurement, previous.sensor_memory, "sensor")
        return feedback

    def sample_feedback(self, position, velocity, previous, dt):
        if self.transmissions is not None:
            if len(self.transmissions) != 1:
                return previous
            key = next(iter(self.transmissions))
            position, velocity = position[key], velocity[key]
        sample = self.measure(position, velocity, previous, dt)
        return replace(
            previous,
            sensor_memory=sample.memory,
            measured_position=sample.position,
            measured_velocity=sample.velocity,
        )

    def evaluate(
        self, command, position, velocity, previous, dt, *, prepared=False, model_inputs=()
    ):
        """Build a candidate from commands, measured signals and physical motion."""
        if self.transmissions is not None:
            if model_inputs:
                command = PortCommand(command.entries + model_inputs)
            output = self.backend.evaluate(
                self.model, command, position, velocity, previous.memory, dt
            )
            _check_stage(output, ActuatorOutput, previous.memory, "actuator model")
            sample = self._port_state(
                position, velocity, output.memory, output.effort, output.telemetry
            )
            if not prepared:
                return sample
            return replace(
                previous, ports=sample.ports, memory=sample.memory, telemetry=sample.telemetry
            )
        if not prepared:
            previous = self.sample_feedback(position, velocity, previous, dt)

        controller_memory = previous.controller_memory
        if self.controller is not None and not prepared:
            signal = self.controller.compute(
                command,
                previous.measured_position,
                previous.measured_velocity,
                controller_memory,
                dt,
            )
            _check_stage(signal, CommandOutput, controller_memory, "controller")
            if type(signal.command) is not self.controller.output_type:
                raise TypeError("controller returned the wrong model input")
            command, controller_memory = (
                self.model.controller_command(signal.command),
                signal.memory,
            )

        if model_inputs:
            command = PortCommand(command.entries + model_inputs)
        supply = self.power_supply.apply(command, position, velocity, previous.power_memory, dt)
        _check_stage(supply, CommandOutput, previous.power_memory, "power supply")
        if type(supply.command) is not type(command):
            raise TypeError("power supply changed the model input type")
        output = self.backend.evaluate(
            self.model, supply.command, position, velocity, previous.memory, dt
        )
        _check_stage(output, ActuatorOutput, previous.memory, "actuator model")
        effort = output.effort
        if isinstance(effort, Mapping):
            raise ValueError("a scalar actuator requires one scalar effort")
        for limit in self.limits:
            effort = finite_real(limit.apply(effort, position, velocity), "limited effort")
        if not prepared and isinstance(self.controller, (PD, PID)):
            from ._control import _scalar

            key = (self.controller.output or Signal.EFFORT).value
            previous = replace(
                previous,
                controller_time=previous.time + dt,
                controller_outputs=((key, _scalar(signal.command)),),
            )
        return replace(
            previous,
            position=position,
            velocity=velocity,
            requested_effort=output.effort,
            effort=effort,
            memory=output.memory,
            telemetry=output.telemetry,
            controller_memory=controller_memory,
            power_memory=supply.memory,
        )


def bind_actuator(
    value,
    *,
    name,
    joint=None,
    controller=None,
    motor=None,
    sensor=None,
    transmission=None,
    transmissions=None,
    limits=None,
    effort_limit=None,
    command_interface=None,
    power_supply=None,
    effort_mode=None,
    timestep=None,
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
                transmissions,
                limits,
                effort_limit,
                command_interface,
                power_supply,
                effort_mode,
            )
        ):
            raise ValueError("configure components on the Actuator or pass components separately")
        if timestep is not None:
            configured = replace(value, timestep=timestep)
            if value.timestep is not None and value.timestep != configured.timestep:
                raise ValueError("conflicting actuator timestep declarations")
            value = configured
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
        timestep=timestep,
        controller=controller,
        model=motor,
        command_interface=command_interface,
        power_supply=IdealPowerSupply() if power_supply is None else power_supply,
        effort_mode=EffortMode.EXPLICIT if effort_mode is None else effort_mode,
        sensor=Encoder() if sensor is None else sensor,
        transmission=transmission,
        transmissions=transmissions,
        limits=() if limits is None else limits,
    ).bind(name, joint)


def _check_stage(result, expected, previous, label):
    if not isinstance(result, expected):
        raise TypeError(f"{label} must return {expected.__name__}")
    if not same_memory_layout(result.memory, previous):
        raise ValueError(f"{label} memory size changed during step")
