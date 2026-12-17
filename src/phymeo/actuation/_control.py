"""Compile a controller's inputs and model destinations once per registration."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

from ..core.validation import finite_real
from .command import PDCommand, PortCommand, scalar_command
from .controllers import PD, PID, ExternalController
from .controllers.external import _coordinate
from .models import ExternalModel, PortMapping
from .models.descriptor import _units, port_units
from .sensors import Sensor
from .signals import Signal
from .state import checked_memory, same_memory_layout


def require_sensor(a, source):
    if type(a.sensor).signals is Sensor.signals:
        raise ValueError(f"{a.name}: {source} requires a sensor providing signals(state)")


def sensor_value(a, measurements, key, port):
    """Resolve named feedback in SI before evaluating either external component."""
    if not isinstance(measurements, Mapping) or key not in measurements:
        raise ValueError(f"{a.name}: sensor did not supply {key}")
    value = measurements[key]
    label = f"{a.name}: sensor.{key}"
    if not port.shape:
        if hasattr(value, "__len__") and getattr(value, "ndim", 1) != 0:
            raise ValueError(f"{label} expected a scalar. Specify shape=(n,) for a vector")
        return finite_real(value, label)
    if (
        isinstance(value, (str, bytes, Mapping, set))
        or not hasattr(value, "__len__")
        or len(value) != port.shape[0]
    ):
        raise ValueError(f"{label} requires {port.shape[0]} values")
    return tuple(finite_real(x, label) for x in value)


def _compatible(source, target):
    if source.signal != target.signal or source.shape != target.shape:
        return False
    units = port_units(source, _coordinate(source))
    return target.unit in units if units else source.unit == target.unit


def _resolved_port(port, **changes):
    if not changes:
        return port
    result = replace(port, **changes)
    object.__setattr__(result, "_names", port._names)
    object.__setattr__(result, "_implicit", tuple(k for k in port._implicit if k not in changes))
    return result


def _inherit_port(port, other, *, controller=False):
    """Fill missing widths and custom units without changing declared device units."""
    changes = {}
    if "shape" in port._implicit and other.shape:
        changes["shape"] = other.shape
    if (
        controller
        and "unit" in port._implicit
        and port.signal in (Signal.POSITION, Signal.VELOCITY, Signal.EFFORT)
    ):
        # The physical port determines the coordinate even if its file uses mm or rpm.
        units = port_units(other, _coordinate(other))
        if port.unit not in units:
            changes["unit"] = next(iter(units))
    if (
        port.signal is Signal.CUSTOM
        and "unit" in port._implicit
        and port.unit in (None, "1")
        and other.unit
        and "unit" not in other._implicit
    ):
        changes["unit"] = other.unit
    return _resolved_port(port, **changes)


def resolve_connections(model, controller):
    """Resolve explicitly linked ports per registration. Templates remain reusable."""
    desc = model.descriptor
    model_in, model_out = dict(desc.inputs), dict(desc.outputs)
    control_in, control_out = dict(controller.inputs), dict(controller.outputs)
    # The controller alone cannot know whether motion is angular or linear.
    for name, port in control_in.items():
        role, _, field = (port.source or "").partition(".")
        if role == "motion" and "unit" in port._implicit:
            axis = field.rpartition(".")[0]
            mechanical = (
                desc.mechanical_ports.get(axis) if desc.mechanical_ports else desc.mechanical_port
            )
            if mechanical is not None:
                unit = next(iter(_units(port.signal, mechanical)))
                control_in[name] = _resolved_port(port, unit=unit)
    for inputs, outputs, prefix in (
        (model_in, control_out, "controller."),
        (control_in, model_out, "model."),
    ):
        links = {
            name: p.source.removeprefix(prefix)
            for name, p in inputs.items()
            if p.source and p.source.startswith(prefix)
        }
        if not links and prefix == "controller.":
            # Use the same unambiguous destination rule as ControlBinding.compile.
            candidates = [
                (name, key)
                for name, p in inputs.items()
                if p.source is None
                for key, out in outputs.items()
                if p.signal == out.signal
                and _compatible(_inherit_port(out, p, controller=True), _inherit_port(p, out))
            ]
            if len(candidates) == 1:
                links = dict(candidates)
        for name, key in links.items():
            if key in outputs and outputs[key].signal == inputs[name].signal:
                outputs[key] = _inherit_port(
                    outputs[key], inputs[name], controller=outputs is control_out
                )
        # One output may feed several inputs, with width declared on only one of them.
        for name, key in links.items():
            if key in outputs and outputs[key].signal == inputs[name].signal:
                inputs[name] = _inherit_port(
                    inputs[name], outputs[key], controller=inputs is control_in
                )
    if model_in != dict(desc.inputs) or model_out != dict(desc.outputs):
        model = replace(model, descriptor=replace(desc, inputs=model_in, outputs=model_out))
    if control_in != dict(controller.inputs) or control_out != dict(controller.outputs):
        controller = replace(controller, inputs=control_in, outputs=control_out)
    return model, controller


def _scalar(value):
    if isinstance(value, PortCommand):
        return value.entries[0][1]
    return value.duty if hasattr(value, "duty") else value.effort


def separate_control(controller):
    return (
        isinstance(controller, ExternalController)
        or getattr(controller, "timestep", None) is not None
    )


def control_ticks(last, end, period):
    """Integer ticks avoid phase drift when a period is not a divisor of the exchange."""
    start = 0 if last is None else round(last / period) + 1
    stop = end / period
    nearest = round(stop)
    if nearest and math.isclose(stop, nearest, rel_tol=0, abs_tol=1e-8):
        stop = nearest
    return range(start, math.ceil(stop))


def _external_inputs(a, descriptor, controller):
    controller.backend.validate(controller)
    sources = []
    for name, p in controller.inputs.items():
        source = p.source or "command"
        role, _, key = source.partition(".")
        if role == "motion":
            axis, _, _ = key.rpartition(".")
            port = descriptor.mechanical_port
            if descriptor.mechanical_ports is not None:
                if axis not in descriptor.mechanical_ports:
                    raise ValueError(f"{a.name}: specify a motion port for {name}")
                port = descriptor.mechanical_ports[axis]
            elif axis:
                raise ValueError(f"{a.name}: unknown motion port {axis}")
            if p.unit not in _units(p.signal, port):
                raise ValueError(f"{a.name}: incompatible motion unit for {name}")
            key = axis
        elif role == "model":
            out = descriptor.outputs.get(key)
            if out is None or not _compatible(out, p):
                raise ValueError(f"{a.name}: missing or incompatible model output {key}")
        elif role == "sensor":
            require_sensor(a, source)
        sources.append((name, role, key, p))
    return tuple(sources)


@dataclass(frozen=True, slots=True)
class ControlBinding:
    """Each controlled input has one owner. Remaining public commands are held."""

    targets: PortMapping
    user_inputs: tuple
    sources: tuple

    @classmethod
    def compile(cls, a, descriptor):
        controller = a.controller
        if descriptor is None:
            if separate_control(controller):
                raise ValueError(f"{a.name}: sampled controllers require a model descriptor")
            return None
        explicit = {
            key: p.source.partition(".")[2]
            for key, p in descriptor.inputs.items()
            if p.source and p.source.startswith("controller.")
        }
        if not separate_control(controller) and not (
            isinstance(a.model, ExternalModel) and isinstance(controller, (PD, PID))
        ):
            if explicit:
                raise ValueError(f"{a.name}: missing controller output for {tuple(explicit)}")
            return None

        external = isinstance(controller, ExternalController)
        sources = _external_inputs(a, descriptor, controller) if external else ()
        output = getattr(controller, "output", None) or Signal.EFFORT

        def matches(name, port):
            if external:
                return name in controller.outputs and _compatible(controller.outputs[name], port)
            return name == output.value and port.signal == output and not port.shape

        for key, name in explicit.items():
            if not matches(name, descriptor.inputs[key]):
                raise TypeError(f"{a.name}: incompatible controller output {name} for {key}")
        if not explicit:
            names = controller.outputs if external else (output.value,)
            candidates = [
                (key, name)
                for key, port in descriptor.inputs.items()
                if port.source is None
                for name in names
                if matches(name, port)
            ]
            if len(candidates) != 1:
                raise TypeError(
                    f"{a.name}: controller output type has no unique destination, "
                    "set source='controller.<name>' on the model input"
                )
            explicit = dict(candidates)
        user = tuple((k, p.default) for k, p in descriptor.commands if k not in explicit)
        return cls(PortMapping(tuple(explicit.items())), user, sources)

    def initial_command(self, controller, x, v):
        command = controller.initial_command(x, v)
        if not self.user_inputs:
            return command
        entries = (
            command.entries
            if isinstance(command, PortCommand)
            else (("q", command.q), ("qd", command.qd), ("feedforward", command.feedforward))
        )
        return PortCommand(entries + self.user_inputs)

    def _inputs(self, a, user, x, v, previous, measurements, tick):
        entries = []
        for name, role, key, port in self.sources:
            if role == "command":
                value = user[name]
            elif role == "time":
                value = tick
            elif role == "sensor":
                value = sensor_value(a, measurements, key, port)
            elif role == "model":
                if previous.time == 0:
                    value = port.default
                elif port.signal is Signal.EFFORT and previous.ports:
                    value = previous.ports[key.split(".", 1)[0]].effort
                else:
                    value = previous.outputs[key]
            else:
                value = x if port.signal == Signal.POSITION else v
                if key:
                    value = value[key]
            entries.append((name, value))
        return PortCommand(tuple(entries))

    def _to_model(self, a, held, user):
        values = dict(held)
        if isinstance(a.model, ExternalModel):
            entries = [(key, values[name]) for key, name in self.targets.items()]
            entries.extend((key, user[key]) for key, _ in self.user_inputs)
            return PortCommand(tuple(entries))
        (name,) = self.targets.values()
        return a.model.controller_command(
            scalar_command(a.model.descriptor.input_signal, values[name])
        )

    def advance(
        self, a, state, command, x, v, previous, end, batch, *, model_dt=None, measurements=None
    ):
        """Sample at t=0 and each period in [start, end). The model holds its start value."""
        c = a.controller
        period = c.timestep
        dt = model_dt if period is None else period
        held = effective = previous.controller_outputs
        last = previous.controller_time
        memory = previous.controller_memory
        user = dict(command.entries) if isinstance(command, PortCommand) else {}
        external = isinstance(c, ExternalController)
        if not external:
            x, v = previous.measured_position, previous.measured_velocity
        if not external and isinstance(command, PortCommand):
            command = PDCommand(user["q"], user["qd"], user["feedforward"])
        ticks = (0,) if period is None else control_ticks(last, end, period)
        if external and len(ticks) > 1 and not c.capabilities.substepping:
            raise ValueError(f"{a.name} controller does not support substepping")
        if (
            external
            and ticks
            and measurements is None
            and any(role == "sensor" for _, role, _, _ in self.sources)
        ):
            measurements = a.sensor.signals(state)
        for n in ticks:
            tick = previous.time if period is None else n * period
            if external:
                resolved = self._inputs(a, user, x, v, previous, measurements, tick)
                signal = c.compute(resolved, x, v, memory, dt)
                held = signal.command.entries
            else:
                if batch is None:
                    signal = c.compute(command, x, v, memory, dt)
                else:
                    signal = batch.sample_controller(a, command, x, v, memory, dt)
                held = (((c.output or Signal.EFFORT).value, _scalar(signal.command)),)
            if not same_memory_layout(signal.memory, memory):
                raise ValueError(f"{a.name}: controller memory size changed during step")
            memory = checked_memory(signal.memory)
            if tick <= previous.time or math.isclose(tick, previous.time, rel_tol=1e-12):
                effective = held
            last = tick
        updated = replace(
            previous,
            controller_time=end if period is None else last,
            controller_outputs=held,
            controller_memory=memory,
            controller_latch=None,
        )
        return previous.controller_latch or self._to_model(a, effective, user), updated
