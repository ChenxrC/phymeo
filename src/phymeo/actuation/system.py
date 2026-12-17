"""Immutable actuator bindings and pure candidate evaluation for multirate stepping."""

from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import StrEnum
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ..core.validation import finite_real
from ._control import ControlBinding, control_ticks, require_sensor, sensor_value
from .actuator import Actuator, _ActuatorBatch
from .command import ActuatorCommand
from .models import (
    ExternalModel,
    IdealMotor,
    ModelDescriptor,
    PortMapping,
    RotationalPort,
    TranslationalPort,
)
from .models.descriptor import InputPort, OutputPort
from .signals import Signal
from .transmissions import FixedTransmission, Transmission
from .transmissions.coordinates import Coordinate, resolve_joint, sample_motion
from .transmissions.point_to_point import SiteTransmission


def _signature(config):
    """Hash immutable component data. Coordinates replace builder-local joint handles."""
    if isinstance(config, StrEnum):
        return config.value
    if isinstance(config, SiteTransmission):
        return type(config).__name__, tuple(s.index for s in config.sites), config.zero_length
    if isinstance(config, tuple):
        return tuple(_signature(value) for value in config)
    if config is None or type(config) in (bool, str, int, float):
        return config
    if not is_dataclass(config) or not config.__dataclass_params__.frozen:
        raise TypeError("actuation parameters must be frozen dataclasses, scalars or tuples")
    params = tuple(
        (f.name, _signature(getattr(config, f.name)))
        for f in fields(config)
        if not (isinstance(config, Transmission) and f.name == "joints")
        # The registration name is already included in ActuationPlan.signature.
        and not (isinstance(config, Actuator) and f.name == "name")
        and not (isinstance(config, InputPort) and f.name == "at" and config.at is None)
        and not (isinstance(config, (InputPort, OutputPort)) and (
            f.name == "_implicit" or (f.name == "_names" and not config._names)
        ))
        # Omit absent named-port fields to preserve scalar fingerprints.
        and not (
            isinstance(config, Actuator)
            and f.name in ("transmissions", "timestep")
            and getattr(config, f.name) is None
        )
        and not (
            isinstance(config, ModelDescriptor)
            and f.name == "mechanical_ports"
            and config.mechanical_ports is None
        )
    )
    # Keep existing model identities stable across the external backend package move.
    module = type(config).__module__.replace(
        "phymeo.backends.external", "phymeo.actuation.backends.external", 1
    )
    return module, type(config).__qualname__, params


def _bound_descriptor(scene, actuator):
    if actuator.transmissions is None:
        return _check_transmission(scene, actuator, None, actuator.transmission)
    for axis, transmission in actuator._connections:
        _check_transmission(scene, actuator, axis, transmission)
    return actuator.model.descriptor


def _check_transmission(scene, actuator, axis, transmission):
    """Check known scalar URDF axes. Custom transmissions own coordinate conversions."""
    model = actuator.model
    descriptor = model.descriptor
    label = actuator.name if axis is None else f"{actuator.name}.{axis}"
    mechanical = (
        None
        if descriptor is None
        else (descriptor.mechanical_port if axis is None else descriptor.mechanical_ports[axis])
    )
    port = transmission.port_type
    if port is None and not isinstance(transmission, FixedTransmission):
        return descriptor
    kinds = set()
    for joint in transmission.joints if isinstance(transmission, Transmission) else ():
        asset = scene.instance(joint.asset).record.asset
        tree = getattr(asset, "model", None)
        tree = getattr(tree, "children", tree)
        if getattr(tree, "joint_types", None) is not None:
            kinds.add(tree.joint_types[joint.local_index])
    required = transmission.joint_kind
    if required and kinds and kinds != {required}:
        raise ValueError(f"{label}: transmission requires {required} joints")
    if isinstance(model, IdealMotor):
        if port is TranslationalPort or (port is None and kinds == {"prismatic"}):
            return ModelDescriptor(
                type_id=descriptor.type_id,
                mechanical_port=TranslationalPort(),
                inputs={"effort": Signal.EFFORT},
                outputs={"effort": Signal.EFFORT},
            )
        return descriptor
    if port is not None:
        if descriptor is None or not isinstance(mechanical, port):
            raise ValueError(f"{label}: transmission requires a {port.__name__}")
        return descriptor
    if descriptor is None:
        return None
    if isinstance(mechanical, RotationalPort):
        required = "revolute"
    else:
        required = "prismatic"
    if kinds and kinds != {required}:
        raise ValueError(
            f"{label}: {descriptor.type_id} requires {required} motion, "
            f"got {sorted(kinds)}. Use a transmission with an explicit coordinate conversion."
        )
    return descriptor


@dataclass(frozen=True, slots=True)
class _Connection:
    axis: str | None
    transmission: Transmission | SiteTransmission
    coords: tuple[Coordinate, ...]

    def sample(self, frame, q, qd, name):
        if isinstance(self.transmission, SiteTransmission):
            label = name if self.axis is None else f"{name}.{self.axis}"
            motion = self.transmission.sample(frame, label)
            return motion.position, motion.velocity, motion
        return sample_motion(self.transmission, self.coords, q, qd)

    def project(self, sample, projection, joint, site):
        if isinstance(self.transmission, SiteTransmission):
            return projection.project(sample, site)
        for c, ratio in zip(self.coords, projection, strict=True):
            joint[c.v] = joint.get(c.v, 0.0) + ratio * sample.effort
        return sample


def _gather(connections, frame, q, qd, name):
    """Sample a complete physical model at a single mechanical configuration."""
    if connections[0].axis is None:
        return connections[0].sample(frame, q, qd, name)
    x, v, projections = {}, {}, {}
    for binding in connections:
        key = binding.axis
        x[key], v[key], projections[key] = binding.sample(frame, q, qd, name)
    return MappingProxyType(x), MappingProxyType(v), projections


@dataclass(frozen=True, slots=True)
class ActuationPlan:
    """Shared topology. Each evaluation returns a new immutable candidate, never a commit."""

    actuators: tuple[Actuator, ...]
    coordinates: tuple[tuple[Coordinate, ...], ...]
    initial: tuple[Actuator.State, ...]
    defaults: tuple[ActuatorCommand, ...]
    descriptors: tuple[ModelDescriptor | None, ...]
    _index: Mapping
    model_id: str
    _batches: tuple = field(repr=False, compare=False)
    _runner: Mapping = field(repr=False, compare=False)
    _channels: Mapping = field(repr=False, compare=False)
    _sites: Mapping = field(repr=False, compare=False)
    _paths: frozenset[int]
    _connections: tuple[tuple[_Connection, ...], ...] = field(repr=False, compare=False)
    _controls: tuple[ControlBinding | None, ...] = field(repr=False, compare=False)
    _sensor_inputs: tuple[tuple, ...] = field(repr=False, compare=False)
    _step_inputs: tuple[tuple, ...] = field(repr=False, compare=False)

    @property
    def has_site_loads(self):
        return bool(self._paths)

    @classmethod
    def compile(cls, scene):
        coords, initial, defaults, indices = [], [], [], {}
        names = set()
        batches = {}
        descriptors = []
        paths = set()
        connections = []
        controls = []
        sensor_inputs = []
        step_inputs = []
        frame = None
        if scene.sites:
            from ..sim._sites import SiteFrame

            frame = SiteFrame(scene._site_bindings, scene.initial_q, scene.initial_qd)
        for i, a in enumerate(scene.actuators):
            if type(a) is not Actuator or a.name is None or (a.world, a.name) in names:
                raise ValueError("expected unique actuator names within each world")
            names.add((a.world, a.name))
            indices[a] = i
            bindings = []
            for axis, t in a._connections:
                if isinstance(t, SiteTransmission):
                    t.validate(scene._site_bindings)
                    paths.add(i)
                    row = ()
                else:
                    row = tuple(resolve_joint(scene, j) for j in t.joints)
                bindings.append(_Connection(axis, t, row))
            connections.append(tuple(bindings))
            coords.append(tuple(c for binding in bindings for c in binding.coords))
            descriptors.append(_bound_descriptor(scene, a))
            descriptor = descriptors[-1]
            measured = descriptor.sensor_inputs if descriptor is not None else ()
            sampled = (
                tuple(
                    (name, descriptor.axis(name), p)
                    for name, p in descriptor.inputs.items()
                    if p.source == "time" or p.at not in (None, 1.0)
                )
                if descriptor is not None
                else ()
            )
            if measured or sampled:
                if not isinstance(a.model, ExternalModel):
                    raise TypeError(f"{a.name}: sampled inputs require an ExternalModel")
                for _, _, port in measured:
                    require_sensor(a, port.source)
            sensor_inputs.append(measured)
            step_inputs.append(sampled)
            x, v, _ = _gather(bindings, frame, scene.initial_q, scene.initial_qd, a.name)
            backend = a.execution_backend(scene.device)
            binding = ControlBinding.compile(a, descriptors[-1])
            controls.append(binding)
            state, command = a.initialize(x, v, backend, binding)
            key = backend.batch_key(a)
            if key is not None:
                batches.setdefault((backend, key, a.timestep), []).append(i)
            initial.append(state)
            defaults.append(command)
        compiled = tuple(
            (tuple(ids), backend.compile_batch()) for (backend, _, _), ids in batches.items()
        )
        return cls(
            scene.actuators,
            tuple(coords),
            tuple(initial),
            tuple(defaults),
            tuple(descriptors),
            MappingProxyType(indices),
            scene.model_id,
            compiled,
            MappingProxyType({i: runner for ids, runner in compiled for i in ids}),
            MappingProxyType({c.v: c.drive for row in coords for c in row}),
            scene._site_bindings,
            frozenset(paths),
            tuple(connections),
            tuple(controls),
            tuple(sensor_inputs),
            tuple(step_inputs),
        )

    @property
    def signature(self):
        # Deliberately exclude builder-local identities from physical fingerprints.
        return tuple(
            (a.world, a.name, coords, _signature(a))
            for a, coords in zip(self.actuators, self.coordinates, strict=True)
        )

    def index(self, actuator):
        if type(actuator) is not Actuator or actuator not in self._index:
            raise ValueError("actuator does not belong to this model")
        return self._index[actuator]

    def descriptor(self, actuator):
        return self.descriptors[self.index(actuator)]

    def merge(self, previous, candidate, worlds):
        """Select only accepted or reset worlds, retaining all other actuator histories."""
        return tuple(
            new if a.world in worlds else old
            for a, old, new in zip(self.actuators, previous, candidate, strict=True)
        )

    def execution_groups(self):
        """A singleton is its own executor. A TYX group issues one batched evaluation."""
        grouped = {i: ids for ids, _ in self._batches if len(ids) > 1 for i in ids}
        for i, actuator in enumerate(self.actuators):
            indices = grouped.get(i)
            if indices is None:
                yield actuator
            elif i == indices[0]:
                yield _ActuatorBatch(tuple(self.actuators[j] for j in indices))

    def _compute(self, indices, motion, previous_samples, packet, dt, source, motion_at):
        """Advance a group from the given immutable histories and port motion."""
        samples, history, rows, times = {}, {}, [], {}
        batch = self._runner.get(indices[0])
        for i in indices:
            a = self.actuators[i]
            previous = previous_samples[i]
            times[i] = finite_real(previous.time + dt, "actuator time")
            if times[i] <= previous.time:
                raise ValueError("dt must advance actuator time")
            command = packet.actuator_commands[i]
            if type(command) is not type(self.defaults[i]):
                raise TypeError(f"wrong command for actuator {a.name}")
            if a.command_interface is not None:
                old = previous.command_memory
                command, memory = a.command_interface.apply(command, old, dt)
                if (
                    type(command) is not type(self.defaults[i])
                    or not isinstance(memory, tuple)
                    or len(memory) != len(old)
                    or any(type(c) is not type(command) for c in memory)
                ):
                    raise TypeError(f"invalid command history for {a.name}")
                history[i] = memory
            x, v, _ = motion(i)
            measured = self._sensor_inputs[i]
            measurements = a.sensor.signals(source) if measured else None
            model_inputs = [
                (name, sensor_value(a, measurements, key, port)) for name, key, port in measured
            ]
            for name, axis, port in self._step_inputs[i]:
                if port.source == "time":
                    value = previous.time
                else:
                    q, qd, _ = motion_at(i, port.at)
                    value = q if port.signal is Signal.POSITION else qd
                    if axis is not None:
                        value = value[axis]
                model_inputs.append((name, value))
            binding = self._controls[i]
            if binding is not None:
                previous = a.sample_feedback(x, v, previous, dt)
                command, previous = binding.advance(
                    a,
                    source,
                    command,
                    x,
                    v,
                    previous,
                    times[i],
                    batch,
                    model_dt=dt,
                    measurements=measurements,
                )
            if batch is None:
                samples[i] = a.evaluate(
                    command,
                    x,
                    v,
                    previous,
                    dt,
                    prepared=binding is not None,
                    model_inputs=tuple(model_inputs),
                )
            else:
                rows.append((a, command, x, v, previous))
        if batch is not None:
            samples.update(zip(indices, batch.evaluate(tuple(rows), dt), strict=True))

        return {
            i: replace(sample, time=times[i], command_memory=history.get(i, sample.command_memory))
            for i, sample in samples.items()
        }

    def mechanical_packet(self, held, joint_f, site_f):
        """Map V to drive order, preserving independent feedforward and site loads."""
        if not np.isfinite(joint_f).all() or not np.isfinite(site_f).all():
            raise ValueError("non-finite actuator load")
        efforts = held.feedforward.copy()
        for v, d in self._channels.items():
            efforts[d] += joint_f[v]
        if any(v not in self._channels for v in np.flatnonzero(joint_f)):
            raise ValueError("joint_f requires an actuator drive channel")
        if not np.isfinite(efforts).all():
            raise ValueError("non-finite generalized drive effort")
        return replace(
            held, _effort=efforts.tobytes(), actuator_commands=(), _site_effort=site_f.tobytes()
        )

    def evaluate(self, state, packet, dt, *, worlds=None):
        """Pure full-plan diagnostic. Mechanical solvers never call this method."""
        if state.model_id != self.model_id or packet.model_id != self.model_id:
            raise ValueError("state and controls must belong to the actuation model")
        dt = finite_real(dt, "dt")
        if dt <= 0:
            raise ValueError("positive actuation dt required")
        trial = _ActuationStep(self, state, packet)
        for group in self.execution_groups():
            trial.add(group.members, worlds, packet, dt)
        return trial.packet(worlds)


class _TransmissionKinematics:
    """Share FK and projection data only within a single mechanical configuration."""

    def __init__(self, plan, source):
        self.plan = plan
        self.source = source
        self._site_frame = None
        self._motions = {}

    def motion(self, i):
        if i not in self._motions:
            q, qd = self.source.joint_q, self.source.joint_qd
            if i in self.plan._paths and self._site_frame is None:
                from ..sim._sites import SiteFrame

                self._site_frame = SiteFrame(self.plan._sites, q, qd)
            self._motions[i] = _gather(
                self.plan._connections[i], self._site_frame, q, qd, self.plan.actuators[i].name
            )
        return self._motions[i]

    def project(self, i, sample):
        """Keep a sparse contribution per drive so a later substep can replace it."""
        _, _, projection = self.motion(i)
        bindings = self.plan._connections[i]
        joint = {}
        site = np.zeros_like(self.source.joint_qd) if i in self.plan._paths else None
        if bindings[0].axis is None:
            sample = bindings[0].project(sample, projection, joint, site)
        else:
            ports = []
            for binding in bindings:
                axis = binding.axis
                port = binding.project(sample.ports[axis], projection[axis], joint, site)
                ports.append((axis, port))
            sample = replace(sample, ports=PortMapping(tuple(ports)))
        if any(not np.isfinite(value) for value in joint.values()):
            raise ValueError("non-finite generalized drive effort")
        if site is not None:
            if not np.isfinite(site).all():
                raise ValueError("non-finite generalized site load")
            columns = np.flatnonzero(site)
            site = columns, site[columns]
        return sample, (joint, site)


class _ActuationStep:
    """All unpublished drive substeps for one accepted mechanical input frame."""

    def __init__(self, plan, source, held, *, all_worlds=False):
        self.plan = plan
        self.source = source
        self.frame = getattr(source, "_frame", source)
        self.held = held
        self.samples = list(source.actuation)
        self._kinematics = _TransmissionKinematics(plan, source)
        self._loads = {}
        self._weighted_loads = {}
        self._preview_worlds = None if all_worlds else set()
        self._frozen_loads = None
        self._buffers = None

    def check(self, source):
        if source is not self.source or getattr(source, "_frame", source) is not self.frame:
            raise ValueError("actuator.step requires the same input frame")

    def add(
        self, members, worlds, packet, dt, *, previous=None, mechanical_state=None, motion_at=None
    ):
        if self._frozen_loads is not None and packet is not self.held:
            raise ValueError("commands changed during a frozen exchange")
        indices = tuple(self.plan.index(a) for a in members if worlds is None or a.world in worlds)
        if not indices:
            return False
        # Motion and load projection must use the same configuration, including
        # when an independent substep supplies a new predicted geometry.
        kinematics = self._kinematics
        if mechanical_state is not None and mechanical_state is not self.source:
            kinematics = _TransmissionKinematics(self.plan, mechanical_state)
        points = {}

        def sample_motion_at(i, fraction):
            # A manual call with only one mechanical state holds it over this model step.
            if motion_at is None:
                return kinematics.motion(i)
            if fraction not in points:
                points[fraction] = _TransmissionKinematics(self.plan, motion_at(fraction))
            return points[fraction].motion(i)

        samples = self.plan._compute(
            indices,
            kinematics.motion,
            self.samples if previous is None else previous,
            packet,
            dt,
            self.source,
            sample_motion_at,
        )
        # A failed group must leave the previous substep and any load edits intact.
        projected = {i: kinematics.project(i, sample) for i, sample in samples.items()}
        for i, (sample, loads) in projected.items():
            self.samples[i] = sample
            self._loads[i] = loads
        self.held = packet
        if worlds is None:
            self._preview_worlds = None
        elif self._preview_worlds is not None:
            self._preview_worlds.update(worlds)
        self._buffers = None
        return True

    def select_effort(self, member, efforts):
        """Project held or forecast port values at the accepted geometry.

        Leave the last actual sample, including its measured line forces, intact.
        """
        i = self.plan.index(member)
        sample = self.samples[i]
        if sample.ports:
            ports = PortMapping(
                tuple(
                    (name, replace(port, effort=value))
                    for (name, port), value in zip(sample.ports.items(), efforts, strict=True)
                )
            )
            selected = replace(sample, ports=ports)
        else:
            (effort,) = efforts
            selected = replace(sample, effort=effort)
        _, self._loads[i] = self._kinematics.project(i, selected)
        self._buffers = None

    def advance_controllers(self, members, duration):
        """Run residual control ticks without advancing an unfinished motor period."""
        changed = {}
        for a in members:
            period = getattr(a.controller, "timestep", None)
            if period is None:
                continue
            end = self.source.time[self.source.world_keys.index(a.world)] + duration
            i = self.plan.index(a)
            previous = self.samples[i]
            if not control_ticks(previous.controller_time, end, period):
                continue
            command = self.held.actuator_commands[i]
            if a.command_interface is not None:
                command, _ = a.command_interface.apply(command, previous.command_memory, a.timestep)
            x, v, _ = self._kinematics.motion(i)
            measured = a.sample_feedback(x, v, previous, 0.0)
            latch, updated = self.plan._controls[i].advance(
                a, self.source, command, x, v, measured, end, self.plan._runner.get(i)
            )
            self.samples[i] = replace(updated, controller_latch=latch)
            changed[a] = self.samples[i]
        return changed

    def weight_load(self, member, weight, *, last):
        """Sum this member's projected substep loads, including moving paths."""
        i = self.plan.index(member)
        joint, site = self._loads[i]
        if i not in self._weighted_loads:
            values = None if site is None else np.zeros_like(self.source.joint_qd)
            self._weighted_loads[i] = {}, values
        joints, sites = self._weighted_loads[i]
        for v, value in joint.items():
            joints[v] = joints.get(v, 0.0) + weight * value
        if site is not None:
            columns, values = site
            sites[columns] += weight * values
        if last:
            if sites is not None:
                columns = np.flatnonzero(sites)
                site = columns, sites[columns]
            self._loads[i] = joints, site
            self._buffers = None

    def _assemble(self, worlds):
        if self._buffers is None:
            qd = self.source.joint_qd
            joint_f = np.zeros_like(qd)
            site_f = np.zeros_like(qd) if self.plan.has_site_loads else np.empty(0)
            included = set()
        else:
            joint_f, site_f, included = self._buffers
            if included is None or (worlds is not None and included.issuperset(worlds)):
                return joint_f, site_f
            # The solver may select additional worlds. Work on copies so that
            # failed projections cannot partly change the user's edited preview.
            joint_f, site_f = joint_f.copy(), site_f.copy()

        held = {}
        for i, sample in enumerate(self.samples):
            if sample.world in included or (worlds is not None and sample.world not in worlds):
                continue
            if i in self._loads:
                joint, site = self._loads[i]
            elif sample.time > 0:
                # Hold port effort, not generalized force: J(q) may have changed.
                held[i], (joint, site) = self._kinematics.project(i, sample)
            else:
                continue
            for v, value in joint.items():
                joint_f[v] += value
            if site is not None:
                columns, values = site
                site_f[columns] += values
        for i, sample in held.items():
            self.samples[i] = sample
        self._buffers = joint_f, site_f, None if worlds is None else included.union(worlds)
        return joint_f, site_f

    def preview(self):
        return self._assemble(self._preview_worlds)

    def freeze_loads(self):
        """Detach the mechanical inputs from callback views and later drive samples."""
        self._frozen_loads = tuple(values.copy() for values in self.preview())

    def packet(self, worlds):
        if worlds is not None and any(self.samples[i].world not in worlds for i in self._loads):
            raise ValueError("actuator.step includes a world outside the solver selection")
        joint_f, site_f = self._frozen_loads or self._assemble(worlds)
        return self.plan.mechanical_packet(self.held, joint_f, site_f), tuple(self.samples)
