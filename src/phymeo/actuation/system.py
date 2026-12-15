"""Immutable actuator bindings and pure candidate evaluation for synchronous solvers."""

from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import StrEnum
from threading import RLock
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ..core.validation import finite_real
from .actuator import ActuatorHandle
from .command import ActuatorCommand
from .models import IdealMotor, ModelDescriptor, RotationalPort, TranslationalPort
from .signals import Signal
from .state import ActuatorState
from .transmissions import FixedTransmission, Transmission
from .transmissions.coordinates import Coordinate, resolve_joint, sample_motion


def _signature(config):
    """Hash immutable component data. Coordinates replace builder-local joint handles."""
    if isinstance(config, StrEnum):
        return config.value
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
    )
    return type(config).__module__, type(config).__qualname__, params


def _bound_descriptor(scene, handle):
    """Check known scalar URDF axes. Custom transmissions own coordinate conversions."""
    model = handle.model
    descriptor = model.descriptor
    transmission = handle.transmission
    if descriptor is None or not isinstance(transmission, FixedTransmission):
        return descriptor
    kinds = set()
    for joint in transmission.joints:
        asset = scene.instance(joint.asset).record.asset
        tree = getattr(asset, "model", None)
        tree = getattr(tree, "children", tree)
        if getattr(tree, "joint_types", None) is not None:
            kinds.add(tree.joint_types[joint.local_index])
    if isinstance(model, IdealMotor):
        if kinds == {"prismatic"}:
            return ModelDescriptor(
                type_id=descriptor.type_id,
                mechanical_port=TranslationalPort(),
                inputs={"effort": Signal.EFFORT},
                outputs={"effort": Signal.EFFORT},
            )
        return descriptor
    if isinstance(descriptor.mechanical_port, RotationalPort):
        required = "revolute"
    else:
        required = "prismatic"
    if kinds and kinds != {required}:
        raise ValueError(
            f"{handle.name}: {descriptor.type_id} requires {required} motion, "
            f"got {sorted(kinds)}. Use a transmission with an explicit coordinate conversion."
        )
    return descriptor


@dataclass(frozen=True, slots=True)
class ActuationPlan:
    """Shared topology. Each evaluation returns a new immutable candidate, never a commit."""

    actuators: tuple[ActuatorHandle, ...]
    coordinates: tuple[tuple[Coordinate, ...], ...]
    initial: tuple[ActuatorState, ...]
    defaults: tuple[ActuatorCommand, ...]
    descriptors: tuple[ModelDescriptor | None, ...]
    _index: Mapping
    model_id: str
    _batches: tuple = field(repr=False, compare=False)

    @classmethod
    def compile(cls, scene):
        coords, initial, defaults, indices = [], [], [], {}
        names = set()
        batches = {}
        descriptors = []
        for i, a in enumerate(scene.actuators):
            if type(a) is not ActuatorHandle or (a.world, a.name) in names:
                raise ValueError("expected unique actuator names within each world")
            names.add((a.world, a.name))
            indices[a] = i
            t = a.transmission
            row = tuple(resolve_joint(scene, j) for j in t.joints)
            coords.append(row)
            descriptors.append(_bound_descriptor(scene, a))
            x, v, _ = sample_motion(t, row, scene.initial_q, scene.initial_qd)
            backend = a.definition.execution_backend(scene.device)
            state, command = a.initialize(x, v, backend)
            key = backend.batch_key(a.definition)
            if key is not None:
                batches.setdefault((backend, key), []).append(i)
            initial.append(state)
            defaults.append(command)
        return cls(
            scene.actuators,
            tuple(coords),
            tuple(initial),
            tuple(defaults),
            tuple(descriptors),
            MappingProxyType(indices),
            scene.model_id,
            tuple(
                (tuple(indices), backend.compile_batch())
                for (backend, _), indices in batches.items()
            ),
        )

    @property
    def signature(self):
        # Deliberately exclude builder-local identities from physical fingerprints.
        return tuple(
            (a.world, a.name, coords, _signature(a.definition))
            for a, coords in zip(self.actuators, self.coordinates, strict=True)
        )

    def index(self, actuator):
        if type(actuator) is not ActuatorHandle or actuator not in self._index:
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

    def evaluate(self, state, packet, dt, *, worlds=None):
        """Return a temporary drive packet and next states from one accepted frame."""
        if state.model_id != self.model_id or packet.model_id != self.model_id:
            raise ValueError("state and controls must belong to the actuation model")
        dt = finite_real(dt, "dt")
        if dt <= 0:
            raise ValueError("positive actuation dt required")
        q, qd = state.joint_q, state.joint_qd
        candidate = list(state.actuation)
        # Start from the user's joint feedforward, never from a previous actuator output.
        command = packet.feedforward.copy()
        pending = {}
        batched = {i for indices, _ in self._batches for i in indices}
        projections = []
        history = {}
        for i, (a, coords, u) in enumerate(
            zip(self.actuators, self.coordinates, packet.actuator_commands, strict=True)
        ):
            if worlds is not None and a.world not in worlds:
                continue
            if type(u) is not type(self.defaults[i]):
                raise TypeError(f"wrong command for actuator {a.name}")
            interface = a.definition.command_interface
            if interface is not None:
                old = candidate[i].command_memory
                u, memory = interface.apply(u, old, dt)
                if (
                    type(u) is not type(self.defaults[i])
                    or not isinstance(memory, tuple)
                    or len(memory) != len(old)
                ):
                    raise TypeError(f"invalid command interface result for {a.name}")
                if any(type(c) is not type(u) for c in memory):
                    raise TypeError(f"invalid command history for {a.name}")
                history[i] = memory
            x, v, jacobian = sample_motion(a.transmission, coords, q, qd)
            if i in batched:
                pending[i] = (a, u, x, v, candidate[i])
            else:
                candidate[i] = a.evaluate(u, x, v, candidate[i], dt)
            projections.append((i, coords, jacobian))
        for indices, batch in self._batches:
            selected = tuple(i for i in indices if i in pending)
            if selected:
                results = batch.evaluate(tuple(pending[i] for i in selected), dt)
                for i, sample in zip(selected, results, strict=True):
                    candidate[i] = sample
        # Preserve declaration order even when different backends contribute to the same DOF.
        for i, coords, jacobian in projections:
            if i in history:
                candidate[i] = replace(candidate[i], command_memory=history[i])
            effort = candidate[i].effort
            for c, ratio in zip(coords, jacobian, strict=True):
                command[c.drive] = float(command[c.drive]) + ratio * effort
        if not np.isfinite(command).all():
            raise ValueError("non-finite generalized drive effort")
        # Joint-side caps remain with the mechanical drive after all contributions add.
        return replace(packet, _effort=command.tobytes(), actuator_commands=()), tuple(candidate)


@dataclass(slots=True, eq=False)
class _PreparedStep:
    """One-use link from an explicit actuator evaluation to a mechanical step."""

    source: object
    frame: object
    control: object
    held: object
    dt: float
    packet: object
    candidate: tuple[ActuatorState, ...]
    phase: str = "prepared"

    def claim(self, state, packet, dt):
        if self.phase != "prepared":
            raise RuntimeError("this actuation step is already in use or awaiting commit")
        if state is not self.source or state._frame is not self.frame or dt != self.dt:
            raise ValueError("prepared actuation requires the same input frame and dt")
        if packet is not self.held:
            raise ValueError("control changed after actuation.step; discard and prepare again")
        self.phase = "running"

    def finish(self, accepted):
        with self.control._lock:
            self.phase = "accepted" if accepted else "rejected"
            if not accepted:
                self.control._prepared = None


class ActuationSystem:
    """Optional explicit scheduling for a synchronous solver on one frozen model.

    step() prepares a packet once. The solver publishes mechanics and actuator history
    atomically. commit() acknowledges that accepted frame and permits the next step.
    Rejected attempts release the packet automatically.
    """

    def __init__(self, model):
        from ..sim._model import Model

        if not isinstance(model, Model):
            raise TypeError("ActuationSystem requires a finalized Model")
        self.model = model
        self._pending = None
        self._lock = RLock()

    def step(self, state_in, control, *, dt):
        """Stage held commands for exactly one solver step and return the candidate samples."""
        from ..sim._buffers import Control, State

        if not isinstance(state_in, State) or not isinstance(control, Control):
            raise TypeError("expected State and Control")
        if state_in._model is not self.model or control._model is not self.model:
            raise ValueError("actuation operands must belong to this model")
        dt = finite_real(dt, "dt")
        with state_in._lock, control._lock, self._lock:
            if (
                state_in._lease
                or control._prepared is not None
                or (self._pending is not None and self._pending.phase != "rejected")
            ):
                raise RuntimeError("actuation is already prepared or awaiting commit")
            held = control.freeze()
            packet, samples = self.model.actuation.evaluate(state_in, held, dt)
            self._pending = control._prepared = _PreparedStep(
                state_in, state_in._frame, control, held, dt, packet, samples
            )
            return samples

    def commit(self):
        """Release the accepted packet for the next frame without advancing memory twice."""
        self._release("accepted")

    def discard(self):
        """Cancel a prepared packet before the mechanical solver has advanced."""
        self._release("prepared")

    def _release(self, expected):
        step = self._pending
        if step is None:
            raise RuntimeError("no pending actuation step")
        with step.control._lock, self._lock:
            if step is not self._pending or step.phase != expected:
                raise RuntimeError(f"expected a {expected} actuation step")
            step.phase = "committed" if expected == "accepted" else "discarded"
            step.control._prepared = self._pending = None
