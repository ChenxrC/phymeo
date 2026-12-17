"""Host buffers for the joint-only scene contract. Arrays use independent FP64 storage."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from threading import RLock

import numpy as np

from ..actuation import Actuator, ActuatorCommand
from ..core.validation import finite_real
from ._model import Model, SourceHandle, _integer, _vector
from ._receipt import CommitStamp


def _array(data):
    # Each reader gets its own header over immutable bytes, including its shape/dtype.
    return np.frombuffer(data, dtype=np.float64)


class _BatchStamps:
    """Between resets all worlds advance by the same number of committed frames."""

    __slots__ = ("origin", "offset", "first", "_tuple")

    def __init__(self, origin, offset=0):
        self.origin = origin
        self.offset = offset
        self._tuple = None if offset else origin
        self.first = self._advance(origin[0]) if offset else origin[0]

    def _advance(self, stamp):
        return CommitStamp(stamp.runtime_id, stamp.world_key, stamp.generation,
                           stamp.epoch + self.offset, stamp.tick + self.offset)

    def materialize(self):
        if self._tuple is None:
            self._tuple = (self.first, *(self._advance(s) for s in self.origin[1:]))
        return self._tuple

    def __len__(self):
        return len(self.origin)

    def __iter__(self):
        return iter(self.materialize())

    def __getitem__(self, key):
        if key == 0:
            return self.first
        return self.materialize()[key]


@dataclass(frozen=True, slots=True)
class _Frame:
    q: bytes
    qd: bytes
    time: tuple[float, ...]
    stamps: tuple[CommitStamp, ...] | _BatchStamps
    drive_effort: bytes | None = None
    contact_effort: bytes | None = None
    actuation: tuple[Actuator.State, ...] = ()

    def stamp_tuple(self):
        return self.stamps.materialize() if isinstance(self.stamps, _BatchStamps) else self.stamps


@dataclass(frozen=True, eq=False, slots=True)
class StateSnapshot:
    """Owned selected fields; provenance identifies the retained frame being read.

    State.snapshot() keeps its original writable-copy behavior. State.read()
    supplies immutable byte-backed arrays and uses None for unselected fields.
    Neither form grants authority to advance or restore a runtime.
    """

    model_id: str
    world_keys: tuple[int, ...]
    joint_q: np.ndarray | None
    joint_qd: np.ndarray | None
    time: tuple[float, ...]
    stamps: tuple[CommitStamp, ...]
    drive_effort: np.ndarray | None = None
    contact_effort: np.ndarray | None = None
    actuation: tuple[Actuator.State, ...] | None = None
    # Keep the original immutable geometry for other drives holding their
    # previous effort. Editing this prediction cannot edit the accepted frame.
    _origin: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)

    @property
    def fields(self):
        return tuple(name for name in ("joint_q", "joint_qd", "drive_effort", "contact_effort", "actuation")
                     if getattr(self, name) is not None)


def _snapshot(model, frame):
    q, qd = _array(frame.q), _array(frame.qd)
    return StateSnapshot(
        model.model_id, model.world_keys, q.copy(), qd.copy(),
        frame.time, frame.stamp_tuple(),
        None if frame.drive_effort is None else _array(frame.drive_effort).copy(),
        None if frame.contact_effort is None else _array(frame.contact_effort).copy(),
        frame.actuation or None, _origin=(q, qd),
    )


@contextmanager
def _locked_states(*states):
    with ExitStack() as stack:
        for state in sorted(set(states), key=id):
            stack.enter_context(state._lock)
        yield


class State:
    """Joint buffers. Only an adapter can authorize the next input frame."""

    __slots__ = ("_model", "_frame", "_ticket", "_lease", "_lock", "_pristine", "_trial")

    def __init__(self, model: Model):
        if not isinstance(model, Model):
            raise TypeError("State requires a frozen Model")
        self._model = model
        self._lock = RLock()
        self._ticket = None
        self._trial = None
        self._lease = False
        self._pristine = True
        self._frame = _Frame(
            model.initial_q.tobytes(),
            model.initial_qd.tobytes(),
            (model.initial_time,) * len(model.world_keys),
            (),
            actuation=model.actuation.initial,
        )

    @property
    def model_id(self):
        return self._model.model_id

    @property
    def world_keys(self):
        return self._model.world_keys

    @property
    def joint_q(self):
        return _array(self._frame.q)

    @property
    def joint_qd(self):
        return _array(self._frame.qd)

    @property
    def actuation(self):
        """Pending actuator samples on the output buffer, otherwise accepted history."""
        return self._frame.actuation if self._trial is None else tuple(self._trial.samples)

    def actuator(self, handle: Actuator) -> Actuator.State:
        """Read a staged sample on state_out, otherwise the accepted actuator history."""
        samples = self._frame.actuation if self._trial is None else self._trial.samples
        return samples[self._model.actuation.index(handle)]

    @property
    def drive_effort(self):
        data = self._frame.drive_effort
        return None if data is None else _array(data)

    @property
    def contact_effort(self):
        data = self._frame.contact_effort
        return None if data is None else _array(data)

    @property
    def time(self):
        return self._frame.time

    @property
    def stamps(self):
        return self._frame.stamp_tuple()

    @property
    def epoch(self):
        return tuple(s.epoch for s in self.stamps) or (0,) * len(self._model.world_keys)

    def snapshot(self):
        """Copy the retained frame. Edit joint_q/qd for an independent actuator trial."""
        return _snapshot(self._model, self._frame)

    def read(self, *, fields, worlds=None):
        """Read selected fields of this buffer's retained confirmed frame.

        World selection is by external key, with output packed in model slot
        order. Q and V retain separate slices; generalized efforts use V.
        Metadata always includes the selected worlds, clocks and available
        commit stamps. Initial states have zero clocks and no runtime stamps.
        An old retained frame remains readable, but is not evidence of the
        runtime's latest frame. Use solver.observe() when that is required.
        Unavailable fields fail explicitly, rather than fabricating zeros.
        """
        if isinstance(fields, (str, bytes)):
            raise TypeError("fields requires a sequence of field names")
        selected_fields = tuple(fields)
        supported = ("joint_q", "joint_qd", "drive_effort", "contact_effort", "actuation")
        if any(not isinstance(name, str) or name not in supported for name in selected_fields):
            raise ValueError("E_FIELD_UNAVAILABLE: supported fields are " + ", ".join(supported))
        if len(set(selected_fields)) != len(selected_fields):
            raise ValueError("duplicate requested state field")
        model = self._model
        if worlds is None:
            selected_worlds = model.world_keys
        else:
            if isinstance(worlds, (str, bytes)):
                raise TypeError("worlds requires a sequence of integer world keys")
            requested = tuple(_integer(key, "world key") for key in worlds)
            if len(set(requested)) != len(requested):
                raise ValueError("duplicate requested world key")
            for key in requested:
                model.world_slot(key)
            requested_keys = set(requested)
            selected_worlds = tuple(key for key in model.world_keys if key in requested_keys)
        slots = tuple(model.world_slot(key) for key in selected_worlds)
        with self._lock:
            if self._lease:
                raise RuntimeError("cannot read a state buffer during an in-flight step")
            frame = self._frame
            columns = {"joint_q": frame.q, "joint_qd": frame.qd,
                       "drive_effort": frame.drive_effort, "contact_effort": frame.contact_effort}
            result = dict.fromkeys(supported)
            for name in selected_fields:
                if name == "actuation":
                    continue
                data = columns[name]
                if data is None:
                    raise ValueError(f"E_FIELD_UNAVAILABLE: {name} is not present in this frame")
                starts = model.world_q_starts if name == "joint_q" else model.world_v_starts
                values = _array(data)
                packed = b"".join(values[starts[slot]:starts[slot + 1]].tobytes() for slot in slots)
                result[name] = _array(packed)
            stamps = tuple(frame.stamps[slot] for slot in slots) if frame.stamps else ()
            return StateSnapshot(
                model.model_id, selected_worlds, result["joint_q"], result["joint_qd"],
                tuple(frame.time[slot] for slot in slots), stamps,
                result["drive_effort"], result["contact_effort"],
                tuple(a for key in selected_worlds for a in frame.actuation if a.world == key)
                if "actuation" in selected_fields else None,
            )

    def copy_from(self, other):
        if not isinstance(other, State) or other._model is not self._model:
            raise ValueError("copy_from requires states from the same model")
        if self is other:
            return
        with _locked_states(self, other):
            if self._lease or self._trial is not None:
                raise RuntimeError("cannot overwrite a buffer during a step")
            if self.stamps:
                owner = tuple((s.runtime_id, s.generation) for s in self.stamps)
                source = tuple((s.runtime_id, s.generation) for s in other.stamps)
                if source != owner:
                    raise ValueError(
                        "cannot replace a bound state from a different run or generation"
                    )
            frame = other._frame
            self._frame = _Frame(
                memoryview(frame.q).tobytes(),
                memoryview(frame.qd).tobytes(),
                frame.time,
                frame.stamps,
                frame.drive_effort,
                frame.contact_effort,
                frame.actuation,
            )
            self._pristine = False
            self._ticket = None


@dataclass(frozen=True, eq=False, slots=True)
class ControlPacket:
    """Immutable commands in drive order, with explicit world-to-channel slices."""

    model_id: str
    world_keys: tuple[int, ...]
    world_drive_starts: tuple[int, ...]
    _q: bytes
    _qd: bytes
    _effort: bytes
    _limit: bytes
    external_joint_efforts: tuple[tuple[SourceHandle, float], ...] = ()
    actuator_commands: tuple[ActuatorCommand, ...] = ()
    # Only an evaluated, single-attempt packet carries world-ordered site loads.
    _site_effort: bytes = b""

    @property
    def site_effort(self):
        """Generalized loads in V order, separate from held commands and drive caps."""
        return np.frombuffer(self._site_effort, dtype=np.float64) if self._site_effort else None

    def __post_init__(self):
        worlds = tuple(self.world_keys)
        starts = tuple(self.world_drive_starts)
        for value in (*worlds, *starts):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 0
            ):
                raise ValueError("control world keys and slice boundaries must be integers")
        if not worlds or len(set(worlds)) != len(worlds):
            raise ValueError("control packet requires unique world keys")
        if (
            len(starts) != len(worlds) + 1
            or starts[0] != 0
            or any(a > b for a, b in zip(starts, starts[1:]))
        ):
            raise ValueError("control packet requires ordered world drive boundaries")
        object.__setattr__(self, "world_keys", tuple(int(value) for value in worlds))
        object.__setattr__(self, "world_drive_starts", tuple(int(value) for value in starts))
        for name in ("_q", "_qd", "_effort", "_limit"):
            data = bytes(getattr(self, name))
            if len(data) != starts[-1] * np.dtype(np.float64).itemsize:
                raise ValueError("control packet fields must match the drive layout")
            object.__setattr__(self, name, data)

        loads = tuple((joint, finite_real(value, "external joint effort"))
                      for joint, value in self.external_joint_efforts)
        if any(not isinstance(joint, SourceHandle) or joint.kind != "joint"
               or joint.asset.world not in worlds for joint, _ in loads):
            raise ValueError("external effort must reference a joint in a packet world")
        if len({joint for joint, _ in loads}) != len(loads):
            raise ValueError("duplicate external joint effort")
        object.__setattr__(self, "external_joint_efforts", loads)
        if self._site_effort:
            data = bytes(self._site_effort)
            if not np.isfinite(np.frombuffer(data, dtype=np.float64)).all():
                raise ValueError("site effort must be finite")
            object.__setattr__(self, "_site_effort", data)
        commands = tuple(self.actuator_commands)
        if any(not isinstance(u, ActuatorCommand) for u in commands):
            raise TypeError("expected immutable actuator commands")
        object.__setattr__(self, "actuator_commands", commands)

    def world_slice(self, world_key):
        if isinstance(world_key, (bool, np.bool_)) or not isinstance(world_key, (int, np.integer)):
            raise KeyError(f"unknown world key: {world_key!r}")
        try:
            slot = self.world_keys.index(world_key)
        except ValueError:
            raise KeyError(f"unknown world key: {world_key!r}") from None
        return slice(self.world_drive_starts[slot], self.world_drive_starts[slot + 1])

    @property
    def target_q(self):
        return _array(self._q)

    @property
    def target_qd(self):
        return _array(self._qd)

    @property
    def feedforward(self):
        return _array(self._effort)

    @property
    def effort_limit(self):
        return _array(self._limit)


class Control:
    """Held targets plus editable actuator loads between actuator.step and solver.step."""

    __slots__ = ("_model", "_lock", "_packet", "_defaults", "_prepared")

    def __init__(self, model: Model):
        if not isinstance(model, Model):
            raise TypeError("Control requires a frozen Model")
        self._model = model
        self._lock = RLock()
        zeros = np.zeros(model.nd, dtype=np.float64).tobytes()
        self._defaults = ControlPacket(
            model.model_id,
            model.world_keys,
            model.world_drive_starts,
            model.initial_target_q.tobytes(),
            zeros,
            model._initial_feedforward().tobytes(),
            model.drive_effort_limit.tobytes(),
            actuator_commands=model.actuation.defaults,
        )
        self._packet = self._defaults
        self._prepared = None

    @property
    def model_id(self):
        return self._model.model_id

    def freeze(self):
        return self._packet

    def _pending_actuation(self):
        if self._prepared is None:
            raise RuntimeError("call actuator.step before accessing control.joint_f or control.site_f")
        return self._prepared[1]

    def _stage_held_actuation(self, source):
        from ._actuation import stage_held_actuation

        return stage_held_actuation(self, source)

    @property
    def joint_f(self):
        """Writable pending actuator loads in joint_qd order, before drive limits."""
        return self._pending_actuation().preview()[0].view()

    @property
    def site_f(self):
        """Pending site loads in velocity order, independent of joint drive limits."""
        return self._pending_actuation().preview()[1].view()

    def clear_actuation(self):
        """Cancel this actuator attempt without changing commands or accepted history."""
        from ._actuation import clear_actuation

        clear_actuation(self)

    def _pack(self, arrays, external_joint_efforts, actuator_commands):
        return ControlPacket(
            self.model_id,
            self._model.world_keys,
            self._model.world_drive_starts,
            *(array.tobytes() for array in arrays),
            external_joint_efforts=external_joint_efforts,
            actuator_commands=actuator_commands,
        )

    def set_position(self, actuator, position, *, velocity=0.0, feedforward=0.0):
        """Set single-joint position and velocity. Feedforward stays in controller output units."""
        from ..actuation import (
            PD,
            PID,
            ExternalController,
            FixedTransmission,
            PDCommand,
            PortCommand,
            Signal,
        )

        plan = self._model.actuation
        index = plan.index(actuator)
        transmission = actuator.transmission
        if actuator.transmissions and len(actuator.transmissions) == 1:
            transmission = next(iter(actuator.transmissions.values()))
        if not isinstance(transmission, FixedTransmission) or len(transmission.joints) != 1:
            raise ValueError("use set_actuator in actuator coordinates for this transmission")
        ratio = transmission.ratios[0]
        q = ratio * finite_real(position, "position")
        qd = ratio * finite_real(velocity, "velocity")
        ff = finite_real(feedforward, "feedforward")
        command = self._defaults.actuator_commands[index]
        if isinstance(command, PDCommand) or isinstance(actuator.controller, (PD, PID)):
            return self.set_actuator(actuator, q=q, qd=qd, feedforward=ff)
        # A composite actuator may already close its own position loop.
        descriptor = plan.descriptors[index]
        if isinstance(command, PortCommand) and descriptor is not None:
            ports = descriptor.commands
            if isinstance(actuator.controller, ExternalController):
                ports = tuple(
                    (k, p) for k, p in actuator.controller.inputs.items()
                    if p.source in (None, "command")
                )
            positions = [k for k, p in ports if p.signal is Signal.POSITION and not p.shape]
            rates = [k for k, p in ports if p.signal is Signal.VELOCITY and not p.shape]
            if len(positions) == 1 and len(rates) <= 1:
                if ff or (qd and not rates):
                    raise ValueError("model lacks the requested velocity or feedforward input")
                inputs = {positions[0]: q}
                if rates:
                    inputs[rates[0]] = qd
                return self.set_actuator(actuator, **inputs)
        raise ValueError("position targets require a position controller or one position command port")

    def set_actuator(self, actuator, **inputs):
        """Update held actuator-space signals without changing joint targets or loads."""
        index = self._model.actuation.index(actuator)
        with self._lock:
            commands = list(self._packet.actuator_commands)
            commands[index] = commands[index].updated(**inputs)
            self._packet = replace(self._packet, actuator_commands=tuple(commands))

    def set_external_joint_effort(self, joint: SourceHandle, value: float):
        """Hold an external load on a scalar joint; zero clears this joint."""
        from ..builders._robot_asset import RobotAsset
        from ..builders.floating_urdf import FloatingRobotAsset
        from ._multibody_asset import MultibodyAsset

        if not isinstance(joint, SourceHandle) or joint.kind != "joint":
            raise TypeError("external joint effort requires a joint source handle")
        if self._model.lookup(joint.asset, "joint", joint.source_name) != joint:
            raise ValueError("joint source does not match the model")
        record = self._model.instance(joint.asset).record
        asset = record.asset
        if isinstance(asset, MultibodyAsset):
            if asset.dimensions[joint.local_index] != (1, 1):
                raise ValueError("external joint effort requires a scalar joint")
        elif not isinstance(asset, (RobotAsset, FloatingRobotAsset)):
            raise ValueError("external joint effort requires a scalar robot joint")
        value = finite_real(value, "external joint effort")
        with self._lock:
            loads = dict(self._packet.external_joint_efforts)
            if value:
                loads[joint] = value
            else:
                loads.pop(joint, None)
            self._packet = replace(self._packet, external_joint_efforts=tuple(loads.items()))

    def set_joint_targets(self, handle, *, q=None, qd=None, feedforward=None, effort_limit=None):
        dest = self._model.drive_slice(handle)
        n = dest.stop - dest.start
        fields = ("target_q", "target_qd", "feedforward", "effort_limit")
        supplied = (q, qd, feedforward, effort_limit)
        where = f"asset {handle.name!r} world {handle.world}"
        updates = tuple(
            None if value is None else _vector(value, n, f"{where} {name}")
            for name, value in zip(fields, supplied)
        )
        for index in range(n):
            channel = dest.start + index
            label = f"{where} control channel {channel}"
            lower = self._model.drive_position_lower[channel]
            upper = self._model.drive_position_upper[channel]
            velocity_limit = self._model.drive_velocity_limit[channel]
            if updates[0] is not None:
                target = updates[0][index]
                if (lower is not None and target < lower) or (upper is not None and target > upper):
                    raise ValueError(f"{label} target_q is outside declared position limits")
            if updates[1] is not None and velocity_limit is not None:
                if abs(updates[1][index]) > velocity_limit:
                    raise ValueError(f"{label} target_qd exceeds declared velocity limit")
            if updates[3] is not None:
                limit = updates[3][index]
                if limit < 0 or limit > self._model.drive_effort_limit[channel]:
                    raise ValueError(f"{label} effort_limit exceeds the configured rating")
        if all(value is None for value in updates):
            return
        with self._lock:
            held = self._packet
            arrays = tuple(getattr(held, name).copy() for name in fields)
            for array, value in zip(arrays, updates):
                if value is not None:
                    array[dest] = value
            self._packet = self._pack(arrays, held.external_joint_efforts, held.actuator_commands)

    def clear(self, *, worlds=None):
        keys = self._model.world_keys if worlds is None else tuple(worlds)
        slices = tuple(self._defaults.world_slice(key) for key in keys)
        if len(set(keys)) != len(keys):
            raise ValueError("clear requires unique world keys")
        if not slices:
            return
        fields = ("target_q", "target_qd", "feedforward", "effort_limit")
        with self._lock:
            self.clear_actuation()
            arrays = tuple(getattr(self._packet, name).copy() for name in fields)
            for array, name in zip(arrays, fields):
                defaults = getattr(self._defaults, name)
                for dest in slices:
                    array[dest] = defaults[dest]
            loads = tuple(row for row in self._packet.external_joint_efforts if row[0].asset.world not in keys)
            commands = self._model.actuation.merge(
                self._packet.actuator_commands, self._defaults.actuator_commands, keys
            )
            self._packet = self._pack(arrays, loads, commands)
