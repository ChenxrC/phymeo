"""Public model-bound FP32 multibody solver."""

from dataclasses import dataclass
from threading import RLock

import numpy as np

from ..actuation.controllers import pd_effort
from ..actuation.limits import limit_effort
from ..backends._phycore_owners import NativeOwner, TyxOwner
from ..builders.native_assembly import ContactShape
from ..core.validation import validate_dt
from ._buffers import Control, State
from ._model import Model, SourceHandle
from ._multibody_compiler import MultibodyModelCompiler
from ._publication import FramePublisher, HostFrame, KnownRejection
from ._receipt import CommitStamp, StepReceipt, StepStatus


@dataclass(frozen=True)
class ContactWrench:
    """World-frame wrench on the second shape at the contact midpoint."""
    first: ContactShape
    second: ContactShape
    position_m: tuple[float, ...]
    force_n: tuple[float, ...]
    torque_nm: tuple[float, ...]


@dataclass(frozen=True)
class ConstraintObservation:
    """Single-world accepted step. Forces are sampled before Euler integration."""
    stamp: CommitStamp
    sample_time: float
    generalized_force: tuple[float, ...]  # public velocity order, N or N m
    constraint_rows: int | None
    contacts: tuple[ContactWrench, ...] | None  # None when collection was disabled


@dataclass(frozen=True)
class JointEffortObservation:
    """Accepted scalar-joint sample in N m (revolute) or N (prismatic)."""
    joint: SourceHandle
    stamp: CommitStamp
    sample_time: float
    external: float
    drive: float
    constraint: float


@dataclass(frozen=True)
class FixedJointLoad:
    """Parent on child, at the joint origin, expressed in joint axes."""
    joint: SourceHandle
    stamp: CommitStamp
    sample_time: float
    force_n: tuple[float, float, float]
    torque_nm: tuple[float, float, float]


class SolverPhyCore:
    """Bind a finalized scalar URDF scene to an FP32 solver.

    The model selects the execution device. CUDA defaults to native PhyCore;
    use_mujoco_tyx=True selects the TYX engine on the same GPU. CPU uses TYX.
    timestep is fixed at compilation. A differing step dt returns REJECTED.
    Swap input and output on ACCEPTED; reset after UNKNOWN. Close or use with.
    Set contact_observations=True to collect per-shape contact wrenches.
    fixed_joint_observations=True retains parent-on-child joint-frame loads.
    TYX accepts homogeneous worlds; reset(worlds=[key]) resets selected worlds.
    """

    def __init__(self, model: Model, *, timestep=0.001, use_mujoco_tyx=None, payload=None,
                 contact_observations=False, fixed_joint_observations=False):
        if not isinstance(model, Model):
            raise TypeError("SolverPhyCore requires a finalized sim.Model")
        if use_mujoco_tyx is not None and type(use_mujoco_tyx) is not bool:
            raise TypeError("use_mujoco_tyx requires a bool or None")
        self._tyx = model.device == "cpu" if use_mujoco_tyx is None else use_mujoco_tyx
        if model.device == "cpu" and not self._tyx:
            raise ValueError("native PhyCore requires a CUDA model; use mujoco_tyx on CPU")
        if self._tyx and payload is not None:
            raise ValueError("payload applies only to native PhyCore CUDA")
        if type(contact_observations) is not bool:
            raise TypeError("contact_observations requires a bool")
        if type(fixed_joint_observations) is not bool:
            raise TypeError("fixed_joint_observations requires a bool")
        self._collect_fixed = fixed_joint_observations
        self._collect_contacts = contact_observations
        self._nworld = len(model.world_keys)
        if self._nworld > 1 and not self._tyx:
            raise NotImplementedError("native PhyCore CUDA binding currently requires one world")
        self._payload = payload
        validate_dt(timestep, np.float32)
        self._model = model
        self._dt = timestep
        self._layout = MultibodyModelCompiler.compile(model, timestep, capture_frames=self._collect_fixed)
        template = self._layout.template
        self._fixed_ids = {(f.instance, f.source_name): i for i, f in enumerate(template.fixed_joint_frames)}
        self._shapes = {s.native_index: s for s in template.contact_shapes} if contact_observations else {}
        self._publisher = FramePublisher(model, allow_batch=True)
        self._lock = RLock()
        self._owner = self._new_owner()
        try:
            self._publisher.bind_initial(self._initial())
        except BaseException:
            self.close()
            raise

    @property
    def backend(self):
        """Selected engine. The execution device is available as model.device."""
        return "mujoco_tyx" if self._tyx else "phycore_cuda"

    def _new_owner(self):
        template = self._layout.template
        device = self._model.device
        if self._tyx:
            return TyxOwner(template, device, self._nworld, self._collect_fixed)
        return NativeOwner(template, device, self._payload, self._collect_contacts, self._collect_fixed)

    def _coordinates(self):
        return tuple(self._owner.read(field)[:, index].astype(np.float64).ravel()
                     for field, index in (("qpos", self._layout.q_index), ("qvel", self._layout.v_index)))

    def _initial(self):
        self._tick = np.zeros(self._nworld, np.int64)
        self._time = np.zeros(self._nworld)
        self._backend_time = np.zeros(self._nworld, np.float32)
        self._sample_time = self._backend_time.copy()
        self._reactions = [None] * self._nworld
        self._sample_external = {}
        self._sample_state = None
        self._fixed = self._owner.fixed_sample() if self._collect_fixed else None
        q, v = self._coordinates()
        m = self._model
        if (np.any(self._owner.read("time") != 0) or not np.array_equal(q, m.initial_q.astype(np.float32))
                or not np.array_equal(v, m.initial_qd.astype(np.float32))):
            raise ValueError("compiled initial coordinates differ from the model at FP32 precision")
        return HostFrame(m.initial_q, m.initial_qd, tuple(self._time), tuple(self._tick))

    def _advance(self, packet, dt):
        if dt != self._dt:
            raise KnownRejection("step duration differs from compiled timestep")
        layout = self._layout
        q, v = self._coordinates()
        q = q.reshape(self._nworld, -1)
        v = v.reshape(self._nworld, -1)
        def channels(a):
            return a.reshape(self._nworld, len(layout.drive_q))
        command = pd_effort(
            q[:, layout.drive_q], v[:, layout.drive_v], channels(packet.target_q),
            channels(packet.target_qd), layout.kp, layout.kd, channels(packet.feedforward),
        )
        drive = np.zeros_like(v)
        drive[:, layout.drive_v] = limit_effort(command, channels(packet.effort_limit))
        applied = drive.copy()
        for joint, value in packet.external_joint_efforts:
            index = self._model.v_slice(joint.asset).start + joint.local_index
            applied.flat[index] += value
        if any(not np.isfinite(a).all() or np.any(np.abs(a) > np.finfo(np.float32).max) for a in (drive, applied)):
            raise KnownRejection("applied joint effort exceeds FP32 range")
        native = np.zeros(v.shape, np.float32)
        native[:, layout.v_index] = applied
        self._owner.advance(native)
        end = self._backend_time + np.float32(dt)
        if np.any(end <= self._backend_time) or not np.array_equal(self._owner.read("time").reshape(-1), end):
            raise RuntimeError("backend clock did not confirm the requested increment")
        q, v = self._coordinates()
        if self._collect_fixed:
            self._fixed = self._owner.fixed_sample()
        self._reactions = None
        self._sample_external = dict(packet.external_joint_efforts)
        self._sample_time, self._backend_time = self._backend_time, end
        self._tick += 1
        self._time += dt
        return HostFrame(q, v, tuple(self._time), tuple(self._tick),
                         drive_effort=drive.ravel().astype(np.float32).astype(np.float64))

    def _reaction_samples(self):
        if self._reactions is not None:
            return self._reactions
        contacts = [[] for _ in self._model.world_keys]
        if self._collect_contacts:
            for slot, (a,b), pos, wrench in self._owner.contacts():
                contacts[int(slot)].append(ContactWrench(self._shapes[int(a)], self._shapes[int(b)],
                                                         tuple(pos.tolist()), tuple(wrench[:3].tolist()),
                                                         tuple(wrench[3:].tolist())))
        forces = self._owner.read("qfrc_constraint")[:,self._layout.v_index]
        rows = self._owner.read("nefc") if self._tyx else None
        self._reactions = [(tuple(f.tolist()), int(rows[i]) if rows is not None else None,
                            tuple(contacts[i]) if self._collect_contacts else None) for i,f in enumerate(forces)]
        return self._reactions

    def step(self, a: State, out: State, control: Control, contacts=None, *, dt: float) -> StepReceipt:
        with self._lock:
            if self._owner is None:
                raise RuntimeError("solver is closed")
            if contacts is not None:
                raise ValueError("SolverPhyCore computes its contacts internally")
            try:
                report = self._publisher.apply(a, out, control, dt, self._advance,
                                               supports_external_joint_effort=True)
            finally:
                if self._publisher._needs_reset:
                    self._sample_state = None
            if report.status is StepStatus.ACCEPTED:
                self._sample_state = out
            return report

    def _require_sample(self, state):
        if (state is not self._sample_state or self._owner is None or state._ticket is None
                or state._ticket is not state.stamps[0]):
            raise ValueError("observation requires the current accepted step or reset")

    def observe_fixed_joint_load(self, state: State, joint: SourceHandle) -> FixedJointLoad:
        """Read force and torque at the fixed joint at its world's last solve-time sample."""
        if not isinstance(state, State) or not isinstance(joint, SourceHandle) or joint.kind != "authored_joint":
            raise TypeError("fixed joint load requires a State and an authored_joint source handle")
        with self._lock, state._lock:
            self._require_sample(state)
            if not self._collect_fixed:
                raise ValueError("enable fixed_joint_observations to read fixed joint loads")
            if self._model.lookup(joint.asset, joint.kind, joint.source_name) != joint:
                raise ValueError("joint source does not match the model")
            index = self._fixed_ids.get((joint.asset.name, joint.source_name))
            if index is None:
                raise ValueError("joint has no retained fixed parent-child measurement")
            slot = self._model.world_slot(joint.world_key)
            row = self._fixed[slot, index].tolist()
            return FixedJointLoad(joint, state.stamps[slot], float(self._sample_time[slot]),
                                  tuple(row[:3]), tuple(row[3:]))

    def observe_joint_effort(self, state: State, joint: SourceHandle) -> JointEffortObservation:
        """Read the held external command, limited drive output and solved reaction for one joint."""
        if not isinstance(state, State) or not isinstance(joint, SourceHandle) or joint.kind != "joint":
            raise TypeError("joint effort observation requires a State and joint source handle")
        with self._lock, state._lock:
            self._require_sample(state)
            if self._model.lookup(joint.asset, "joint", joint.source_name) != joint:
                raise ValueError("joint source does not match the model")
            slot = self._model.world_slot(joint.world_key)
            v = self._model.v_slice(joint.asset).start + joint.local_index
            sample = self._reaction_samples()[slot]
            if sample is None:
                raise ValueError("observation requires the current accepted step")
            return JointEffortObservation(joint, state.stamps[slot], float(self._sample_time[slot]),
                                          self._sample_external.get(joint, 0.), float(state.drive_effort[v]),
                                          sample[0][v-self._model.world_v_starts[slot]])

    def observe_constraints(self, state: State, *, world=None) -> ConstraintObservation:
        """Copy the selected world's last accepted step. Contact samples are opt-in."""
        if not isinstance(state, State):
            raise ValueError("constraint observation requires the current accepted step")
        with self._lock, state._lock:
            self._require_sample(state)
            if world is None and self._nworld != 1:
                raise ValueError("select a world for a batched constraint observation")
            slot = 0 if world is None else self._model.world_slot(world)
            sample = self._reaction_samples()[slot]
            if sample is None:
                raise ValueError("observation requires the current accepted step")
            return ConstraintObservation(state.stamps[slot], float(self._sample_time[slot]), *sample)

    def reset(self, *, worlds=None):
        """Restore authored initial state for selected world keys. Control is caller-owned."""
        keys = self._model.world_keys if worlds is None else tuple(worlds)
        slots = tuple(self._model.world_slot(k) for k in keys)
        if not slots or len(set(slots)) != len(slots):
            raise ValueError("reset requires nonempty unique world keys")
        mask = np.zeros(self._nworld, bool)
        mask[list(slots)] = True

        def rebuild():
            new = self._new_owner()
            if mask.all():
                old, self._owner = self._owner, new
                old.close()
                return self._initial()
            try:
                self._reaction_samples()  # Preserve the other worlds before mutating shared contact storage.
                if self._collect_fixed:
                    self._fixed[mask] = new.fixed_sample()[mask]
                self._owner.reset_selected(mask, new)
            finally:
                new.close()
            self._sample_external = {k:v for k,v in self._sample_external.items() if k.world_key not in keys}
            for i in slots:
                self._reactions[i] = None
            self._tick[mask] = self._time[mask] = self._backend_time[mask] = self._sample_time[mask] = 0
            q,v = self._coordinates()
            previous = self._publisher.snapshot()
            drive = previous.drive_effort
            for i, selected in enumerate(mask):
                qs = slice(*self._model.world_q_starts[i:i+2])
                vs = slice(*self._model.world_v_starts[i:i+2])
                expected_q = self._model.initial_q[qs] if selected else previous.joint_q[qs]
                expected_v = self._model.initial_qd[vs] if selected else previous.joint_qd[vs]
                if (not np.array_equal(q[qs], expected_q.astype(np.float32))
                        or not np.array_equal(v[vs], expected_v.astype(np.float32))):
                    raise ValueError("partial reset coordinate verification failed")
                q[qs], v[vs] = expected_q, expected_v
                if selected and drive is not None:
                    drive[vs] = 0.
            if not np.array_equal(self._owner.read("time").reshape(-1), self._backend_time):
                raise RuntimeError("partial reset clock mismatch")
            return HostFrame(q,v,tuple(self._time),tuple(self._tick),drive_effort=drive)

        with self._lock:
            if self._owner is None:
                raise RuntimeError("solver is closed")
            try:
                state = self._publisher.reset(rebuild, worlds=keys)
            finally:
                if self._publisher._needs_reset:
                    self._sample_state = None
            self._sample_state = state
            return state

    def close(self):
        with self._lock:
            if self._owner is not None:
                self._owner.close()
                self._owner = None
                self._sample_state = None

    def __enter__(self):
        with self._lock:
            if self._owner is None:
                raise RuntimeError("solver is closed")
            return self

    def __exit__(self, *_):
        self.close()
