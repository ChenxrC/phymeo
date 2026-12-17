"""Public model-bound FP32 multibody solver."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import RLock

import numpy as np

from ..actuation.controllers import pd_effort
from ..actuation.limits import limit_effort
from ..backends._phycore_owners import MultibodyOwner
from ..backends.phycore_batch import PhyCoreBatchExecution
from ..builders.native_assembly import ContactShape
from ..core.capabilities import Capabilities
from ..core.validation import validate_dt
from ._actuation import consume_actuation
from ._buffers import Control, State, _Frame, _locked_states, _snapshot
from ._interval import duration, interval_steps
from ._model import Model, SourceHandle
from ._multibody_asset import compiled_joint_motors
from ._multibody_compiler import MultibodyModelCompiler
from ._publication import FramePublisher, HostFrame, KnownRejection, advance_fixed
from ._receipt import CommitStamp, StepReceipt, StepStatus, WorldProgress, WorldStatus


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
    site: float = 0.0


@dataclass(frozen=True)
class FixedJointLoad:
    """Parent on child, at the joint origin, expressed in joint axes."""
    joint: SourceHandle
    stamp: CommitStamp
    sample_time: float
    force_n: tuple[float, float, float]
    torque_nm: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class _Sample:
    start: np.ndarray
    end: np.ndarray
    external: dict
    site: np.ndarray | None
    fixed: np.ndarray | None


@dataclass(frozen=True, slots=True)
class _Trial:
    source: State
    target: State
    readback: HostFrame
    sample: _Sample
    frame: _Frame
    receipt: StepReceipt


def _select_backend(model, use_mujoco_tyx, payload):
    if not isinstance(model, Model):
        raise TypeError("SolverPhyCore requires a finalized sim.Model")
    if use_mujoco_tyx is not None and type(use_mujoco_tyx) is not bool:
        raise TypeError("use_mujoco_tyx requires a bool or None")
    tyx = model.device == "cpu" if use_mujoco_tyx is None else use_mujoco_tyx
    if model.device == "cpu" and not tyx:
        raise ValueError("native PhyCore requires a CUDA model; use mujoco_tyx on CPU")
    if tyx and payload is not None:
        raise ValueError("payload applies only to native PhyCore CUDA")
    return tyx


class SolverPhyCore:
    """Bind a finalized multibody scene to an FP32 solver.

    The model selects the execution device. CUDA defaults to native PhyCore;
    use_mujoco_tyx=True selects the TYX engine on the same GPU. CPU uses TYX.
    sort_constraints=True stabilizes dense pyramidal constraint rows on native
    CUDA. It does not order contact output or make solver reductions deterministic.
    timestep is fixed at compilation. A differing step dt returns REJECTED.
    Swap input and output on ACCEPTED; reset after UNKNOWN. Close or use with.
    Set contact_observations=True to collect per-shape contact wrenches.
    fixed_joint_observations=True retains parent-on-child joint-frame loads.
    Both backends accept homogeneous worlds; reset(worlds=[key]) resets selected worlds.
    """

    capabilities = Capabilities(substepping=True, trial_step=True, rollback=True, reset=True)

    def __init__(self, model: Model, *, timestep=None, use_mujoco_tyx=None, payload=None,
                 contact_observations=False, fixed_joint_observations=False, execution_options=None,
                 execution_mode="direct", sort_constraints=False):
        self._tyx = _select_backend(model, use_mujoco_tyx, payload)
        if type(sort_constraints) is not bool:
            raise TypeError("sort_constraints requires a bool")
        if sort_constraints and self._tyx:
            raise ValueError("sort_constraints requires native PhyCore CUDA")
        if execution_mode not in ("direct", "cuda_graph") or (execution_mode == "cuda_graph" and model.device == "cpu"):
            raise ValueError("execution_mode requires direct or cuda_graph on a CUDA device")
        self._execution_mode = execution_mode
        if type(contact_observations) is not bool:
            raise TypeError("contact_observations requires a bool")
        if type(fixed_joint_observations) is not bool:
            raise TypeError("fixed_joint_observations requires a bool")
        self._collect_fixed = fixed_joint_observations
        self._collect_contacts = contact_observations
        self._nworld = len(model.world_keys)
        self._payload = payload
        self._execution_options = dict(execution_options or {})
        if "sort_constraints" in self._execution_options:
            raise ValueError("pass sort_constraints directly to SolverPhyCore")
        if sort_constraints:
            self._execution_options["sort_constraints"] = True
        if timestep is None:
            timestep = model.multibody_template.compilation.timestep
        validate_dt(timestep, np.float32)
        self._model = model
        self._dt = timestep
        self._layout = MultibodyModelCompiler.compile(model, timestep, capture_frames=self._collect_fixed)
        self._lock = RLock()
        self._owner = self._new_owner()
        self._trial = None
        self._interface = None
        self._frame = None
        self._coupled = False
        self._elastic_link = False
        self._sample_state = None

    def batch_execution(self, *, contract_version=1) -> PhyCoreBatchExecution:
        """Claim device-resident execution on this instance before using synchronous states."""
        with self._lock:
            if contract_version != PhyCoreBatchExecution.contract_version:
                raise ValueError("unsupported batch execution contract version")
            if self._owner is None or self._interface == "sync":
                raise RuntimeError("batch execution requires an open solver without synchronous states")
            self._interface = "batch"
            return self._owner.runtime

    def _check_coupling_world(self, device, *, allow_cpu, allow_graph=False):
        def canonical(name):
            return "cuda:0" if name == "cuda" else name

        if (self._nworld != 1 or (not allow_cpu and not device.startswith("cuda"))
                or canonical(self._model.device) != canonical(device)
                or (not allow_graph and self._execution_mode != "direct")):
            raise ValueError("coupling requires one rigid world and particles on the same supported device and a supported execution mode")

    @contextmanager
    def _bind_coupling(self, device, *, allow_cpu=False, allow_graph=False):
        """Reserve one coupling clock. Failed construction does not claim the batch interface."""
        with self._lock:
            if self._coupled:
                raise RuntimeError("this rigid solver already has a coupling")
            self._check_coupling_world(device, allow_cpu=allow_cpu, allow_graph=allow_graph)
            previous = self._interface
            batch = self.batch_execution()
            try:
                if batch.has_pending:
                    raise RuntimeError("bind before staging commands")
                yield batch, self._layout.template, self._dt
            except BaseException:
                self._interface = previous
                raise
            self._coupled = True

    def _release_coupling(self):
        with self._lock:
            self._coupled = False

    def _prepare_sync(self):
        if self._interface == "batch":
            raise RuntimeError("the batch consumer owns this solver's state publication")
        if self._interface == "sync":
            return
        model = self._model
        template = self._layout.template
        self._fixed_ids = {(f.instance, f.source_name): i for i, f in enumerate(template.fixed_joint_frames)}
        self._shapes = {s.native_index: s for s in template.contact_shapes} if self._collect_contacts else {}
        self._accel_channels = []
        offset = 0
        for row in model.instances:
            if row.handle.world != model.world_keys[0]:
                continue
            accel = {v for _, _, v, _, _, enabled in row.record.options.get("usd_drives", ()) if enabled}
            self._accel_channels.extend(offset + i for i, v in enumerate(row.record.drive_v_indices) if v in accel)
            if accel:
                self._accel_asset = row.handle.name
            offset += row.record.nd
        by_dof = {motor.dof: motor for motor in compiled_joint_motors(template).values()}
        motor_axes = [(v, by_dof[native_v]) for v, native_v in
                      zip(self._layout.drive_v, self._layout.v_index[self._layout.drive_v], strict=True)
                      if native_v in by_dof]
        self._motor_v = [v for v, _ in motor_axes]
        self._motor_ctrl = [m.ctrl for _, m in motor_axes]
        self._motor_native_v = [m.dof for _, m in motor_axes]
        self._motor_columns = np.flatnonzero(np.isin(self._layout.drive_v, self._motor_v))
        self._motor_limits = np.asarray([m.effort_limit for _, m in motor_axes])
        self._motor_gears = np.asarray([m.gear for _, m in motor_axes])
        self._drive_workspace = None
        self._joint_effort_indices = {}
        self._held_loads = None
        self._has_feedback = bool(np.any(self._layout.kp) or np.any(self._layout.kd))
        self._publisher = FramePublisher(model, allow_batch=True, supports_site_loads=True)
        try:
            self._ctrl = self._owner.read("ctrl").copy() if self._motor_v else None
            self._saved_motor_ctrl = None
            reset = getattr(template.compilation, "keyframe_reset", None)
            if self._motor_v and reset is not None and reset.ctrl:
                saved_ctrl = dict(reset.ctrl)
                self._saved_motor_ctrl = np.asarray([saved_ctrl.get(i, 0.) for i in self._motor_ctrl])
            self._native_nv = self._owner.read("qvel").shape[1]
            self._publisher.bind_initial(self._initial())
            self._interface = "sync"
        except BaseException:
            self.close()
            raise

    @property
    def backend(self):
        """Selected engine. The execution device is available as model.device."""
        return "mujoco_tyx" if self._tyx else "phycore_cuda"

    @property
    def sort_constraints(self) -> bool:
        """Whether native dense constraint ordering was requested at construction."""
        return self._execution_options.get("sort_constraints", False)

    def _new_owner(self):
        template = self._layout.template
        device = self._model.device
        return MultibodyOwner(template, device, self._nworld, self._payload, self._tyx,
                              self._collect_contacts, self._collect_fixed, self._execution_options, self._execution_mode)

    def _joint_velocity_index(self, joint):
        cached = self._joint_effort_indices.get(joint)
        if cached is not None:
            return cached
        record = self._model.instance(joint.asset).record
        from ._multibody_asset import MultibodyAsset
        asset = record.asset
        if isinstance(asset, MultibodyAsset):
            _, dofs = asset.slices[joint.source_name]
            if dofs.stop - dofs.start != 1:
                raise ValueError("joint effort requires a scalar joint")
            local_index = dofs.start
        else:
            from ..builders.floating_urdf import FloatingRobotAsset
            local_index = joint.local_index + (6 if isinstance(asset, FloatingRobotAsset) else 0)
        index = self._model.v_slice(joint.asset).start + local_index
        self._joint_effort_indices[joint] = index
        return index

    def _coordinates(self, fields=None, *, trial=False):
        if fields is None:
            fields = self._owner.read("qpos", trial=trial), self._owner.read("qvel", trial=trial)
        return tuple(values[:, index].astype(np.float64).ravel()
                     for values, index in zip(fields, (self._layout.q_index, self._layout.v_index)))

    def _initial(self):
        self._held_packet = None
        self._tick = np.zeros(self._nworld, np.int64)
        self._time = np.full(self._nworld, self._model.initial_time)
        self._backend_time = self._time.astype(np.float32)
        self._sample_time = self._backend_time.copy()
        self._reactions = [None] * self._nworld
        self._sample_site = np.zeros(self._model.nv)
        self._sample_external = {}
        self._sample_state = None
        self._fixed = self._owner.fixed_sample() if self._collect_fixed else None
        self._initial_fixed = self._fixed.copy() if self._collect_fixed else None
        q, v = self._coordinates()
        m = self._model
        if (np.any(self._owner.read("time").reshape(-1) != self._backend_time) or not np.array_equal(q, m.initial_q.astype(np.float32))
                or not np.array_equal(v, m.initial_qd.astype(np.float32))):
            raise ValueError("compiled initial coordinates differ from the model at FP32 precision")
        self._frame = self._owner.prepare_host_frame() if self._model.device.startswith("cuda") else None
        if self._execution_mode == "cuda_graph":
            self._owner.runtime.prepare_step_graph(steps=1)
        return HostFrame(m.initial_q, m.initial_qd, tuple(self._time), tuple(self._tick))

    def _resolve_commands(self, packet, coordinates=None):
        layout = self._layout
        def channels(a):
            return a.reshape(self._nworld, len(layout.drive_q))
        command = channels(packet.feedforward)
        if self._has_feedback:
            fields = self._coordinates() if coordinates is None else coordinates
            q, v = (a.reshape(self._nworld, -1) for a in fields)
            # Acceleration drives convert feedback through inverse mass before adding effort.
            feedback = pd_effort(
                q[:, layout.drive_q], v[:, layout.drive_v], channels(packet.target_q),
                channels(packet.target_qd), layout.kp, layout.kd, 0.,
            )
        if self._has_feedback and self._accel_channels:
            columns = self._accel_channels
            for slot, position in enumerate(q):
                active = [i for i in columns if (layout.kp[i] or layout.kd[i])
                          and channels(packet.effort_limit)[slot, i] > 0.]
                acceleration = feedback[slot, active]
                if np.any(acceleration):
                    native_dofs = layout.v_index[layout.drive_v[active]]
                    if self._drive_workspace is None:
                        self._drive_workspace = self._model.kinematics(self._accel_asset)
                    response = self._drive_workspace.drive_inverse_mass(position, native_dofs)
                    feedback[slot, active] = np.linalg.solve(response, acceleration)
        if self._has_feedback:
            command = command + feedback
        drive = np.zeros((self._nworld, len(layout.v_index)), np.float64)
        drive[:, layout.drive_v] = limit_effort(command, channels(packet.effort_limit))
        applied = drive.copy()
        if self._motor_v:
            # These joint torques enter through the authored transmission.
            applied[:, self._motor_v] = 0.
        if packet.site_effort is not None:
            applied += packet.site_effort.reshape(applied.shape)
        loads = packet.external_joint_efforts
        if loads is not self._held_loads:
            self._held_indices = np.fromiter((self._joint_velocity_index(j) for j, _ in loads), np.intp)
            self._held_values = np.fromiter((value for _, value in loads), np.float64)
            self._held_loads = loads
        if loads:
            np.add.at(applied.reshape(-1), self._held_indices, self._held_values)
        return drive, applied, command

    def _apply_commands(self, packet, reaction=None, coupled=None, *, trial_last=None, coordinates=None):
        drive, applied, command = self._resolve_commands(packet, coordinates)
        layout = self._layout
        if reaction is not None or coupled is not None:
            # One force evaluation for prediction and integration. Authored
            # motor torques enter the prediction only, never applied twice.
            prediction = applied.copy()
            if self._motor_v:
                prediction[:, self._motor_v] += drive[:, self._motor_v]
            if coupled is None:
                applied += reaction(prediction[0])
        if any(not np.isfinite(a).all() or np.any(np.abs(a) > np.finfo(np.float32).max) for a in (drive, applied)):
            raise KnownRejection("applied joint effort exceeds FP32 range")
        native = np.zeros((self._nworld, self._native_nv), np.float32)
        native[:, layout.v_index] = applied
        if self._motor_v:
            inputs = drive[:, self._motor_v] / self._motor_gears
            if self._saved_motor_ctrl is not None:
                # mjData.ctrl keeps the raw key value even when the actuator saturates.
                held = command[:, self._motor_columns] == self._saved_motor_ctrl * self._motor_gears
                native_limit = packet.effort_limit.reshape(self._nworld, -1)[:, self._motor_columns] >= self._motor_limits
                inputs = np.where(held & native_limit, self._saved_motor_ctrl, inputs)
            if np.any(np.abs(inputs) > np.finfo(np.float32).max):
                raise KnownRejection("motor command exceeds FP32 range")
            self._ctrl[:, self._motor_ctrl] = inputs
        if trial_last is not None:
            if self._motor_v:
                self._owner.advance_trial(native, self._ctrl, last=trial_last)
            else:
                self._owner.advance_trial(native, last=trial_last)
        elif coupled is not None:
            coupled.advance(prediction[0], applied[0], self._ctrl)
        elif self._motor_v:
            self._owner.advance(native, self._ctrl)
        else:
            self._owner.advance(native)
        if self._motor_v:
            drive[:, self._motor_v] = self._owner.read("qfrc_actuator", trial=trial_last is not None)[:, self._motor_native_v]
        return drive.ravel().astype(np.float32).astype(np.float64)

    def _advance(self, packet, dt, reaction=None, *, coupled=None):
        if dt != self._dt:
            raise KnownRejection("step duration differs from compiled timestep")
        end = self._backend_time + np.float32(dt)
        if not np.isfinite(end).all() or np.any(end <= self._backend_time):
            raise KnownRejection("requested timestep cannot advance the FP32 backend clock")
        # Control.freeze() returns the same immutable packet until an edit.
        # Feedback and authored motors require fresh evaluation and sampling.
        if reaction is None and coupled is None and packet is self._held_packet:
            self._owner.advance(None)
            drive = self._held_drive
        else:
            if coupled is not None:
                drive = self._apply_commands(packet, coupled=coupled)
            else:
                drive = self._apply_commands(packet) if reaction is None else self._apply_commands(packet, reaction)
            self._sample_external = dict(packet.external_joint_efforts)
            self._sample_site[:] = 0.0 if packet.site_effort is None else packet.site_effort
            # The temporary contact load belongs only to this integration.
            # A subsequent standalone step may reuse the same control object.
            if reaction is not None or coupled is not None:
                self._held_packet = None
            elif self._execution_mode == "cuda_graph" and not self._has_feedback and not self._motor_v:
                self._held_packet, self._held_drive = packet, drive
        clock = self._owner.read("time").reshape(-1) if self._frame is None else self._frame.clock
        if not np.array_equal(clock, end):
            raise RuntimeError("backend clock did not confirm the requested increment")
        q, v = self._coordinates(None if self._frame is None else self._frame.coordinates)
        if self._collect_fixed:
            self._fixed = self._owner.fixed_sample()
        self._reactions = None
        self._sample_time, self._backend_time = self._backend_time, end
        self._tick += 1
        self._time += dt
        if self._publisher.array_clock:
            return HostFrame(q, v, self._time, self._tick, drive_effort=drive)
        return HostFrame(q, v, tuple(self._time.tolist()), tuple(self._tick.tolist()), drive_effort=drive)

    def _solve_trial(self, packet, seconds, count):
        q, v = self._coordinates()
        end = self._backend_time
        for i in range(count):
            drive = self._apply_commands(packet, trial_last=i+1 == count, coordinates=(q, v))
            start, end = end, end + np.float32(self._dt)
            actual = self._owner.read("time", trial=True).reshape(-1)
            if np.any(end <= start) or not np.array_equal(actual, end):
                raise RuntimeError("backend clock did not confirm the requested increment")
            q, v = self._coordinates(trial=True)
        frame = HostFrame(q, v, tuple(self._time + seconds), tuple(self._tick + 1), drive_effort=drive)
        sample = _Sample(
            start, end, dict(packet.external_joint_efforts), packet.site_effort,
            self._owner.fixed_sample(trial=True) if self._collect_fixed else None,
        )
        return frame, sample

    def _accept_sample(self, frame, sample):
        self._held_packet = None
        self._fixed = sample.fixed
        self._reactions = None
        self._sample_external = sample.external
        self._sample_site[:] = 0.0 if sample.site is None else sample.site
        self._sample_time, self._backend_time = sample.start, sample.end
        self._tick[:], self._time[:] = frame.tick, frame.time_s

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

    @property
    def timestep(self):
        return self._dt

    def step(self, a: State, out: State, control: Control, contacts=None, *, dt: float | None = None) -> StepReceipt:
        return self._step(a, out, control, contacts, duration(dt, self.timestep), None)

    def step_interval(self, a, out, control, contacts=None, *, dt):
        """Hold one control packet across whole compiled steps, then publish once."""
        dt = duration(dt, self.timestep)
        return self._step(a, out, control, contacts, dt, interval_steps(self, dt))

    def _step(self, a, out, control, contacts, dt, count):
        def interval(packet, seconds):
            ticks, times = self._tick + 1, self._time + seconds
            frame = advance_fixed(self._advance, packet, self.timestep, count)
            # Native FP32 time is checked on every step. Public stamps count frames.
            self._tick[:], self._time[:] = ticks, times
            if self._publisher.array_clock:
                return replace(frame, tick=ticks, time_s=times)
            return replace(frame, tick=tuple(ticks), time_s=tuple(times))

        with self._lock:
            if self._owner is None:
                raise RuntimeError("solver is closed")
            if self._elastic_link:
                raise RuntimeError("step through the elastic coupling")
            if contacts is not None:
                raise ValueError("SolverPhyCore computes its contacts internally")
            self._prepare_sync()
            return self._publish_step(a, out, control, dt, self._advance if count is None else interval, substeps=count)

    def _publish_step(self, a, out, control, dt, advance, *, substeps=None):
        """One synchronous authorization and observation boundary, also for coupling."""
        try:
            report = self._publisher.apply(a, out, control, dt, advance,
                                           supports_external_joint_effort=True, substeps=substeps)
        finally:
            if self._publisher._needs_reset:
                self._sample_state = None
        if report.status is StepStatus.ACCEPTED:
            self._sample_state = out
        return report

    def trial_step(self, a, out, control, contacts=None, *, dt=None):
        """Stage one interval without publishing. Return an owned preview or a failure receipt.

        The trial takes the current pending actuator loads. The two buffers are
        reserved until commit or rollback. A retry must restage the drive step.
        """
        if not (isinstance(a, State) and isinstance(out, State) and isinstance(control, Control)):
            raise TypeError("expected input/output State and Control")
        if contacts is not None:
            raise ValueError("SolverPhyCore computes its contacts internally")
        dt = duration(dt, self.timestep)
        count = interval_steps(self, dt)
        with self._lock:
            if self._owner is None:
                raise RuntimeError("solver is closed")
            if self._elastic_link:
                raise RuntimeError("step through the elastic coupling")
            self._prepare_sync()
            return self._stage_trial(a, out, control, dt, count)

    def _stage_trial(self, a, out, control, dt, count):
        publisher = self._publisher
        with publisher._lock, _locked_states(a, out):
            publisher._preflight(a, out, control)
            end = tuple(t + dt for t in a.time)
            if any(not np.isfinite(e) or e <= t for e, t in zip(end, a.time, strict=True)):
                raise ValueError("dt must produce a finite positive time increment")
            with control._lock:
                packet, samples = consume_actuation(control, a, out)
            a._lease = out._lease = publisher._busy = True
            try:
                self._owner.begin_trial()
                readback, sample = self._solve_trial(packet, dt, count)
                frame, receipt = publisher._prepare_publication(readback, end, dt, samples, count)
                # Only commit issues the next stamp. An editable preview never
                # aliases the retained frame or authorizes a subsequent step.
                preview = replace(_snapshot(self._model, frame), stamps=tuple(publisher._stamps), _origin=None)
                self._trial = _Trial(a, out, readback, sample, frame, receipt)
                return preview
            except BaseException as exc:
                try:
                    self._discard()
                finally:
                    a._lease = out._lease = publisher._busy = False
                if not isinstance(exc, Exception):
                    raise
                rows = tuple(WorldProgress(s, s.tick, 0, WorldStatus.REJECTED, 0.0)
                             for s in publisher._stamps)
                return StepReceipt(rows, reason=str(exc), diagnostics={"exception": type(exc).__name__})

    def _discard(self):
        try:
            self._owner.discard_trial()
        except BaseException:
            self._publisher._needs_reset = True
            self._sample_state = None
            raise

    def _resolve_trial(self, *, accept):
        if self._trial is None:
            raise RuntimeError("no pending PhyCore trial")
        publisher = self._publisher
        with self._lock, publisher._lock:
            trial = self._trial
            if trial is None:
                raise RuntimeError("no pending PhyCore trial")
            with _locked_states(trial.source, trial.target):
                try:
                    if not accept:
                        self._discard()
                        return None
                    # A failed native commit may already have switched banks.
                    # Do not report rejection or silently retry that interval.
                    publisher._needs_reset = True
                    self._sample_state = None
                    try:
                        self._owner.commit_trial()
                        self._accept_sample(trial.readback, trial.sample)
                        publisher._accept_frame(trial.target, trial.frame)
                    except Exception as exc:
                        rows = tuple(WorldProgress(s, s.tick, None, WorldStatus.UNKNOWN, None, True)
                                     for s in publisher._stamps)
                        return StepReceipt(rows, reason=str(exc), diagnostics={"exception": type(exc).__name__})
                    publisher._needs_reset = False
                    self._sample_state = trial.target
                    return trial.receipt
                finally:
                    self._trial = None
                    trial.source._lease = trial.target._lease = publisher._busy = False

    def commit(self):
        """Publish the completed trial exactly once without another physical solve."""
        return self._resolve_trial(accept=True)

    def rollback(self):
        """Discard the pending interval. The accepted mechanical and drive states stay current."""
        self._resolve_trial(accept=False)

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
            v = self._joint_velocity_index(joint)
            sample = self._reaction_samples()[slot]
            if sample is None:
                raise ValueError("observation requires the current accepted step")
            return JointEffortObservation(joint, state.stamps[slot], float(self._sample_time[slot]),
                                          self._sample_external.get(joint, 0.), float(state.drive_effort[v]),
                                          sample[0][v-self._model.world_v_starts[slot]], float(self._sample_site[v]))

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
        with self._lock:
            if self._elastic_link:
                raise RuntimeError("reset through the elastic coupling")
            return self._reset_sync(worlds)

    def _reset_sync(self, worlds=None):
        keys = self._model.world_keys if worlds is None else tuple(worlds)
        slots = tuple(self._model.world_slot(k) for k in keys)
        if not slots or len(set(slots)) != len(slots):
            raise ValueError("reset requires nonempty unique world keys")
        mask = np.zeros(self._nworld, bool)
        mask[list(slots)] = True

        def rebuild():
            if mask.all():
                old, self._owner = self._owner, self._new_owner()
                old.close()
                return self._initial()
            self._reaction_samples()  # Preserve the other worlds before mutating shared contact storage.
            self._owner.reset_selected(mask)
            self._held_packet = None
            if self._collect_fixed:
                self._fixed[mask] = self._initial_fixed[mask]
            self._sample_external = {k:v for k,v in self._sample_external.items() if k.world_key not in keys}
            for i in slots:
                self._reactions[i] = None
                self._sample_site[slice(*self._model.world_v_starts[i:i+2])] = 0.
            self._tick[mask] = 0
            self._time[mask] = self._backend_time[mask] = self._sample_time[mask] = self._model.initial_time
            q,v = self._coordinates()
            previous = self._publisher.snapshot()
            drive = previous.drive_effort
            initial_q, initial_v = self._model.initial_q, self._model.initial_qd
            previous_q, previous_v = previous.joint_q, previous.joint_qd
            for i, selected in enumerate(mask):
                qs = slice(*self._model.world_q_starts[i:i+2])
                vs = slice(*self._model.world_v_starts[i:i+2])
                expected_q = initial_q[qs] if selected else previous_q[qs]
                expected_v = initial_v[vs] if selected else previous_v[vs]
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
            self._prepare_sync()
            try:
                state = self._publisher.reset(rebuild, worlds=keys)
            finally:
                if self._publisher._needs_reset:
                    self._sample_state = None
            self._sample_state = state
            return state

    def close(self):
        with self._lock:
            if self._coupled or self._elastic_link:
                raise RuntimeError("close the coupling before its rigid solver")
            if self._owner is not None:
                try:
                    if self._trial is not None:
                        self.rollback()
                finally:
                    self._owner.close()
                    self._owner = None
                    self._frame = None
                    self._sample_state = None

    def __enter__(self):
        with self._lock:
            if self._owner is None:
                raise RuntimeError("solver is closed")
            return self

    def __exit__(self, *_):
        self.close()
