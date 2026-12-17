"""Bound one existing midpoint cloth/tool program to common publication authority.

The declaration seals its real program signature and complete initial domains.
Only its robot coordinates enter Model Q/V/D; particles remain a separately
owned field of the same CoupledObservation and share its CommitStamp and clock.
No independent robot or cloth step is composed into an apparent coupled result.
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from threading import RLock
from types import MappingProxyType

import numpy as np

from ..actuation.limits import limit_effort
from ..core.capabilities import Capabilities
from ..core.robot import RobotInputs
from ..core.scene import BackendContext, SceneInputs, StepSettings, fingerprint
from ..core.state import StepInputs
from ..runtime.registry import StateRegistry
from ..runtime.robot_family import robot_family
from ..solvers.compliant_cloth_contact import CompliantClothContactProgram
from ._builder import ModelBuilder
from ._coupled_robot import CoupledObservation
from ._model import AssetRecord, _integer
from ._publication import FramePublisher, HostFrame, KnownRejection
from ._receipt import StepReceipt


def _data(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, Mapping):
        return {key: _data(item) for key, item in value.items()}
    if is_dataclass(value):
        return {f.name: _data(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, (list, tuple)):
        return tuple(_data(item) for item in value)
    return value


@dataclass(frozen=True, init=False)
class ClothCoupling:
    program: object
    model: object
    robots: object
    settings: StepSettings
    identity: str
    _signature: str
    _initial: object
    _registry: object

    def __init__(self, program, initial, *, world_key=0, effort_limits, settings=None,
                 actuators=None):
        if type(program) is not CompliantClothContactProgram:
            raise TypeError("cloth coupling requires the existing CompliantClothContactProgram")
        if program.hull_tools is None or program.patches or program.robot_contact is not None or (
            program.cloth_self is not None or program.cloth_links is not None
        ):
            raise ValueError("cloth coupling admits the midpoint convex-link-tool path only")
        if program.capabilities.history != "none" or program.history_fields:
            raise ValueError("this binding requires the existing history-free midpoint program")
        if program.hull_tools.force_mode != "host":
            raise ValueError("cloth coupling requires actual HOST geometry and force operators")
        if not isinstance(effort_limits, Mapping) or set(effort_limits) != set(program.robots):
            raise ValueError("effort_limits must cover every actual robot domain")
        settings = StepSettings(substeps=1, record_substeps=True) if settings is None else settings
        if type(settings) is not StepSettings or not settings.record_substeps:
            raise ValueError("cloth coupling requires recorded substeps for physical load provenance")
        registry = StateRegistry()
        registry.register(robot_family())
        owned = registry.clone_state(program.scene, initial, BackendContext())
        signature = fingerprint(program.problem_signature())
        source = fingerprint((signature, owned, settings, dict(effort_limits)))
        gravity = tuple(program.cloth.gravity)
        b = ModelBuilder(world_key=_integer(world_key, "world key"), gravity=gravity)
        handles = {}
        for name, mechanics in sorted(program.robots.items()):
            robot = mechanics.model
            if not np.array_equal(robot.gravity, gravity):
                raise ValueError("all coupled domains require the same physical gravity")
            state = owned.domains[name]
            n = robot.dof_count
            record = AssetRecord(robot, f"programmatic/coupled/{name}", source, n, n,
                                 drive_q_indices=tuple(range(n)), drive_v_indices=tuple(range(n)),
                                 gravity=gravity, options={"coupled_source_sha256": source},
                                 names={"joint": tuple(f"joint-{i}" for i in range(n))})
            handle = b.add_asset(record, name=name, initial_q=state.q, initial_qd=state.v)
            b.set_drive(handle, kp=0., kd=0., effort_limit=effort_limits[name])
            handles[name] = handle
        # The internal builder issues the joint handles, so accept declarations by domain/index.
        if actuators is not None:
            for (domain, index), drive in actuators.items():
                joint = b.lookup(handles[domain], "joint", f"joint-{_integer(index, 'joint index')}")
                b.add_actuator(drive, joint=joint, name=f"{domain}/{joint.source_name}")
        model = b.finalize()
        if model.actuators:
            source = fingerprint((source, model.actuation.signature))
        for key, value in dict(program=program, model=model, robots=MappingProxyType(handles),
                               settings=settings, identity=source, _signature=signature,
                               _initial=owned, _registry=registry).items():
            object.__setattr__(self, key, value)

    def _check(self):
        self.program.scene.assert_unchanged()
        if fingerprint(self.program.problem_signature()) != self._signature:
            raise ValueError("coupled source changed; create a new declaration")

    def _clone(self, state):
        return self._registry.clone_state(self.program.scene, state, BackendContext())

    @property
    def initial(self):
        return self._clone(self._initial)


@dataclass(frozen=True, slots=True)
class _Checkpoint:
    declaration: str
    frame: object
    native: object
    diagnostics: object


class CoupledClothSolver:
    capabilities = Capabilities(
        variable_dt=True, substepping=True, checkpoint=True, restore=True, reset=True
    )

    def __init__(self, declaration):
        if type(declaration) is not ClothCoupling:
            raise TypeError("solver requires a sealed ClothCoupling declaration")
        declaration._check()
        self.declaration, self.model = declaration, declaration.model
        self._lock, self._closed = RLock(), False
        self._publisher = FramePublisher(self.model)
        self._native = declaration.initial
        self._diagnostics = {"substeps": (), "declaration_id": declaration.identity}
        self._checkpoint = None
        self._checkpoint_digest = None
        self._stepper = declaration.program.stepper(declaration.settings)
        try:
            self._publisher.bind_initial(self._frame(self._native, 0., 0))
        except BaseException:
            self._stepper.close()
            raise

    def _open(self):
        if self._closed:
            raise RuntimeError("coupled cloth solver is closed")
        self.declaration._check()

    def _frame(self, native, time_s, tick, *, drive=None, contact=None):
        q, v = self.model.initial_q.copy(), self.model.initial_qd.copy()
        for name, handle in self.declaration.robots.items():
            state = native.domains[name]
            q[self.model.q_slice(handle)], v[self.model.v_slice(handle)] = state.q, state.v
        return HostFrame(q, v, time_s, tick,
                         np.zeros(self.model.nv) if drive is None else drive,
                         np.zeros(self.model.nv) if contact is None else contact)

    def _inputs(self, packet, particle_force):
        program = self.declaration.program
        count = program.cloth.particle_count
        if particle_force is None:
            particle_force = np.zeros((count, 3))
        raw = np.asarray(particle_force)
        if raw.shape != (count, 3) or raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
            raise ValueError("particle_force must match the complete finite cloth node table")
        inputs = {program.cloth_domain: StepInputs(np.asarray(raw, dtype=np.float64))}
        drive = np.zeros(self.model.nv)
        for name, handle in self.declaration.robots.items():
            ds, vs = self.model.drive_slice(handle), self.model.v_slice(handle)
            # The sealed constructor declares zero PD; only actual commanded effort is applied.
            effort = limit_effort(packet.feedforward[ds], packet.effort_limit[ds])
            drive[vs] = effort
            robot_inputs = RobotInputs.zeros(len(effort))
            robot_inputs.effort[:] = effort
            inputs[name] = robot_inputs
        return SceneInputs(inputs), drive

    def step(self, state_in, state_out, control, dt, *, particle_force=None):
        with self._lock:
            self._open()
            next_state, next_diagnostics = None, None
            def advance(packet, h):
                nonlocal next_state, next_diagnostics
                try:
                    inputs, drive = self._inputs(packet, particle_force)
                except (ValueError, TypeError) as exc:
                    raise KnownRejection(str(exc)) from exc
                outcome = self._stepper.step(self._native, inputs, h)
                if not outcome.report.accepted:
                    raise KnownRejection(outcome.report.reason)
                next_state = self.declaration._clone(outcome.state)
                rows = tuple(_data(s.diagnostics) for s in outcome.report.substeps)
                contact = np.zeros(self.model.nv)
                for row in rows:
                    for name, handle in self.declaration.robots.items():
                        contact[self.model.v_slice(handle)] += row["hull_tools"]["efforts"][name] / len(rows)
                next_diagnostics = {"declaration_id": self.declaration.identity,
                                    "substeps": rows, "force_phase": "substep-midpoint",
                                    "force_time_origin_s": state_in.time[0],
                                    "substep_dt_s": h / len(rows)}
                return self._frame(next_state, state_in.time[0] + h,
                                   self._publisher._stamp.tick + 1, drive=drive, contact=contact)
            receipt = self._publisher.apply(state_in, state_out, control, dt, advance)
            if receipt.accepted == (True,):
                self._native, self._diagnostics = next_state, next_diagnostics
            return StepReceipt(receipt.progress, receipt.reason,
                               {**(receipt.diagnostics or {}), "backend": "host_common_cloth_midpoint",
                                "declaration_id": self.declaration.identity})

    def observe(self):
        with self._lock:
            self._open()
            return CoupledObservation(self._publisher.snapshot(), self.declaration._clone(self._native),
                                      _data(self._diagnostics))

    def checkpoint(self):
        with self._lock:
            self._open()
            if self._publisher._needs_reset:
                raise RuntimeError("cannot checkpoint an unknown physical outcome")
            self._checkpoint = _Checkpoint(self.declaration.identity, self._publisher.snapshot(),
                                           self.declaration._clone(self._native), _data(self._diagnostics))
            self._checkpoint_digest = fingerprint(self._checkpoint)
            return self._checkpoint

    def restore(self, checkpoint):
        with self._lock, self._publisher._lock:
            self._open()
            if checkpoint is not self._checkpoint or checkpoint is None:
                raise ValueError("checkpoint must be issued by this live coupled owner")
            if fingerprint(checkpoint) != self._checkpoint_digest:
                raise ValueError("checkpoint contents differ from the confirmed physical frame")
            if checkpoint.declaration != self.declaration.identity:
                raise ValueError("checkpoint declaration does not match")
            # Clone/validate both domains and readback before replacing any confirmed publication.
            native = self.declaration._clone(checkpoint.native)
            stamp = replace(self._publisher._stamp, generation=self._publisher._stamp.generation + 1,
                            epoch=0, tick=checkpoint.frame.stamps[0].tick)
            readback = self._frame(native, checkpoint.frame.time[0], stamp.tick,
                                   drive=checkpoint.frame.drive_effort, contact=checkpoint.frame.contact_effort)
            frame = self._publisher._read_frame(readback, stamp, checkpoint.frame.time[0])
            frame = replace(frame, actuation=checkpoint.frame.actuation or ())
            if not np.array_equal(readback.q, checkpoint.frame.joint_q) or not np.array_equal(
                readback.qd, checkpoint.frame.joint_qd
            ):
                raise ValueError("checkpoint joint and domain publications disagree")
            state = self.model.state()
            self._publisher._authorize(state, frame)
            self._publisher._stamp = stamp
            self._publisher._needs_reset = False
            self._native, self._diagnostics = native, _data(checkpoint.diagnostics)
            self._checkpoint = None
            self._checkpoint_digest = None
            return state

    def reset(self):
        with self._lock:
            self._open()
            initial = self.declaration.initial
            state = self._publisher.reset(lambda: self._frame(initial, 0., 0))
            self._native = initial
            self._diagnostics = {"substeps": (), "declaration_id": self.declaration.identity}
            self._checkpoint = None
            self._checkpoint_digest = None
            return state

    def close(self):
        with self._lock:
            if not self._closed:
                self._stepper.close()
                self._closed = True

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *_):
        self.close()
