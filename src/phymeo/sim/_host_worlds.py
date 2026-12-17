"""One public Model/runtime with selective, genuinely partitioned HOST physics."""

from dataclasses import replace
from threading import RLock
from types import MappingProxyType
from uuid import uuid4

import numpy as np

from ..builders.scene_compiler import ArticulationWorld, SceneDeclaration, compile_scene
from ..core.capabilities import Capabilities
from ..core.validation import finite_real
from ..training.scene_backend import _pack, _unpack
from ._actuation import consume_actuation
from ._buffers import Control, State, _Frame, _locked_states, _snapshot
from ._host_common import frame_from_observation, prepare_host_world
from ._model import Model, _integer
from ._receipt import CommitStamp, StepReceipt, WorldProgress, WorldStatus


class SolverHostWorlds:
    """Selective fixed-root scalar robots under one Model and one frame issuer.

    CPU FP64, one articulation per world, no extra bodies/pairs. A single legacy
    CompiledScene owns its original per-world HOST partitions. This is not a
    fused device batch and does not create per-world public Solver/Model objects.
    Known numerical rejection permits selected retry; any uncertain publication
    requires a full reset. require_all is rejected before allocating physics.

    step_worlds always returns progress in Model slot order, including
    NOT_ATTEMPTED worlds. If any world commits, out becomes the sole authorized
    next input and contains the complete mixed confirmed frame. With no commits
    (including an empty selection), the current input retains that authority.
    """

    capabilities = Capabilities(variable_dt=True, reset=True)

    execution_backend = "host-partitioned"

    def __init__(self, model, *, require_all=False):
        if type(model) is not Model:
            raise TypeError("SolverHostWorlds requires one frozen Model")
        if model.actuation.has_site_loads:
            raise ValueError("E_SITE_LOAD: selective HOST worlds cannot consume site forces")
        if type(require_all) is not bool:
            raise TypeError("require_all must be boolean")
        if require_all:
            raise NotImplementedError("HOST partitions cannot guarantee require_all publication")
        if model.rigid_pairs or model.coupled_pairs:
            raise ValueError("selective HOST scalar worlds do not support declared interaction pairs")
        specs = {key: prepare_host_world(model, key) for key in model.world_keys}
        if any(spec.row.record.nv == 0 for spec in specs.values()):
            raise ValueError("each selective HOST world needs a nonempty scalar articulation")
        self.model = model
        self.world_keys = model.world_keys
        self._specs = specs
        self._lock = RLock()
        self._closed = self._busy = self._needs_reset = False
        self._current = None
        self._native = {}
        self._last_attempted = ()
        self._unknown_dispatch = ()
        runtime = uuid4().hex
        self._stamps = tuple(CommitStamp(runtime, key, 0, 0, 0) for key in self.world_keys)
        packet = model.control().freeze()
        declaration = SceneDeclaration(tuple(
            ArticulationWorld(
                key, spec.asset, spec.initial_state,
                kp=spec.kp, kd=spec.kd, effort_limit=spec.effort_limit,
                robot_body=spec.body, initial_control=spec.command(packet),
            )
            for key, spec in specs.items()
        ))
        self._scene = compile_scene(declaration, backend="host")
        try:
            self._confirmed, self._native = self._read_initial(self._stamps)
        except BaseException:
            self._scene.close()
            raise

    def _ready(self):
        if self._closed:
            raise RuntimeError("selective HOST runtime is closed")

    def _selected(self, worlds):
        if worlds is None:
            return self.world_keys
        if isinstance(worlds, (str, bytes)):
            raise TypeError("worlds requires a sequence of integer world keys")
        keys = tuple(_integer(key, "world key") for key in worlds)
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate selected world key")
        for key in keys:
            self.model.world_slot(key)
        selected = set(keys)
        return tuple(key for key in self.world_keys if key in selected)

    def _world_frame(self, key, reading, stamp, end):
        frame = frame_from_observation(reading, key, self._specs[key].body)
        if (
            _integer(frame.tick, "physical tick") != stamp.tick
            or finite_real(frame.time_s, "physical time") != end
        ):
            raise ValueError("selected HOST readback does not confirm the expected tick and time")
        spec = self._specs[key]
        for name, size in (
            ("q", spec.row.record.nq), ("qd", spec.row.record.nv),
            ("drive_effort", spec.row.record.nv), ("contact_effort", spec.row.record.nv),
        ):
            value = np.asarray(getattr(frame, name))
            if value.dtype != np.float64 or value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError(f"selected HOST {name} readback requires complete finite FP64")
        return frame

    def _merged(self, base, updates, stamps, candidate):
        q = np.frombuffer(base.q, np.float64).copy()
        qd = np.frombuffer(base.qd, np.float64).copy()
        drive = np.frombuffer(base.drive_effort, np.float64).copy()
        contact = np.frombuffer(base.contact_effort, np.float64).copy()
        times = list(base.time)
        for key, frame in updates.items():
            slot = self.model.world_slot(key)
            qs = slice(*self.model.world_q_starts[slot:slot + 2])
            vs = slice(*self.model.world_v_starts[slot:slot + 2])
            q[qs], qd[vs] = frame.q, frame.qd
            drive[vs], contact[vs], times[slot] = frame.drive_effort, frame.contact_effort, frame.time_s
        actuation = self.model.actuation.merge(base.actuation, candidate, updates)
        return _Frame(q.tobytes(), qd.tobytes(), tuple(times), stamps,
                      drive.tobytes(), contact.tobytes(), actuation)

    def _read_initial(self, stamps):
        snapshots = self._scene.snapshot()
        frames, native = {}, {}
        for key, stamp in zip(self.world_keys, stamps, strict=True):
            reading = snapshots[key].raw
            frame = self._world_frame(key, reading, stamp, 0.0)
            row = self._specs[key].row
            if not np.array_equal(frame.q, row.q) or not np.array_equal(frame.qd, row.qd):
                raise ValueError("HOST reset differs from the same frozen Model's initial state")
            frames[key], native[key] = frame, _pack(reading)
        empty = np.zeros(self.model.nv, dtype=np.float64).tobytes()
        base = _Frame(
            self.model.initial_q.tobytes(), self.model.initial_qd.tobytes(),
            (0.0,) * len(stamps), stamps, empty, empty,
            self.model.actuation.initial,
        )
        return self._merged(base, frames, stamps, base.actuation), native

    def _authorize(self, state, frame):
        state._frame, state._ticket = frame, frame.stamps
        state._pristine = False
        self._current, self._confirmed, self._stamps = state, frame, frame.stamps

    def _preflight(self, a, out, control):
        self._ready()
        if self._busy or self._needs_reset:
            raise RuntimeError("selective HOST runtime requires full reset or is busy")
        if a is out or a._lease or out._lease:
            raise ValueError("step requires distinct available State buffers")
        if any(value._model is not self.model for value in (a, out, control)):
            raise ValueError("all operands must belong to this exact frozen Model")
        if self._current is None:
            if not a._pristine or a.stamps:
                raise ValueError("first input must be a fresh Model initial State")
        elif a is not self._current or a._ticket is not self._stamps:
            raise ValueError("input must be the current authorized composite frame")
        if out.stamps:
            owner = tuple((s.runtime_id, s.generation) for s in self._stamps)
            if tuple((s.runtime_id, s.generation) for s in out.stamps) != owner:
                raise ValueError("output belongs to another runtime or generation")

    @property
    def needs_reset(self):
        with self._lock:
            return self._needs_reset

    @property
    def last_attempted(self):
        with self._lock:
            return MappingProxyType({
                key: None if key in self._unknown_dispatch else key in self._last_attempted
                for key in self.world_keys
            })

    def observe(self):
        with self._lock:
            self._ready()
            return _snapshot(self.model, self._confirmed)

    def native_observation(self, world):
        """Detached last-confirmed original observation, including applied control/load history."""
        with self._lock:
            self._ready()
            self.model.world_slot(world)
            return _unpack(self._native[world])

    def step(self, a, out, control, dt):
        return self.step_worlds(a, out, control, dt, worlds=None)

    def step_worlds(self, a, out, control, dt, *, worlds=None):
        if not (isinstance(a, State) and isinstance(out, State) and isinstance(control, Control)):
            raise TypeError("expected input/output State and Control")
        dt = finite_real(dt, "dt")
        with self._lock, _locked_states(a, out):
            self._preflight(a, out, control)
            selected = self._selected(worlds)
            if dt <= 0 or any(
                not np.isfinite(self._confirmed.time[self.model.world_slot(key)] + dt)
                or self._confirmed.time[self.model.world_slot(key)] + dt
                <= self._confirmed.time[self.model.world_slot(key)]
                for key in selected
            ):
                raise ValueError("dt must advance selected clocks by a finite positive interval")
            with control._lock:
                packet, candidate = consume_actuation(control, a, out, worlds=set(selected))
            # Validate/convert every selected command before the first physical call.
            commands = {key: self._specs[key].command(packet) for key in selected}
            old_stamps = self._stamps
            progress = {
                key: WorldProgress(stamp, stamp.tick, 0, WorldStatus.NOT_ATTEMPTED, 0.0)
                for key, stamp in zip(self.world_keys, old_stamps, strict=True)
            }
            self._last_attempted = ()
            self._unknown_dispatch = ()
            if not selected:
                return StepReceipt(tuple(progress.values()), diagnostics={"backend": self.execution_backend})
            if self._current is None:
                self._authorize(a, self._confirmed)
            a._lease = out._lease = self._busy = True
            updates, native, reasons = {}, {}, {}
            stamps = list(old_stamps)

            def validate_publication(key, reading):
                slot = self.model.world_slot(key)
                old = old_stamps[slot]
                stamp = replace(old, epoch=old.epoch + 1, tick=old.tick + 1)
                self._world_frame(key, reading, stamp, self._confirmed.time[slot] + dt)
                _pack(reading)

            try:
                try:
                    results = self._scene.step_worlds(
                        dt, worlds=selected, controls=commands,
                        _expected={key: self._native[key] for key in selected},
                        _validate_publication=validate_publication,
                    )
                except Exception as error:
                    # A failure outside per-world evidence cannot be called a known rejection.
                    self._needs_reset = True
                    for key in selected:
                        stamp = old_stamps[self.model.world_slot(key)]
                        progress[key] = WorldProgress(stamp, stamp.tick, None, WorldStatus.UNKNOWN, None, True)
                    reasons["batch"] = f"{type(error).__name__}: {error}"
                    self._unknown_dispatch = selected
                    results = {}
                self._last_attempted = tuple(key for key, result in results.items() if result.entered)
                for key, result in results.items():
                    slot = self.model.world_slot(key)
                    old = old_stamps[slot]
                    if result.error is not None:
                        reasons[key] = f"{type(result.error).__name__}: {result.error}"
                    if result.before is None or _pack(result.before) != self._native[key]:
                        self._needs_reset = True
                        reasons[key] = "physical entry differs from the retained confirmed publication"
                        progress[key] = WorldProgress(old, old.tick, None, WorldStatus.UNKNOWN, None, True)
                        continue
                    if result.accepted is True:
                        stamp = replace(old, epoch=old.epoch + 1, tick=old.tick + 1)
                        try:
                            frame = self._world_frame(
                                key, result.after, stamp, self._confirmed.time[slot] + dt
                            )
                            frozen = _pack(result.after)
                        except Exception as error:
                            self._needs_reset = True
                            reasons[key] = f"{type(error).__name__}: {error}"
                            progress[key] = WorldProgress(old, old.tick, None, WorldStatus.UNKNOWN, None, True)
                            continue
                        updates[key], native[key], stamps[slot] = frame, frozen, stamp
                        progress[key] = WorldProgress(stamp, old.tick, 1, WorldStatus.FULL_FRAME, dt)
                    elif result.accepted is False:
                        progress[key] = WorldProgress(old, old.tick, 0, WorldStatus.REJECTED, 0.0)
                    else:
                        self._needs_reset = True
                        progress[key] = WorldProgress(old, old.tick, None, WorldStatus.UNKNOWN, None, True)
                self._needs_reset |= self._scene.needs_reset
                if self._needs_reset:
                    progress = {key: replace(value, reset_required=True) for key, value in progress.items()}
                if updates:
                    self._authorize(out, self._merged(self._confirmed, updates, tuple(stamps), candidate))
                    self._native.update(native)
                return StepReceipt(
                    tuple(progress.values()),
                    reason="; ".join(f"world={key}: {reason}" for key, reason in reasons.items()) or None,
                    diagnostics={
                        "backend": self.execution_backend, "attempted_worlds": self._last_attempted,
                        "unknown_dispatch_worlds": self._unknown_dispatch,
                        "selected_worlds": selected, "physical_owner": "one CompiledScene, HOST partitions",
                        "failures": reasons,
                    },
                )
            except BaseException:
                self._needs_reset = True
                raise
            finally:
                a._lease = out._lease = self._busy = False

    def reset(self, *, worlds=None):
        with self._lock:
            self._ready()
            if self._busy:
                raise RuntimeError("cannot reset during a physical step")
            if set(self._selected(worlds)) != set(self.world_keys):
                raise NotImplementedError("selective HOST public recovery requires a full-model reset")
            self._needs_reset = True
            stamps = tuple(replace(stamp, generation=stamp.generation + 1, epoch=0, tick=0) for stamp in self._stamps)
            self._scene.reset()
            frame, native = self._read_initial(stamps)
            state = self.model.state()
            self._authorize(state, frame)
            self._native, self._last_attempted, self._needs_reset = native, (), False
            self._unknown_dispatch = ()
            return state

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._scene.close()

    def __enter__(self):
        self._ready()
        return self

    def __exit__(self, *_):
        self.close()
