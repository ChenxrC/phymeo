"""Public Model/Control binding with a single actual MuJoCo-TYX candidate step.

The controller is the existing HOST bounded implicit PD law. Dynamics execute
in TYX FP32. Public State arrays are FP64 carriers of those FP32 results, not
FP64 device physics. The public clock sums requested timesteps; the native
compensated FP32 clock and effective timestep remain separately observable.
"""

from copy import deepcopy
from dataclasses import replace
from threading import RLock

import numpy as np

from ..actuation.controllers.bounded_pd import solve_bounded_pd
from ..backends.mujoco_runtime import MuJoCoControl, MuJoCoInitialState, MuJoCoRuntime
from ..core.capabilities import Capabilities
from ..core.robot import RobotState
from ..core.validation import finite_real
from ..dynamics.robot_dynamics import robot_dynamics_terms
from ..training.resident_stepper import PhysicsStepFailure
from ._interval import duration, interval_steps
from ._model import Model
from ._mujoco_model import bind_model
from ._publication import FramePublisher, HostFrame, KnownRejection, advance_fixed


def _native_effort(effort, cap):
    """Round held effort to FP32, toward zero if nearest rounding crosses its cap."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        native = np.asarray(effort, dtype=np.float32)
    if not np.isfinite(native).all():
        raise ValueError("E_CONTROL_PRECISION: bounded effort is outside finite FP32")
    if np.any((native != 0) & (np.abs(native) < np.finfo(np.float32).tiny)):
        raise ValueError("E_CONTROL_PRECISION: TYX does not admit subnormal held effort")
    outside = np.abs(native.astype(np.float64)) > cap
    native[outside] = np.nextafter(native[outside], np.float32(0))
    if np.any(np.abs(native.astype(np.float64)) > cap):
        raise ValueError("E_CONTROL_PRECISION: effort cannot respect the requested cap")
    return native.astype(np.float64)


class _ModelMuJoCo:
    def __init__(self, binding, *, mode, cache_root=None):
        self.binding, self.mode = binding, mode
        self.spec = binding.spec
        self._qmap = np.asarray(binding.qpos_indices, dtype=np.int64)
        self._vmap = np.asarray(binding.dof_indices, dtype=np.int64)
        self._amap = np.asarray(binding.drive_actuator_indices, dtype=np.int64)
        self._drives = np.asarray(self.spec.row.record.drive_v_indices, dtype=np.int64)
        n = self.spec.model.nq
        q, v = np.empty(n), np.empty(n)
        q[self._qmap], v[self._vmap] = self.spec.row.q, self.spec.row.qd
        self._runtime = None
        self._closed = self._failed = False
        self._public_time = self._native_time = 0.0
        self._tick = self._attempts = 0
        self._last = None
        try:
            self._runtime = MuJoCoRuntime(
                binding.compilation,
                mode=mode,
                implementation="tyx",
                world_keys=(self.spec.world,),
                initial_states={self.spec.world: MuJoCoInitialState(q, v)},
                cache_root=cache_root,
            )
            capabilities = self._runtime.capabilities
            if (capabilities["backend"] != f"mujoco-tyx-{mode}"
                    or capabilities["implementation"] != "tyx"
                    or capabilities["mode"] != mode
                    or capabilities["possible_contact_pairs"] != 0):
                raise ValueError("E_BACKEND: actual TYX backend or no-pair capability differs")
            self._actual_backend = capabilities["backend"]
            self._native_domain = capabilities["domain"]
            if self._runtime.actuator_names != binding.actor_names:
                raise ValueError("E_MUJOCO_MAPPING: runtime actuator order changed")
            raw = self._runtime.integration_snapshot((self.spec.world,))[self.spec.world]
            if raw.tick != 0 or raw.time != 0 or raw.last_step is not None:
                raise ValueError("native initialization must publish the untouched initial frame")
            actual_q, actual_v = np.asarray(raw.q)[self._qmap], np.asarray(raw.v)[self._vmap]
            if not np.array_equal(actual_q, self.spec.row.q) or not np.array_equal(
                actual_v, self.spec.row.qd
            ):
                raise ValueError(
                    "E_INITIAL_PRECISION: native initial state differs from the frozen model"
                )
            self._confirmed = HostFrame(
                actual_q.copy(), actual_v.copy(), 0.0, 0, np.zeros(n), np.zeros(n)
            )
        except BaseException as error:
            if self._runtime is not None:
                try:
                    self._runtime.close()
                except Exception as cleanup:
                    error.add_note(f"MuJoCo Model binding cleanup failed: {cleanup!r}")
            raise

    def read_frame(self):
        if self._closed:
            raise RuntimeError("MuJoCo Model binding is closed")
        return self._confirmed

    def _command(self, packet):
        command = self.spec.command(packet)
        state = RobotState(self._confirmed.q, self._confirmed.qd)
        _, _, _, mass, bias = robot_dynamics_terms(self.spec.asset.model, state)
        effort = solve_bounded_pd(
            mass,
            bias,
            state.q,
            state.v,
            command.target_q,
            command.target_velocity,
            self.spec.kp,
            self.spec.kd,
            command.effort_limit,
            self.binding.effective_timestep,
            feedforward=command.feedforward,
        ).effort
        rounded = _native_effort(effort, command.effort_limit)
        ctrl = np.empty(len(self._amap), dtype=np.float64)
        ctrl[self._amap] = rounded[self._drives]
        return MuJoCoControl(ctrl), rounded

    def _candidate(self, draft, expected_effort):
        key, binding = self.spec.world, self.binding
        state, receipt = draft.data[key], draft.receipts[key]
        q = np.asarray(state.qpos, dtype=np.float64)[self._qmap].copy()
        v = np.asarray(state.qvel, dtype=np.float64)[self._vmap].copy()
        force = np.asarray(receipt.qfrc_actuator, dtype=np.float64)[self._vmap].copy()
        constraint = np.asarray(receipt.qfrc_constraint, dtype=np.float64)[self._vmap].copy()
        if (
            draft.accepted != {key: True}
            or draft.ticks[key] != self._tick + 1
            or receipt.world != key
            or receipt.tick != self._tick + 1
            or receipt.h != binding.timestep
            or receipt.input_time != self._native_time
            or receipt.output_time != state.time
            or state.time <= self._native_time
            or receipt.backend != f"mujoco-tyx-{self.mode}"
            or receipt.contact_phase != "tyx-euler-input-constraint-evaluation"
            or receipt.contacts
            or np.any(constraint)
            or not np.array_equal(np.asarray(receipt.input_q)[self._qmap], self._confirmed.q)
            or not np.array_equal(np.asarray(receipt.input_v)[self._vmap], self._confirmed.qd)
        ):
            raise ValueError("native candidate does not identify this no-contact device step")
        if (
            q.shape != self.spec.row.q.shape
            or v.shape != self.spec.row.qd.shape
            or not all(np.isfinite(x).all() for x in (q, v, force, constraint))
            or not np.isfinite(state.time)
            or not np.array_equal(force, expected_effort)
        ):
            raise ValueError("native candidate fields or mapped actuator force changed")
        lower, upper = np.asarray(self.spec.asset.lower), np.asarray(self.spec.asset.upper)
        velocity = np.array([np.inf if x is None else x for x in self.spec.asset.velocity_limit])
        if np.any(q < lower) or np.any(q > upper):
            raise KnownRejection("joint position outside the asset interval")
        if np.any(np.abs(v) > velocity):
            raise KnownRejection("joint velocity outside the asset interval")
        return HostFrame(
            q, v, self._public_time + binding.timestep, self._tick + 1, force, constraint
        )

    def advance(self, packet, dt, *, substeps=None):
        if substeps is None and dt != self.binding.timestep:
            raise KnownRejection("dt must equal the compiled source timestep")
        tick, end = self._confirmed.tick + 1, self._public_time + dt
        frame = advance_fixed(self._advance_native, packet, self.binding.timestep, substeps or 1)
        self._public_time = end
        self._confirmed = replace(frame, tick=tick, time_s=end)
        self._last.update(public_time_s=end, native_minus_public_time_s=self._native_time - end)
        return self._confirmed

    def _advance_native(self, packet, dt):
        if self._closed or self._failed:
            raise RuntimeError("MuJoCo Model binding is closed or requires reset")
        if finite_real(dt, "dt") != self.binding.timestep:
            raise KnownRejection("dt must equal the compiled source timestep")
        try:
            command, expected_effort = self._command(packet)
        except (ValueError, TypeError, FloatingPointError) as error:
            raise KnownRejection(str(error)) from error
        runtime = self._runtime
        # This is the same transaction already used by the native heterogeneous
        # coordinator. Hold its lock across prepare, domain validation and commit;
        # never run a second dynamics solver or restore a committed candidate.
        with runtime._lock:
            previous = (runtime._data, runtime._ticks, runtime._receipts, runtime._device.active)
            old_controls = runtime._controls
            draft = None
            committing = False

            def unchanged():
                return (
                    runtime._data is previous[0]
                    and runtime._ticks is previous[1]
                    and runtime._receipts is previous[2]
                    and runtime._device.active == previous[3]
                )

            def decline():
                runtime._discard_step_draft_locked(draft)
                if not unchanged():
                    raise RuntimeError("native rejection changed the accepted integration bank")
                # Controls are held native inputs, so restore the previous held
                # packet too. This does not restore or pretend to undo physics.
                runtime.set_controls(old_controls)

            try:
                runtime.set_controls({self.spec.world: command})
                self._attempts += 1
                draft = runtime._prepare_step_locked(self.binding.timestep)
                frame = self._candidate(draft, expected_effort)
                runtime._validate_step_draft_locked(draft)
                committing = True
                runtime._commit_step_draft_locked(draft)
                if (
                    runtime._data is not draft.data
                    or runtime._ticks is not draft.ticks
                    or runtime._device.active != draft.destination_bank
                ):
                    raise RuntimeError("native commit did not publish the validated candidate")
                self._native_time = float(draft.data[self.spec.world].time)
                self._tick, self._public_time = frame.tick, frame.time_s
                self._confirmed = frame
                self._last = {
                    "backend": draft.receipts[self.spec.world].backend,
                    "contact_count": len(draft.receipts[self.spec.world].contacts),
                    "native_time_s": self._native_time,
                    "public_time_s": self._public_time,
                    "native_minus_public_time_s": self._native_time - self._public_time,
                    "tick": self._tick,
                    "drive_effort": tuple(float(x) for x in frame.drive_effort),
                }
                return frame
            except KnownRejection:
                try:
                    if committing:
                        raise RuntimeError("a committed candidate cannot be reported as rejected")
                    decline()
                except BaseException:
                    self._failed = True
                    raise
                raise
            except PhysicsStepFailure as error:
                if (
                    not committing
                    and error.acceptance_known
                    and dict(error.accepted_worlds) == {self.spec.world: False}
                ):
                    try:
                        decline()
                    except BaseException:
                        self._failed = True
                        raise
                    raise KnownRejection(str(error)) from error
                self._failed = True
                raise
            except BaseException:
                self._failed = True
                runtime._discard_step_draft_locked(draft)
                raise

    @property
    def diagnostics(self):
        b = self.binding
        return {
            "backend": self._actual_backend,
            "native_domain": self._native_domain,
            "target_device": self.spec.model.device,
            "build_key": self.spec.model.build_key,
            "model_id": self.spec.model.model_id,
            "physical_fingerprint": self.spec.model.physical_fingerprint,
            "native_model_sha256": b.compilation.source.model_sha256,
            "joint_names": self.spec.asset.joint_names,
            "qpos_indices": b.qpos_indices,
            "dof_indices": b.dof_indices,
            "drive_actuator_indices": b.drive_actuator_indices,
            "actuator_names": b.actor_names,
            "physics_precision": "float32",
            "state_storage_precision": "float64",
            "contact_mode": b.contact_mode,
            "contact_scope": "zero potential pairs; at most one retained physical sphere" if b.contact_mode == "internal" else "contact response disabled",
            "possible_contact_pairs": 0,
            "native_geometry_count": len(b.geometry_evidence),
            "geometry": deepcopy(b.geometry_evidence),
            "joint_limits": "HOST position/velocity domain checked before native commit",
            "controller": "HOST solve_bounded_pd with effective device timestep; FP32 held effort",
            "requested_dt_s": b.timestep,
            "effective_dt_s": b.effective_timestep,
            "effective_minus_requested_dt_s": b.effective_timestep - b.timestep,
            "clock_semantics": "public FP64 requested-dt sum; native compensated FP32 clock",
            "attempted_steps": self._attempts,
            "last_step": None if self._last is None else dict(self._last),
            "counters": dict(self._runtime.counters),
        }

    def close(self):
        if not self._closed:
            self._closed = True
            self._runtime.close()


class SolverMuJoCo:
    """Same frozen Model and Control as HOST, through real MuJoCo-TYX dynamics.

    Explicitly bounded to one ordinary fixed-base scalar RobotAsset and the
    current TYX eight-DOF tree capacity. A CUDA-target Model selects CUDA with
    retained internal geometry, limited to zero or one sphere (no possible pair).
    A CPU-source Model retains the explicit mode + no-contact route.
    Reordered/subset D mappings are
    supported; floating/affine/folded assets and registered pairs fail closed.
    ``precision='float32'`` describes physics, while State remains a FP64 carrier.
    A fixed positive source timestep (default 1 ms) may round safely to FP32.
    Every step must request that source timestep. No AOT, CPU/Warp fallback,
    native soft-stop substitution, or general native-actuator conversion occurs.
    """

    capabilities = Capabilities(substepping=True, reset=True)

    def __init__(self, model, *, mode=None, timestep=0.001, options=None, cache_root=None):
        from .solvers import SolverOptions

        cuda_target = type(model) is Model and model.device == "cuda"
        if cuda_target:
            if mode not in (None, "cuda"):
                raise ValueError("E_DEVICE: CUDA-target Model requires actual CUDA execution")
            mode = "cuda"
        if mode not in ("interpret", "cuda"):
            raise ValueError("E_DEVICE: SolverMuJoCo supports explicit interpret/cuda only")
        contact_mode = "internal" if cuda_target else "none"
        options = SolverOptions(precision="float32", contact_mode=contact_mode) if options is None else options
        if type(options) is not SolverOptions:
            raise TypeError("options must be SolverOptions")
        if options.precision != "float32" or options.contact_mode != contact_mode or options.require_all:
            raise ValueError(
                f"E_CAPABILITY: SolverMuJoCo requires FP32, contact_mode={contact_mode}, require_all=False"
            )
        self._binding = bind_model(model, timestep=timestep, contact_mode=contact_mode)
        self._model, self._mode, self._cache_root = model, mode, cache_root
        self._lock, self._closed = RLock(), False
        self._final_diagnostics = None
        self._publisher = FramePublisher(model)
        self._backend = self._create()
        try:
            self._publisher.bind_initial(self._backend.read_frame())
        except BaseException as error:
            try:
                self._backend.close()
            except Exception as cleanup:
                error.add_note(f"MuJoCo initial publication cleanup failed: {cleanup!r}")
            raise

    def _create(self):
        return _ModelMuJoCo(self._binding, mode=self._mode, cache_root=self._cache_root)

    def _open(self):
        if self._closed:
            raise RuntimeError("solver is closed")

    @property
    def timestep(self):
        return self._binding.timestep

    def step(self, a, out, control, *, contacts=None, dt=None):
        return self._step(a, out, control, contacts, duration(dt, self.timestep), None)

    def step_interval(self, a, out, control, *, contacts=None, dt):
        """Integrate a held packet on the compiled grid with a single public frame."""
        dt = duration(dt, self.timestep)
        return self._step(a, out, control, contacts, dt, interval_steps(self, dt))

    def _step(self, a, out, control, contacts, dt, count):
        with self._lock:
            self._open()
            if contacts is not None:
                raise ValueError("E_CONTACT_MODE: this Model binding requires contacts=None")
            if count is None and dt != self._binding.timestep:
                raise ValueError("E_TIMESTEP: dt must equal the compiled source timestep")
            def interval(packet, seconds):
                return self._backend.advance(packet, seconds, substeps=count)
            return self._publisher.apply(a, out, control, dt,
                                         self._backend.advance if count is None else interval,
                                         substeps=count)

    def observe(self):
        with self._lock:
            self._open()
            return self._publisher.snapshot()

    @property
    def diagnostics(self):
        with self._lock:
            # Evidence remains readable after the original example's with block.
            # A detached copy cannot mutate the retained final report.
            return deepcopy(self._final_diagnostics) if self._closed else self._backend.diagnostics

    def reset(self):
        with self._lock:
            self._open()

            def rebuild():
                self._backend.close()
                self._backend = self._create()
                return self._backend.read_frame()

            return self._publisher.reset(rebuild)

    def close(self):
        with self._lock:
            if not self._closed:
                try:
                    self._final_diagnostics = self._backend.diagnostics
                finally:
                    self._closed = True
                    self._backend.close()

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except Exception as cleanup:
            if error is None:
                raise
            error.add_note(f"MuJoCo close failed: {cleanup!r}")
        return False
