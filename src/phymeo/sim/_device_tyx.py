"""Explicit FP32 resident-TYX binding, separate from the FP64 HOST state API.

Only one fixed scalar articulation, no contact and no joint-stop law are bound
here. The authoring Model remains FP64; frames identify the actual FP32 runtime.
No optional TYX module is imported until the existing compiler creates a backend.
"""

from dataclasses import dataclass
from threading import RLock
from uuid import uuid4

import numpy as np

from ..backends._resident_tree_world import TreeWorldCheckpoint
from ..builders.scene_compiler import ArticulationWorld, SceneDeclaration, compile_scene
from ..core.validation import finite_real
from ..training.resident_stepper import PhysicsStepFailure
from ._host_common import prepare_host
from ._publication import KnownRejection


def _native_bytes(value, count, label):
    # The original checkpoint expands FP32 cells into Python float tuples.
    source = np.asarray(value, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        native = source.astype(np.float32)
    if (source.shape != (count,) or not np.isfinite(native).all()
            or not np.array_equal(source, native.astype(np.float64))):
        raise ValueError(f"{label} must contain complete, finite, native FP32 values")
    return native.tobytes()


def _native_frame_bytes(raw, nq, nv):
    """Validate/pack equal-width checkpoint fields together, without dropping gates.

    Fixed scalar trees have nq == nv. One FP64 construction, FP32 round trip,
    finite/exactness reduction and bytes packing replaces four identical small
    operations. Invalid/ragged data uses the original per-field validation to
    preserve its exception type, first failing field and message. This is only a
    HOST serialization optimization; the complete original snapshot is retained.
    """
    values = (raw.position, raw.velocity, raw.applied_effort, raw.generalized_applied)
    if nq == nv:
        try:
            source = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            pass
        else:
            if source.shape == (4, nq):
                with np.errstate(over="ignore", invalid="ignore"):
                    native = source.astype(np.float32)
                if np.isfinite(native).all() and np.array_equal(source, native.astype(np.float64)):
                    payload = native.tobytes()
                    width = nq * np.dtype(np.float32).itemsize
                    return tuple(payload[i * width:(i + 1) * width] for i in range(4))
    counts = (nq, nv, nv, nv)
    labels = ("device q", "device qd", "device drive effort", "device generalized effort")
    return tuple(_native_bytes(value, count, label)
                 for value, count, label in zip(values, counts, labels, strict=True))


@dataclass(frozen=True, slots=True)
class DeviceFrame:
    """Last confirmed readback, with independent read-only array headers per access.

    Generalized applied effort includes the motor and other applied loads in
    the original checkpoint. The free-articulation binding has no contacts.
    time_s accumulates effective FP32 dt in the compiler's FP64 clock.
    """

    runtime_id: str
    model_id: str
    world: int
    generation: int
    tick: int
    time_s: float
    requested_dt_s: float | None
    effective_dt_s: float | None
    _q: bytes
    _qd: bytes
    _drive_effort: bytes
    _generalized_applied: bytes

    @property
    def q(self):
        return np.frombuffer(self._q, dtype=np.float32)

    @property
    def qd(self):
        return np.frombuffer(self._qd, dtype=np.float32)

    @property
    def drive_effort(self):
        return np.frombuffer(self._drive_effort, dtype=np.float32)

    @property
    def generalized_applied(self):
        return np.frombuffer(self._generalized_applied, dtype=np.float32)

    @property
    def precision(self):
        return "float32"


class DeviceTyx:
    """Synchronous one-world device owner; every advance invokes one original step.

    Select mode explicitly: ``interpret`` executes on CPU, ``cuda`` requires CUDA.
    ``joint_limits='metadata_only'`` explicitly accepts the existing resident
    solver's lack of joint-stop forces/position-limit rejection. Import/control
    validation still checks authored limits. Fixed gains and effort caps are
    preserved, including passive/reordered drive channels and instance placement.

    Successful advance returns an owned DeviceFrame. KnownRejection proves no
    physical publication; all other failures after admission require reset.
    read_frame() returns the last confirmed frame, even after an uncertain failure;
    inspect needs_reset before interpreting it as the current physical state.
    reset rebuilds the owner and increments generation only after verified readback.
    This API deliberately does not accept sim.State or pretend to be FP64 HOST.
    """

    def __init__(self, model, *, mode, joint_limits="enforce", precision="float32",
                 contact_mode="none", precompile=False, cache_root=None):
        if mode not in ("interpret", "cuda"):
            raise ValueError("DeviceTyx mode must be interpret or cuda; no backend fallback")
        if precision != "float32":
            raise ValueError("DeviceTyx exposes native float32 dynamics, not float64")
        if joint_limits != "metadata_only":
            raise ValueError("TYX has no joint-stop law; explicitly select joint_limits='metadata_only'")
        if contact_mode != "none":
            raise ValueError("DeviceTyx currently requires contact_mode='none'")
        if precompile is not False:
            raise ValueError("DeviceTyx uses JIT/cache; an AOT/precompile artifact is not supported")
        spec = prepare_host(model, resident=True)
        if model.rigid_pairs:
            raise ValueError("DeviceTyx cannot discard declared contact pairs")
        self._model, self._spec = model, spec
        self._mode, self._cache_root = mode, cache_root
        self._lock = RLock()
        self._runtime_id = uuid4().hex
        self._generation = 0
        self._closed = self._busy = self._needs_reset = False
        self._scene = None
        self._declaration = SceneDeclaration((ArticulationWorld(
            spec.world, spec.asset, spec.initial_state, robot_body=spec.body,
            kp=spec.kp, kd=spec.kd, effort_limit=spec.effort_limit,
            initial_control=spec.command(model.control().freeze()),
        ),))
        try:
            self._scene = self._compile()
            self._confirmed = self._initial_frame(0)
        except BaseException as error:
            if self._scene is not None:
                try:
                    self._scene.close()
                except Exception as cleanup:
                    error.add_note(f"DeviceTyx initialization cleanup failed: {cleanup!r}")
            raise

    def _compile(self):
        return compile_scene(self._declaration, backend=self._mode, cache_root=self._cache_root)

    def _check(self, *, ready=False):
        if self._closed:
            raise RuntimeError("DeviceTyx is closed")
        if ready and (self._busy or self.needs_reset):
            raise RuntimeError("DeviceTyx requires reset or has an operation in flight")

    @property
    def mode(self):
        return self._mode

    @property
    def needs_reset(self):
        with self._lock:
            return self._needs_reset or self._scene is None or self._scene.needs_reset

    def _read_actual(self, generation, requested=None, effective=None):
        snapshot = self._scene.snapshot((self._spec.world,))[self._spec.world]
        raw = snapshot.raw
        if type(raw) is not TreeWorldCheckpoint or raw.world != self._spec.world:
            raise ValueError("DeviceTyx requires the original fixed-tree checkpoint")
        if (isinstance(raw.tick, (bool, np.bool_))
                or not isinstance(raw.tick, (int, np.integer)) or raw.tick < 0
                or snapshot.tick != raw.tick):
            raise ValueError("invalid device publication tick")
        time_s = finite_real(snapshot.time_s, "device time")
        if time_s < 0:
            raise ValueError("device time must be nonnegative")
        return DeviceFrame(
            self._runtime_id, self._model.model_id, self._spec.world, generation,
            int(raw.tick), time_s, requested, effective,
            *_native_frame_bytes(raw, self._model.nq, self._model.nv),
        )

    def _initial_frame(self, generation):
        frame = self._read_actual(generation)
        if frame.tick != 0 or frame.time_s != 0:
            raise ValueError("device initialization did not publish step zero")
        with np.errstate(over="ignore", invalid="ignore"):
            q, qd = self._model.initial_q.astype(np.float32), self._model.initial_qd.astype(np.float32)
        if not np.array_equal(frame.q, q) or not np.array_equal(frame.qd, qd):
            raise ValueError("device initial state differs from the explicitly rounded model")
        return frame

    def read_frame(self):
        """Read the immutable last confirmed publication without another device transfer."""
        with self._lock:
            self._check()
            return self._confirmed

    def advance(self, control_packet, dt):
        with self._lock:
            self._check(ready=True)
            command = self._spec.command(control_packet)
            if not np.array_equal(command.effort_limit, self._spec.effort_limit):
                raise ValueError("DeviceTyx does not support a per-command effort cap")
            requested = finite_real(dt, "dt")
            with np.errstate(over="ignore", invalid="ignore"):
                effective = float(np.float32(requested))
            before = self._confirmed
            end = before.time_s + effective
            if (requested <= 0 or not np.isfinite(effective) or effective <= 0
                    or not np.isfinite(end) or end <= before.time_s):
                raise ValueError("dt must produce a finite positive FP32 time increment")
            self._busy = True
            committed = False
            try:
                self._scene.set_controls({self._spec.world: command})
                accepted = self._scene.step(requested)
                if (set(accepted) != {self._spec.world}
                        or not isinstance(accepted[self._spec.world], (bool, np.bool_))):
                    raise ValueError("invalid device acceptance mask")
                if not accepted[self._spec.world]:
                    raise PhysicsStepFailure("device rejected the candidate", accepted_worlds=accepted)
                committed = True
                frame = self._read_actual(self._generation, requested, effective)
                if frame.tick != before.tick + 1 or frame.time_s != end:
                    raise ValueError("device readback did not identify exactly one physical step")
                self._confirmed = frame
                return frame
            except PhysicsStepFailure as error:
                eligible = (error.acceptance_known
                            and dict(error.accepted_worlds) == {self._spec.world: False}
                            and not self._scene.needs_reset)
                if eligible:
                    try:
                        # Requested/effective dt belong to the confirmed publication,
                        # not to a rejected attempt. Held controls may have changed.
                        after = self._read_actual(self._generation, before.requested_dt_s,
                                                  before.effective_dt_s)
                        unchanged = after == before
                    except Exception:
                        unchanged = False
                    if unchanged:
                        raise KnownRejection(str(error)) from error
                self._needs_reset = True
                if committed:
                    raise PhysicsStepFailure(
                        "device committed but readback failed; reset required",
                        accepted_worlds={self._spec.world: True},
                    ) from error
                if (error.acceptance_known
                        and dict(error.accepted_worlds) != {self._spec.world: True}):
                    raise PhysicsStepFailure(
                        "device no-commit claim could not be confirmed; reset required",
                        accepted_worlds={}, acceptance_known=False,
                    ) from error
                raise
            except BaseException as error:
                self._needs_reset = True
                # A returned all-True mask establishes commit even if readback failed.
                if not isinstance(error, Exception):
                    raise
                raise PhysicsStepFailure(
                    "device publication failed; reset required",
                    accepted_worlds={self._spec.world: True} if committed else {},
                    acceptance_known=committed,
                ) from error
            finally:
                self._busy = False

    def reset(self):
        """Rebuild from the frozen model, restore default controls and verify step zero."""
        with self._lock:
            self._check()
            if self._busy:
                raise RuntimeError("cannot reset an in-flight DeviceTyx operation")
            self._busy = self._needs_reset = True
            try:
                if self._scene is not None:
                    self._scene.close()
                    self._scene = None
                self._scene = self._compile()
                frame = self._initial_frame(self._generation + 1)
                self._confirmed = frame
                self._generation += 1
                self._needs_reset = False
                return frame
            finally:
                self._busy = False

    def stats(self):
        """Original instrumented counters, not total driver VRAM or kernel timings."""
        with self._lock:
            self._check()
            return {
                "mode": self._mode, "precision": "float32", "joint_limits": "metadata_only",
                "contact_mode": "none", "compilation": "jit", "needs_reset": self.needs_reset,
                "generation": self._generation,
                "compiled_scene": None if self._scene is None else dict(self._scene.stats()),
            }

    def close(self):
        with self._lock:
            if self._busy:
                raise RuntimeError("cannot close an in-flight DeviceTyx operation")
            self._closed = True
            if self._scene is not None:
                self._scene.close()

    def __enter__(self):
        with self._lock:
            self._check()
            return self

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except Exception as cleanup:
            if error is None:
                raise
            error.add_note(f"DeviceTyx cleanup failed: {cleanup!r}")
        return False
