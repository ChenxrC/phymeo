"""Whole-world native execution; CPU and TYX share one compiled interaction source."""

from dataclasses import dataclass, replace
from threading import RLock
from uuid import uuid4

import numpy as np

from ..backends.mujoco_runtime import COORDINATE_SYSTEM, MuJoCoRuntime
from ..core.validation import finite_real
from ..training.resident_stepper import PhysicsStepFailure
from ..training.scene_backend import _pack, _unpack
from ._interaction_model import compile_interaction_model
from ._model import _integer
from ._receipt import CommitStamp, StepReceipt, WorldProgress, WorldStatus


@dataclass(frozen=True)
class InteractionFrame:
    """Native coordinates, not sim.State's XYZW / world-COM-velocity layout.

    CPU is FP64. TYX advances in FP32 and carries downloaded values in FP64.
    native.last_step is the entry force/contact receipt. Device native is the
    integration-only reading and does not run CPU forward to reconstruct physics.
    """

    stamp: CommitStamp
    model_id: str
    source_sha256: str
    time_s: float
    backend: str
    _native: object

    @property
    def native(self):
        return _unpack(self._native)

    @property
    def qpos(self):
        return self.native.q

    @property
    def qvel(self):
        return self.native.v


class SolverInteractionModel:
    """One complete selected logical world, one native owner, no backend fallback.

    mode is explicit cpu/interpret/cuda. Other worlds of a multiworld Model are
    not owned; world= is mandatory in that case. Controls remain full-model D.
    """

    def __init__(
        self,
        model,
        *,
        profile,
        contacts,
        mode,
        closures=(),
        world=None,
        contact_capacity=64,
        constraint_capacity=256,
    ):
        if mode not in ("cpu", "interpret", "cuda"):
            raise ValueError("interaction requires explicit cpu/interpret/cuda; no fallback")
        self.binding = compile_interaction_model(
            model,
            profile=profile,
            contacts=contacts,
            closures=closures,
            world=world,
        )
        self.model, self.mode = model, mode
        self._world = self.binding.world
        self._lock = RLock()
        self._closed = self._needs_reset = False
        self._stamp = CommitStamp(uuid4().hex, self._world, 0, 0, 0)
        self._options = (
            {}
            if mode == "cpu"
            else dict(
                contact_capacity=contact_capacity,
                constraint_capacity=constraint_capacity,
            )
        )
        self._runtime = None
        try:
            self._runtime = self._create()
            self._confirmed = self._read(self._stamp)
            if self._confirmed.native.last_step is not None or self._confirmed.time_s != 0:
                raise ValueError("interaction initialization did not publish step zero")
            self._initial = self._physical(self._confirmed)
        except BaseException:
            if self._runtime is not None:
                self._runtime.close()
            raise

    def _create(self):
        runtime = MuJoCoRuntime(
            self.binding.compilation,
            mode=self.mode,
            implementation="native" if self.mode == "cpu" else "tyx",
            world_keys=(self._world,),
            initial_states={self._world: self.binding.initial},
            **self._options,
        )
        try:
            runtime.set_controls({self._world: self.binding.control(self.model.control())})
        except BaseException:
            runtime.close()
            raise
        return runtime

    def _check(self, ready=False):
        if self._closed:
            raise RuntimeError("interaction solver is closed")
        if ready and self._needs_reset:
            raise RuntimeError("interaction publication requires full-world reset")

    @property
    def needs_reset(self):
        return self._needs_reset

    @property
    def capabilities(self):
        return dict(self._runtime.capabilities)

    def _read(self, stamp):
        reader = (
            self._runtime.snapshot if self.mode == "cpu" else self._runtime.integration_snapshot
        )
        raw = reader((self._world,))[self._world]
        if (
            _integer(raw.world, "native world") != self._world
            or _integer(raw.tick, "native tick") != stamp.tick
            or raw.coordinate_system != COORDINATE_SYSTEM
        ):
            raise ValueError("native interaction frame has wrong world/tick")
        time = finite_real(raw.time, "interaction time")
        if time < 0:
            raise ValueError("native interaction time cannot be negative")
        native = self.binding.compilation.mj_model
        for value, size in ((raw.q, native.nq), (raw.v, native.nv), (raw.act, native.na)):
            if (
                np.asarray(value).dtype != np.float64
                or np.asarray(value).shape != (size,)
                or not np.isfinite(value).all()
            ):
                raise ValueError("interaction native readback is incomplete/nonfinite")
        return InteractionFrame(
            stamp,
            self.model.model_id,
            self.binding.compilation.source.model_sha256,
            time,
            "mujoco-cpu" if self.mode == "cpu" else f"mujoco-tyx-{self.mode}",
            _pack(raw),
        )

    @staticmethod
    def _physical(frame):
        raw = frame.native
        return raw.tick, raw.time, _pack(raw.q), _pack(raw.v), _pack(raw.act), _pack(raw.last_step)

    def observe(self):
        with self._lock:
            self._check()
            return self._confirmed

    read_frame = observe

    def advance(self, control, dt=None):
        with self._lock:
            self._check(ready=True)
            packet = self.binding.control(control)
            h = self.binding.profile.timestep if dt is None else finite_real(dt, "dt")
            if h != self.binding.profile.timestep:
                raise ValueError("dt must equal the frozen native source timestep")
            before, old = self._confirmed, self._stamp
            try:
                if self._physical(self._read(old)) != self._physical(before):
                    raise RuntimeError("native entry differs from confirmed interaction frame")
                self._runtime.set_controls({self._world: packet})
                mask = self._runtime.step(h)
                if (
                    set(mask) != {self._world}
                    or any(isinstance(key, (bool, np.bool_)) for key in mask)
                    or type(mask[self._world]) not in (bool, np.bool_)
                    or not mask[self._world]
                ):
                    raise RuntimeError("native interaction publication mask is incomplete")
                stamp = replace(old, epoch=old.epoch + 1, tick=old.tick + 1)
                frame = self._read(stamp)
                receipt = frame.native.last_step
                if (
                    receipt is None
                    or receipt.world != self._world
                    or receipt.tick != stamp.tick
                    or receipt.input_time != before.time_s
                    or receipt.output_time != frame.time_s
                    or receipt.h != h
                    or receipt.backend != frame.backend
                    or frame.time_s <= before.time_s
                ):
                    raise ValueError("native receipt does not confirm this complete step")
                self._stamp, self._confirmed = stamp, frame
                progress = WorldProgress(stamp, old.tick, 1, WorldStatus.FULL_FRAME, h)
                reason = None
            except PhysicsStepFailure as error:
                unchanged = False
                if error.acceptance_known and dict(error.accepted_worlds) == {self._world: False}:
                    try:
                        unchanged = self._physical(self._read(old)) == self._physical(before)
                    except Exception:
                        pass
                self._needs_reset = not unchanged
                progress = WorldProgress(
                    old,
                    old.tick,
                    0 if unchanged else None,
                    WorldStatus.REJECTED if unchanged else WorldStatus.UNKNOWN,
                    0.0 if unchanged else None,
                    not unchanged,
                )
                reason = f"{type(error).__name__}: {error}; cause={error.__cause__!r}"
            except Exception as error:
                self._needs_reset = True
                progress = WorldProgress(old, old.tick, None, WorldStatus.UNKNOWN, None, True)
                reason = f"{type(error).__name__}: {error}"
            except BaseException:
                self._needs_reset = True
                raise
            return StepReceipt(
                (progress,),
                reason=reason,
                diagnostics={
                    "backend": self._confirmed.backend,
                    "world": self._world,
                    "source_sha256": self.binding.compilation.source.model_sha256,
                    "physics_owner": "one complete native model",
                    "contact_law": "mujoco-native-soft-constraint",
                    "integration_precision": "float64" if self.mode == "cpu" else "float32",
                    "effective_dt": h if self.mode == "cpu" else float(np.float32(h)),
                },
            )

    def reset(self):
        with self._lock:
            self._check()
            self._needs_reset = True
            self._runtime.close()
            self._runtime = self._create()
            stamp = replace(self._stamp, generation=self._stamp.generation + 1, epoch=0, tick=0)
            frame = self._read(stamp)
            if self._physical(frame) != self._initial:
                raise ValueError("interaction reset differs from frozen initial publication")
            self._stamp, self._confirmed, self._needs_reset = stamp, frame, False
            return frame

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._runtime.close()

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *_):
        self.close()
