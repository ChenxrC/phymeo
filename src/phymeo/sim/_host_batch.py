"""One public world through the original compiled HOST scene and its failure evidence."""

from threading import RLock

import numpy as np

from ..builders.scene_compiler import ArticulationWorld, SceneDeclaration, compile_scene
from ..core.validation import finite_real
from ..training.resident_stepper import PhysicsStepFailure
from ._host_common import frame_from_observation, prepare_host, same_frame
from ._publication import KnownRejection


class HostBatch:
    """Own a CompiledScene; the public solver rebuilds this owner for reset."""

    def __init__(self, model):
        self._spec = prepare_host(model)
        self._lock = RLock()
        self._nq, self._nv = model.nq, model.nv
        spec = self._spec
        world = ArticulationWorld(
            spec.world,
            spec.asset,
            spec.initial_state,
            robot_body=spec.body,
            kp=spec.kp,
            kd=spec.kd,
            effort_limit=spec.effort_limit,
            initial_control=spec.command(model.control().freeze()),
        )
        self._scene = compile_scene(SceneDeclaration((world,)), backend="host")

    @property
    def needs_reset(self):
        return self._scene.needs_reset

    def read_frame(self):
        with self._lock:
            spec = self._spec
            snapshot = self._scene.snapshot((spec.world,))[spec.world]
            frame = frame_from_observation(snapshot.raw, spec.world, spec.body)
            if finite_real(frame.time_s, "compiled HOST time") < 0:
                raise ValueError("compiled HOST time must be nonnegative")
            for name, size in (
                ("q", self._nq), ("qd", self._nv),
                ("drive_effort", self._nv), ("contact_effort", self._nv),
            ):
                value = getattr(frame, name)
                if (
                    value.dtype != np.float64 or value.shape != (size,)
                    or not np.isfinite(value).all()
                ):
                    raise ValueError(f"compiled HOST {name} readback must be complete finite FP64")
            if not same_frame(frame, frame):
                raise ValueError("compiled HOST readback must identify a complete finite frame")
            return frame

    def advance(self, control_packet, dt):
        with self._lock:
            command = self._spec.command(control_packet)
            dt = finite_real(dt, "dt")
            before = self.read_frame()
            end = before.time_s + dt
            if dt <= 0 or not np.isfinite(end) or end <= before.time_s:
                raise ValueError("dt must produce a finite positive time increment")
            self._scene.set_controls({self._spec.world: command})
            try:
                accepted = self._scene.step(dt)
            except PhysicsStepFailure as error:
                # A mask alone is insufficient: preserve uncertainty if readback
                # fails, changed, or the backend demands recovery.
                eligible = (
                    error.acceptance_known
                    and dict(error.accepted_worlds) == {self._spec.world: False}
                    and not self._scene.needs_reset
                )
                if eligible:
                    try:
                        unchanged = same_frame(before, self.read_frame())
                    except Exception:
                        unchanged = False
                    if unchanged:
                        reason = str(error.__cause__ if error.__cause__ is not None else error)
                        raise KnownRejection(reason) from error
                raise
            if dict(accepted) != {self._spec.world: True}:
                raise RuntimeError("compiled HOST returned no confirmed full-frame publication")
            return self.read_frame()

    def close(self):
        with self._lock:
            self._scene.close()
