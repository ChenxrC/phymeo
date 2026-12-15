"""Bounded CUDA-Graph entry for a tuple of frozen, independent robot Models.

This is the existing 99f6df7 fixed-tree profile, with native CUDA graph replay
of its complete physical candidate stage. It is not the MuJoCo 3.8/25cpuwhile
profile, and not a general multi-world sim.State solver. Each supplied Model
has one fixed R/P robot and keeps its own source identity and Control binding.
No contacts, joint stops, MUSA, AOT, or implicit backend fallback are provided.
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from hashlib import sha256
from struct import pack
from threading import RLock
from types import MappingProxyType
from uuid import uuid4
from weakref import WeakKeyDictionary

import numpy as np

from ..backends.tyx_world_batch import BatchStepRejected, FixedRobotTree, TyxWorldBatch
from ..core.validation import finite_real
from ..solvers.driven_robot import DrivenRobotProgram
from ..training.resident_stepper import PhysicsStepFailure
from ._buffers import Control
from ._device_tyx import DeviceFrame, _native_bytes
from ._host_common import prepare_host
from ._publication import KnownRejection


@dataclass(frozen=True)
class GraphBatchReceipt:
    """Per-world publication from one completed batch; false retains its frame."""

    accepted: Mapping
    frames: Mapping


@dataclass(frozen=True, eq=False)
class GraphBatchCheckpoint:
    """Owned HOST checkpoint; same runtime and generation, never device-resident."""

    runtime_id: str
    generation: int
    frames: Mapping
    physical: Mapping


def _checkpoint_digest(checkpoint):
    """Type-preserving content binding, including all nested physical history."""
    digest = sha256()

    def add(value):
        if is_dataclass(value) and not isinstance(value, type):
            add((type(value).__module__, type(value).__qualname__))
            for field in fields(value):
                add(field.name)
                add(getattr(value, field.name))
        elif isinstance(value, Mapping):
            digest.update(b"mapping" + pack("<Q", len(value)))
            for key, item in value.items():
                add(key)
                add(item)
        elif type(value) in (tuple, list):
            digest.update(type(value).__name__.encode() + pack("<Q", len(value)))
            for item in value:
                add(item)
        elif value is None:
            digest.update(b"none")
        elif type(value) is float:
            digest.update(b"float" + pack("<d", value))
        elif type(value) in (str, bytes, int, bool):
            data = value if type(value) is bytes else str(value).encode("utf-8")
            digest.update(type(value).__name__.encode() + pack("<Q", len(data)) + data)
        else:
            raise TypeError(f"unsupported checkpoint value: {type(value).__name__}")

    add(checkpoint)
    return digest.digest()


class _CheckpointSeals:
    """Weak identity registration: no retained snapshot or unbounded dead history."""

    def __init__(self):
        self._issued = WeakKeyDictionary()

    def issue(self, checkpoint):
        self._issued[checkpoint] = _checkpoint_digest(checkpoint)

    def verify(self, checkpoint):
        expected = self._issued.get(checkpoint)
        if expected is None:
            raise ValueError("checkpoint was not issued by this runtime; copies are not restore authority")
        if expected != _checkpoint_digest(checkpoint):
            raise ValueError("issued checkpoint content was modified")

    def clear(self):
        self._issued.clear()


class DeviceGraphBatch:
    """One real batch owner for independently frozen single-world Models.

    ``execution='graph'`` is an explicit native CUDA Graph request. ``direct``
    selects the same physical kernels for paired qualification. Both paths use
    FP32 dynamics and retain rejected worlds independently, while a device or
    readback failure requires reset. Controls are validated for all worlds
    before upload; held controls are not rewound after a numerical rejection.
    ``read_frames`` returns confirmed immutable readbacks, never candidate data.
    """

    def __init__(self, models, *, timestep, mode="cuda", execution="graph",
                 joint_limits="enforce", precision="float32", contact_mode="none",
                 precompile=False, cache_root=None):
        if mode != "cuda":
            raise ValueError("DeviceGraphBatch requires real CUDA; no fallback")
        if execution not in ("graph", "direct"):
            raise ValueError("execution must be graph or direct")
        if joint_limits != "metadata_only":
            raise ValueError("fixed-tree joint limits require explicit metadata_only")
        if precision != "float32" or contact_mode != "none" or precompile is not False:
            raise ValueError("only FP32, no-contact, JIT fixed-tree execution is supported")
        if not isinstance(models, tuple) or not models:
            raise ValueError("models must be a nonempty tuple of frozen single-world Models")
        requested = finite_real(timestep, "graph timestep")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            effective = float(np.float32(requested))
        if requested <= 0 or not np.isfinite(effective) or effective < np.finfo(np.float32).tiny:
            raise ValueError("timestep must remain normal, positive and finite in FP32")
        specs = tuple(prepare_host(model, resident=True) for model in models)
        if any(model.rigid_pairs or model.coupled_pairs for model in models):
            raise ValueError("DeviceGraphBatch cannot discard declared contact pairs")
        keys = tuple(spec.world for spec in specs)
        if len(set(keys)) != len(keys):
            raise ValueError("each frozen Model must have a distinct world key")
        self._specs = dict(zip(keys, specs, strict=True))
        self.world_keys = keys
        self._models = dict(zip(keys, models, strict=True))
        self._programs = {
            spec.world: DrivenRobotProgram(spec.asset.model, kp=spec.kp, kd=spec.kd,
                                           effort_limit=spec.effort_limit)
            for spec in specs
        }
        self._worlds = tuple(
            (spec.world, FixedRobotTree(self._programs[spec.world],
                                       self._programs[spec.world].initial_state(spec.initial_state)))
            for spec in specs
        )
        self._requested, self._effective = requested, effective
        self._execution, self._cache_root = execution, cache_root
        self._lock = RLock()
        self._runtime_id = uuid4().hex
        self._checkpoint_seals = _CheckpointSeals()
        self._generation = 0
        self._closed = self._needs_reset = False
        self._batch = None
        self._confirmed = {}
        try:
            self._open()
        except BaseException as error:
            if self._batch is not None:
                try:
                    self._batch.close()
                except Exception as cleanup:
                    error.add_note(f"graph batch initialization cleanup failed: {cleanup!r}")
            raise

    def _controls(self, controls):
        if not isinstance(controls, Mapping) or set(controls) != set(self.world_keys):
            raise ValueError("controls must cover the exact frozen world keys")
        result = {}
        for world in self.world_keys:
            value = controls[world]
            packet = value.freeze() if isinstance(value, Control) else value
            spec = self._specs[world]
            command = spec.command(packet)
            if np.any(command.target_q < np.asarray(spec.asset.lower)) or np.any(
                command.target_q > np.asarray(spec.asset.upper)
            ):
                raise ValueError("command target outside asset metadata limits")
            speed = np.asarray([np.inf if value is None else value for value in spec.asset.velocity_limit])
            if np.any(np.abs(command.target_velocity) > speed):
                raise ValueError("command target velocity outside asset metadata limits")
            if not np.array_equal(command.effort_limit, spec.effort_limit):
                raise ValueError("dynamic effort caps differ from the frozen fixed-tree model")
            result[world] = self._programs[world].inputs(
                command.target_q, command.target_velocity, feedforward=command.feedforward,
            )
        return result

    def _open(self):
        initial = self._controls({world: model.control() for world, model in self._models.items()})
        self._batch = TyxWorldBatch(self._worlds, "cuda", cache_root=self._cache_root,
                                   initial_controls=initial)
        if self._execution == "graph":
            self._batch.prepare_step_graph(self._effective)
        frames = self._read({world: 0.0 for world in self.world_keys}, initial=True)
        for world, frame in frames.items():
            model = self._models[world]
            if frame.tick != 0:
                raise ValueError("graph initialization advanced the source state")
            if not np.array_equal(frame.q, model.initial_q.astype(np.float32)) or not np.array_equal(
                frame.qd, model.initial_qd.astype(np.float32)
            ):
                raise ValueError("graph initialization differs from the declared FP32 state")
        self._confirmed = frames

    def _check(self, *, ready=False):
        if self._closed:
            raise RuntimeError("DeviceGraphBatch is closed")
        if ready and self._needs_reset:
            raise RuntimeError("DeviceGraphBatch requires reset")

    @property
    def needs_reset(self):
        return self._needs_reset

    def _read(self, times, *, initial=False):
        snapshots = self._batch.snapshot()
        result = {}
        for world, raw in snapshots.items():
            model = self._models[world]
            result[world] = DeviceFrame(
                self._runtime_id, model.model_id, world, self._generation, raw.tick, times[world],
                None if initial else self._requested, None if initial else self._effective,
                _native_bytes(raw.position, model.nq, "graph q"),
                _native_bytes(raw.velocity, model.nv, "graph qd"),
                _native_bytes(raw.applied_effort, model.nv, "graph drive effort"),
                _native_bytes(raw.generalized_applied, model.nv, "graph generalized effort"),
            )
        if set(result) != set(self.world_keys):
            raise ValueError("graph readback world layout changed")
        return result

    def read_frames(self):
        with self._lock:
            self._check()
            return MappingProxyType(dict(self._confirmed))

    def checkpoint(self):
        """Copy full original fixed-tree state/control/history with its source frame."""
        with self._lock:
            self._check(ready=True)
            physical = self._batch.snapshot()
            for world, raw in physical.items():
                frame = self._confirmed[world]
                if raw.tick != frame.tick or any(
                    _native_bytes(value, self._models[world].nv, "checkpoint state") != expected
                    for value, expected in (
                        (raw.position, frame._q), (raw.velocity, frame._qd),
                        (raw.applied_effort, frame._drive_effort),
                        (raw.generalized_applied, frame._generalized_applied),
                    )
                ):
                    self._needs_reset = True
                    raise RuntimeError("checkpoint does not match the confirmed physical frame")
            checkpoint = GraphBatchCheckpoint(self._runtime_id, self._generation, self.read_frames(),
                                              MappingProxyType(dict(physical)))
            self._checkpoint_seals.issue(checkpoint)
            return checkpoint

    def restore(self, checkpoint):
        """Restore the same owner's exact physical inputs; increment generation.

        This is an explicit HOST-transfer boundary. Existing graph handles still
        point at the same two persistent banks; no graph is recaptured.
        """
        with self._lock:
            self._check(ready=True)
            if not isinstance(checkpoint, GraphBatchCheckpoint) or (
                checkpoint.runtime_id != self._runtime_id
                or checkpoint.generation != self._generation
                or set(checkpoint.frames) != set(self.world_keys)
                or set(checkpoint.physical) != set(self.world_keys)
                or any(checkpoint.frames[w].model_id != self._models[w].model_id
                       for w in self.world_keys)
            ):
                raise ValueError("checkpoint belongs to a different runtime, generation or Model")
            # All authenticity/content checks precede the first device mutation.
            self._checkpoint_seals.verify(checkpoint)
            generation = self._generation
            try:
                self._batch.restore(checkpoint.physical)
                self._generation = generation + 1
                candidate = self._read({w: f.time_s for w, f in checkpoint.frames.items()})
                for world, frame in candidate.items():
                    old = checkpoint.frames[world]
                    if frame.tick != old.tick or any(
                        getattr(frame, field) != getattr(old, field)
                        for field in ("_q", "_qd", "_drive_effort", "_generalized_applied")
                    ):
                        raise ValueError("restored physical state differs from the checkpoint")
                    candidate[world] = replace(
                        frame, requested_dt_s=old.requested_dt_s,
                        effective_dt_s=old.effective_dt_s,
                    )
                self._confirmed = candidate
                self._checkpoint_seals.clear()
            except BaseException:
                self._generation = generation
                self._needs_reset = True
                raise
            return self.read_frames()

    def advance(self, controls, *, require_all=False):
        with self._lock:
            self._check(ready=True)
            if type(require_all) is not bool:
                raise TypeError("require_all must be bool")
            packets = self._controls(controls)
            before = self._confirmed
            if any(not np.isfinite(frame.time_s + self._effective)
                   or frame.time_s + self._effective <= frame.time_s for frame in before.values()):
                raise ValueError("graph physical clock cannot advance")
            accepted = None
            try:
                self._batch.set_controls(packets)
                accepted = self._batch.step(self._effective, require_all=require_all)
                if set(accepted) != set(self.world_keys) or any(type(v) is not bool for v in accepted.values()):
                    accepted = None
                    raise ValueError("graph returned an invalid acceptance mask")
                times = {world: frame.time_s + (self._effective if accepted[world] else 0.0)
                         for world, frame in before.items()}
                candidate = self._read(times)
                for world, frame in candidate.items():
                    previous = before[world]
                    if frame.tick != previous.tick + int(accepted[world]):
                        raise ValueError("graph world tick differs from its actual acceptance")
                    if not accepted[world]:
                        for name in ("_q", "_qd", "_drive_effort", "_generalized_applied"):
                            if getattr(frame, name) != getattr(previous, name):
                                raise ValueError("rejected graph world changed its confirmed physical frame")
                        candidate[world] = previous
                self._confirmed = candidate
                return GraphBatchReceipt(MappingProxyType(dict(accepted)), self.read_frames())
            except BatchStepRejected as error:
                try:
                    candidate = self._read({world: frame.time_s for world, frame in before.items()})
                    for world, frame in candidate.items():
                        previous = before[world]
                        if frame.tick != previous.tick or any(
                            getattr(frame, name) != getattr(previous, name)
                            for name in ("_q", "_qd", "_drive_effort", "_generalized_applied")
                        ):
                            raise ValueError("all-world rejection did not retain the physical frame")
                except Exception as verification:
                    self._needs_reset = True
                    raise PhysicsStepFailure("graph no-commit result could not be verified",
                                             accepted_worlds={}, acceptance_known=False) from verification
                raise KnownRejection(str(error)) from error
            except BaseException as error:
                self._needs_reset = True
                if not isinstance(error, Exception):
                    raise
                raise PhysicsStepFailure(
                    "graph submission or publication failed; reset required",
                    accepted_worlds={} if accepted is None else accepted,
                    acceptance_known=accepted is not None,
                ) from error

    def reset(self):
        """Rebuild both physical banks and graphs from the frozen Models."""
        with self._lock:
            self._check()
            self._needs_reset = True
            self._checkpoint_seals.clear()
            if self._batch is not None:
                self._batch.close()
            self._generation += 1
            try:
                self._open()
            except BaseException:
                self._generation -= 1
                raise
            self._needs_reset = False

    def diagnostics(self):
        with self._lock:
            self._check()
            return {
                "backend": "tyx-fixed-tree-cuda-graph" if self._execution == "graph" else "tyx-fixed-tree-cuda-direct",
                "scope": "tuple-of-independent-single-world-frozen-models;fixed-RP;no-contact;metadata-only-limits",
                "models": {world: {"model_id": model.model_id, "build_key": model.build_key}
                           for world, model in self._models.items()},
                "needs_reset": self._needs_reset,
                "requested_dt_s": self._requested,
                "effective_dt_s": self._effective,
                "batch": self._batch.stats(),
            }

    def close(self):
        with self._lock:
            self._checkpoint_seals.clear()
            if self._batch is not None:
                self._batch.close()
            self._closed = True

    def __enter__(self):
        self._check(ready=True)
        return self

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except Exception as cleanup:
            if error is None:
                raise
            error.add_note(f"graph batch cleanup failed: {cleanup!r}")
        return False
