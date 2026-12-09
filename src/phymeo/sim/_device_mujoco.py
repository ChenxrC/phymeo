"""Source-bound native MuJoCo coordinates through the existing real TYX runtime.

This entry does not convert a sim.Model or reinterpret Phymeo controls/materials.
CPU MuJoCo compiles XML; admitted native physics executes through TYX kernels.
"""

from dataclasses import dataclass, replace
from hashlib import sha256
from threading import RLock
from uuid import uuid4

import numpy as np

from ..backends.mujoco_runtime import (
    COORDINATE_SYSTEM,
    MuJoCoControl,
    MuJoCoInitialState,
    MuJoCoRuntime,
)
from ..builders.mujoco_compiler import MuJoCoCompilation, compile_mujoco_xml
from ..core.validation import finite_real
from ..runtime.robot_scene import _asset_snapshot
from ..training.resident_stepper import PhysicsStepFailure
from ._device_tyx import _native_bytes
from ._model import _integer
from ._publication import KnownRejection


def _mode(value):
    if value not in ("interpret", "cuda"):
        raise ValueError("DeviceMuJoCo binds interpret/cuda only; no CPU/Warp/MUSA fallback")
    return value


@dataclass(frozen=True, slots=True)
class NativeDeviceFrame:
    """Native FP32 integration state and original entry-time TYX force receipt.

    qpos may contain native WXYZ quaternions; qvel uses the compiled MuJoCo
    convention. No endpoint contact reconstruction is performed by this API.
    clock is the runtime's compensated FP32 clock, not HOST dt accumulation.
    """

    runtime_id: str
    model_sha256: str
    world: int
    generation: int
    tick: int
    time_s: float
    source_dt_s: float
    kernel_dt_s: float
    _qpos: bytes
    _qvel: bytes
    _activation: bytes
    _native: object
    coordinate_system: str = COORDINATE_SYSTEM
    precision: str = "fp32-device-integration"

    @property
    def qpos(self):
        return np.frombuffer(self._qpos, dtype=np.float32)

    @property
    def qvel(self):
        return np.frombuffer(self._qvel, dtype=np.float32)

    @property
    def activation(self):
        return np.frombuffer(self._activation, dtype=np.float32)

    @property
    def receipt(self):
        return _asset_snapshot(self._native.last_step)

    @property
    def native(self):
        return _asset_snapshot(self._native)


class DeviceMuJoCo:
    """One source-bound world; native controls and one original TYX step per call.

    The native compiler/runtime determines the admitted model, contact law and
    capacities. Unsupported semantics raise its original capability exception.
    read_frame is the last confirmed integration publication; an uncertain
    failure locks the owner until reset. No unverified state is published.
    """

    def __init__(self, compilation, *, mode, world_key=0, initial_state=None,
                 contact_capacity=64, constraint_capacity=256, cache_root=None):
        self._mode = _mode(mode)
        if type(compilation) is not MuJoCoCompilation:
            raise TypeError("DeviceMuJoCo requires MuJoCoCompilation, not sim.Model or AssetRecord")
        source = replace(compilation.source,
                         model_binary=bytes(compilation.source.model_binary),
                         archive_bytes=bytes(compilation.source.archive_bytes),
                         primary_xml=bytes(compilation.source.primary_xml))
        for payload, digest, label in (
            (source.model_binary, source.model_sha256, "compiled model"),
            (source.archive_bytes, source.archive_sha256, "source archive"),
        ):
            if sha256(payload).hexdigest() != digest:
                raise ValueError(f"MuJoCo {label} digest does not match its owned bytes")
        self._compilation = replace(compilation, source=replace(source))
        self._world = _integer(world_key, "MuJoCo world key")
        if self._world >= 2**31:
            raise ValueError("MuJoCo world key must fit nonnegative i32")
        if initial_state is not None and type(initial_state) is not MuJoCoInitialState:
            raise TypeError("initial_state must use native MuJoCoInitialState coordinates")
        self._initial = _asset_snapshot(initial_state)
        self._options = dict(contact_capacity=contact_capacity, constraint_capacity=constraint_capacity,
                             cache_root=cache_root)
        self._lock = RLock()
        self._runtime_id = uuid4().hex
        self._generation = 0
        self._closed = self._busy = self._needs_reset = False
        self._runtime = None
        try:
            self._runtime = self._create()
            self._confirmed = self._read_actual(0)
            self._na = len(self._confirmed.activation)
            if self._confirmed.tick != 0 or self._confirmed.receipt is not None:
                raise ValueError("native device initialization did not produce step zero")
            self._initial_signature = self._physical(self._confirmed)
        except BaseException as error:
            if self._runtime is not None:
                try:
                    self._runtime.close()
                except Exception as cleanup:
                    error.add_note(f"native device initialization cleanup failed: {cleanup!r}")
            raise

    @classmethod
    def from_xml(cls, xml, *, mode, assets=None, includes=None, **options):
        """Compile owned XML/VFS inputs using the original optional CPU compiler."""
        _mode(mode)
        record = compile_mujoco_xml(xml, assets=assets, includes=includes, require_asset=False)
        return cls(record, mode=mode, **options)

    def _create(self):
        return MuJoCoRuntime(
            self._compilation, mode=self._mode, implementation="tyx", world_keys=(self._world,),
            initial_states=None if self._initial is None else {self._world: self._initial},
            **self._options,
        )

    def _check(self, *, ready=False):
        if self._closed:
            raise RuntimeError("DeviceMuJoCo is closed")
        if ready and (self._busy or self._needs_reset):
            raise RuntimeError("DeviceMuJoCo requires reset or has an operation in flight")

    @property
    def needs_reset(self):
        with self._lock:
            return self._needs_reset

    @property
    def capabilities(self):
        with self._lock:
            self._check(ready=True)
            return _asset_snapshot(self._runtime.capabilities)

    @property
    def actuator_names(self):
        with self._lock:
            self._check(ready=True)
            return self._runtime.actuator_names

    @property
    def timestep(self):
        with self._lock:
            self._check(ready=True)
            return self._runtime.timestep

    def _read_actual(self, generation):
        raw = self._runtime.integration_snapshot((self._world,))[self._world]
        dimensions = self._runtime.capabilities
        if (raw.world != self._world or raw.coordinate_system != COORDINATE_SYSTEM
                or isinstance(raw.tick, (bool, np.bool_))
                or not isinstance(raw.tick, (int, np.integer)) or raw.tick < 0):
            raise ValueError("native integration snapshot has a foreign world, layout or tick")
        time = finite_real(raw.time, "native integration time")
        if time < 0:
            raise ValueError("native integration time must be nonnegative")
        dt = self._runtime.timestep
        return NativeDeviceFrame(
            self._runtime_id, self._compilation.source.model_sha256, self._world,
            generation, int(raw.tick), time, dt, float(np.float32(dt)),
            _native_bytes(raw.q, dimensions["nq"], "native qpos"),
            _native_bytes(raw.v, dimensions["nv"], "native qvel"),
            _native_bytes(raw.act, getattr(self, "_na", len(raw.act)), "native activation"), _asset_snapshot(raw),
        )

    @staticmethod
    def _physical(frame):
        return frame.tick, frame.time_s, frame._qpos, frame._qvel, frame._activation

    def read_frame(self):
        with self._lock:
            self._check()
            return self._confirmed

    def _control(self, value):
        if type(value) is not MuJoCoControl:
            raise TypeError("native device advance requires MuJoCoControl, not Phymeo PD targets")
        dims = self._runtime.capabilities
        for name, shape in (("ctrl", (dims["nu"],)), ("qfrc_applied", (dims["nv"],)),
                            ("xfrc_applied", (dims["nbody"], 6))):
            field = getattr(value, name)
            if field is None and name != "ctrl":
                continue
            if np.asarray(field).shape != shape or not np.isfinite(field).all():
                raise ValueError(f"native control {name} must have finite shape {shape}")
        return MuJoCoControl(value.ctrl, qfrc_applied=value.qfrc_applied,
                             xfrc_applied=value.xfrc_applied)

    def advance(self, control, dt=None):
        with self._lock:
            self._check(ready=True)
            packet = self._control(control)
            h = self._runtime.timestep if dt is None else finite_real(dt, "native dt")
            if h != self._runtime.timestep:
                raise ValueError("native dt must equal the original compiled timestep")
            before = self._confirmed
            self._busy = True
            committed = False
            try:
                self._runtime.set_controls({self._world: packet})
                accepted = self._runtime.step(h)
                if (set(accepted) != {self._world}
                        or not isinstance(accepted[self._world], (bool, np.bool_))):
                    raise ValueError("invalid native publication mask")
                if not accepted[self._world]:
                    raise PhysicsStepFailure("native step rejected", accepted_worlds=accepted)
                committed = True
                frame = self._read_actual(self._generation)
                receipt = frame._native.last_step
                if (frame.tick != before.tick + 1 or frame.time_s <= before.time_s
                        or receipt is None or receipt.world != self._world or receipt.tick != frame.tick
                        or receipt.input_time != before.time_s or receipt.output_time != frame.time_s
                        or receipt.h != h or receipt.backend != f"mujoco-tyx-{self._mode}"
                        or receipt.contact_phase != "tyx-euler-input-constraint-evaluation"):
                    raise ValueError("native receipt does not identify exactly this device step")
                self._confirmed = frame
                return frame
            except PhysicsStepFailure as error:
                if not committed and error.acceptance_known and dict(error.accepted_worlds) == {self._world: False}:
                    try:
                        unchanged = self._physical(self._read_actual(self._generation)) == self._physical(before)
                    except Exception:
                        unchanged = False
                    if unchanged:
                        raise KnownRejection(str(error)) from error
                self._needs_reset = True
                if committed:
                    raise PhysicsStepFailure("native physics committed but readback failed",
                                             accepted_worlds={self._world: True}) from error
                if error.acceptance_known and dict(error.accepted_worlds) != {self._world: True}:
                    raise PhysicsStepFailure("native no-commit claim could not be confirmed",
                                             accepted_worlds={}, acceptance_known=False) from error
                raise
            except BaseException as error:
                self._needs_reset = True
                if not isinstance(error, Exception):
                    raise
                raise PhysicsStepFailure("native device publication failed; reset required",
                                         accepted_worlds={self._world: True} if committed else {},
                                         acceptance_known=committed) from error
            finally:
                self._busy = False

    def reset(self):
        with self._lock:
            self._check()
            if self._busy:
                raise RuntimeError("cannot reset an in-flight native device operation")
            self._busy = self._needs_reset = True
            try:
                if self._runtime is not None:
                    self._runtime.close()
                    self._runtime = None
                self._runtime = self._create()
                frame = self._read_actual(self._generation + 1)
                if self._physical(frame) != self._initial_signature or frame.receipt is not None:
                    raise ValueError("native device reset differs from the original initial publication")
                self._confirmed = frame
                self._generation += 1
                self._needs_reset = False
                return frame
            finally:
                self._busy = False

    def stats(self):
        with self._lock:
            self._check()
            return {"mode": self._mode, "model_sha256": self._compilation.source.model_sha256,
                    "generation": self._generation, "needs_reset": self._needs_reset,
                    "counters": None if self._runtime is None else dict(self._runtime.counters)}

    def close(self):
        with self._lock:
            if self._busy:
                raise RuntimeError("cannot close an in-flight native device operation")
            self._closed = True
            if self._runtime is not None:
                self._runtime.close()

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except Exception as cleanup:
            if error is None:
                raise
            error.add_note(f"native device cleanup failed: {cleanup!r}")
        return False
