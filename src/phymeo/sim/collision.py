"""Frozen rigid-scene collision queries on HOST, with explicit motion and ownership."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations, product
from threading import RLock
from types import MappingProxyType

import numpy as np

from ..constraints.collision_shapes import (
    MAX_SHAPES,
    CollisionKey,
    CollisionModel,
    CollisionMotion,
    CollisionPolicy,
    CollisionShape,
    RigidTurn,
)
from ..core.validation import finite_real
from ..dynamics.rotation import quaternion_matrix
from ..geometry.compact_contacts import CompactWorldContactWorkspace, ContactBufferLimits
from ._buffers import State
from ._model import Model, _vector
from ._rigid import Box, Plane, RigidBody, Sphere
from ._rigid_contact import ContactCapacityError


@dataclass(frozen=True, slots=True)
class TranslationSweep:
    """Owned world-space displacements in metres for every registered collision key.

    Values are immutable tuples, so neither source-array edits nor ndarray header
    changes can silently alter the requested motion after construction.
    """

    duration_s: float
    displacements: Mapping

    def __post_init__(self):
        h = finite_real(self.duration_s, "sweep duration")
        if h <= 0:
            raise ValueError("E_MOTION: sweep duration must be positive")
        if not isinstance(self.displacements, Mapping):
            raise TypeError("E_MOTION: sweep displacements require a CollisionKey mapping")
        if any(type(key) is not CollisionKey for key in self.displacements):
            raise TypeError("E_MOTION: sweep displacement keys require CollisionKey")
        values = {
            key: tuple(float(x) for x in _vector(value, 3, "sweep displacement"))
            for key, value in self.displacements.items()
        }
        object.__setattr__(self, "duration_s", h)
        object.__setattr__(self, "displacements", MappingProxyType(values))


@dataclass(frozen=True, slots=True)
class CollisionReport:
    """Geometry or prediction for one attempted query. Time intervals are in seconds."""

    status: str
    phase: str
    model_id: str
    worlds: tuple
    stamps: tuple
    intervals: tuple
    buffers: tuple
    required_contacts: int | None
    overflow: tuple


class Contacts:
    """Reusable output owned by one pipeline. Failed queries clear the preceding result."""

    __slots__ = ("_pipe", "_report", "_packet", "_solver")

    def __init__(self, pipe):
        self._pipe = pipe
        self._clear()

    def _clear(self):
        self._report = self._packet = self._solver = None

    @property
    def report(self):
        return self._report

    @property
    def valid(self):
        return (
            not self._pipe._closed
            and self._report is not None
            and self._report.status == "ok"
            and (self._solver is None or self._solver._issued is self._packet)
        )

    @property
    def rows(self):
        if not self.valid:
            return ()
        if self._packet is not None:
            return self._packet.contacts
        return tuple(row for buffer in self.report.buffers for row in buffer.contacts)


def _rotation(q):
    return quaternion_matrix(np.asarray(q)[None])[0]


def _key(source):
    return CollisionKey(source.asset.world, source.asset.index, source.local_index)


def _shape(row, shape, key):
    geom = shape.geometry
    if isinstance(geom, Plane):
        if not row.record.asset.fixed:
            raise ValueError("E_CAPABILITY: a collision plane must have a fixed pose")
        normal = _rotation(row.base_orientation) @ _rotation(shape.orientation) @ geom.normal
        spec = CollisionShape(key, "plane", (0,), normal=tuple(normal))
        points = np.zeros((1, 3))
    elif isinstance(geom, Sphere):
        spec = CollisionShape(key, "sphere", (0,), radius=geom.radius)
        points = np.zeros((1, 3))
    elif isinstance(geom, Box):
        points = np.array(list(product((-0.5, 0.5), repeat=3))) * geom.size
        spec = CollisionShape(key, "hull", tuple(range(8)))
    else:
        raise ValueError("E_CAPABILITY: unsupported collision shape")
    return spec, points @ _rotation(shape.orientation).T + shape.position


class CollisionPipeline:
    """Query the external rigid pairs declared on a frozen model.

    collide() evaluates current geometry or an explicit translation sweep. predict()
    uses a rigid solver's own free endpoint and issues the single-use response input.
    Both queries are force-free. A geometry report can also describe an initial State
    which has not yet been stamped by a runtime.
    """

    def __init__(self, model, *, policy=None, limits=None, mode="discrete"):
        if not isinstance(model, Model) or model.device != "cpu":
            raise ValueError("E_CAPABILITY: expected a frozen CPU scene")
        if mode not in ("discrete", "sweep"):
            raise ValueError("E_MOTION: choose discrete or sweep")
        self._policy = CollisionPolicy() if policy is None else policy
        self._limits = ContactBufferLimits() if limits is None else limits
        if not isinstance(self._policy, CollisionPolicy) or not isinstance(
            self._limits, ContactBufferLimits
        ):
            raise TypeError("expected CollisionPolicy and ContactBufferLimits")
        self._model, self._mode = model, mode
        self._lock, self._closed = RLock(), False
        self._sites = {}
        shapes = {world: [] for world in model.world_keys}
        for row in model.instances:
            if not isinstance(row.record.asset, RigidBody):
                raise ValueError("E_CAPABILITY: scene collision adapter requires rigid assets")
            colliders = (s for s in row.record.asset.shapes if s.collision)
            for i, shape in enumerate(colliders):
                if len(self._sites) >= MAX_SHAPES:
                    raise ValueError("scene exceeds collision shape capacity")
                key = CollisionKey(row.handle.world, row.handle.index, i)
                spec, local = _shape(row, shape, key)
                shapes[key.world].append(spec)
                self._sites[key] = row, local
        enabled = {
            frozenset((_key(p.first), _key(p.second)))
            for p in model.rigid_pairs
            if not p.excluded and p.mode == "external"
        }
        worlds = []
        for world, group in shapes.items():
            excluded = tuple(
                (a.key, b.key)
                for a, b in combinations(group, 2)
                if frozenset((a.key, b.key)) not in enabled
            )
            worlds.append((world, CollisionModel(tuple(group), excluded)))
        self._workspace = CompactWorldContactWorkspace(worlds, "host")

    @property
    def keys(self):
        return tuple(self._sites)

    def contacts(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("collision pipeline is closed")
            return Contacts(self)

    @staticmethod
    def _output_lock(out):
        if type(out) is not Contacts:
            raise TypeError("collision query requires a Contacts output")
        return out._pipe._lock

    def _begin(self, state, out):
        out._clear()
        if out._pipe is not self:
            raise ValueError("E_WORKSPACE: output belongs to a different collision pipeline")
        if self._closed:
            raise RuntimeError("collision pipeline is closed")
        if not isinstance(state, State) or state._model is not self._model:
            raise ValueError("E_MODEL: collision query requires this frozen model's state")

    def _paths(self, state, motion):
        if self._mode == "sweep":
            if (
                not isinstance(motion, TranslationSweep)
                or motion.displacements.keys() != self._sites.keys()
            ):
                raise ValueError(
                    "E_MOTION: a sweep requires explicit paths for all registered shapes"
                )
        elif motion is not None:
            raise ValueError("E_MOTION: discrete query does not accept a sweep")
        paths = {world: {} for world in self._model.world_keys}
        displacements = {}
        for key, (row, local) in self._sites.items():
            if row.record.asset.fixed:
                pos, rot = row.base_position, row.base_orientation
            else:
                q = state.joint_q[self._model.q_slice(row.handle)]
                pos, rot = q[:3], q[3:]
            start = local @ _rotation(rot).T + pos
            end = turn = None
            if motion is not None:
                delta = motion.displacements[key]
                if row.record.asset.fixed and np.any(delta):
                    raise ValueError("E_MOTION: fixed collider cannot translate")
                prior = displacements.setdefault(row.handle, delta)
                if not np.array_equal(prior, delta):
                    raise ValueError(
                        "E_MOTION: colliders on one rigid body require one translation"
                    )
                if len(start) > 1 and np.any(delta):
                    # Adding delta to each vertex in FP64 can encode a non-rigid path.
                    turn = RigidTurn((0., 0., 0.), tuple(delta), (0., 0., 1.), 0.)
                else:
                    end = start + delta
            paths[key.world][key] = CollisionMotion(start, end, turn)
        return paths

    def collide(self, state, out, *, motion=None):
        with self._output_lock(out):
            self._begin(state, out)
            with state._lock:
                if state._lease:
                    raise RuntimeError("cannot query an in-flight state")
                paths = self._paths(state, motion)
                duration = 0.0 if motion is None else motion.duration_s
                intervals = tuple((t, t + duration) for t in state.time)
                if any(not np.isfinite(b) or (duration and b <= a) for a, b in intervals):
                    raise ValueError("E_MOTION: sweep interval is not representable")
                stamps = state.stamps
            worlds = self._model.world_keys
            results = self._workspace.detect(
                paths,
                dict.fromkeys(worlds, self._policy),
                limits_by_world=dict.fromkeys(worlds, self._limits),
            )
            buffers = tuple(results[w] for w in worlds)
            status = next((b.status for b in buffers if b.status != "ok"), "ok")
            if status == "ok" and any(b.diagnostics for b in buffers):
                status = "unresolved"
            required = tuple(b.required_contacts for b in buffers)
            out._report = CollisionReport(
                status,
                self._mode,
                self._model.model_id,
                worlds,
                stamps,
                intervals,
                buffers,
                None if None in required else sum(required),
                tuple((w, part) for w, b in zip(worlds, buffers) for part in b.overflow),
            )
            return out.report

    def predict(self, state, out, *, solver, control, dt):
        """Issue the native rigid response owner's prediction. Pass out to solver.step()."""
        from ._rigid_runtime import RigidHostSolver

        with self._output_lock(out):
            self._begin(state, out)
            if self._mode != "discrete" or self._policy != CollisionPolicy():
                raise ValueError(
                    "E_CAPABILITY: physical prediction uses the owner's discrete contact policy"
                )
            if not isinstance(solver, RigidHostSolver) or solver.model is not self._model:
                raise ValueError("E_MODEL: prediction requires a matching rigid response owner")
            with solver._lock:
                try:
                    packet = solver.detect_contacts(
                        state, control, dt, contact_limit=self._limits.contacts
                    )
                except ContactCapacityError as exc:
                    count, overflow = exc.required, True
                else:
                    count, overflow = len(packet.contacts), False
                    out._packet, out._solver = packet, solver
                stamp = solver._publisher._stamp
                start = state.time[0]
                out._report = CollisionReport(
                    "capacity_exceeded" if overflow else "ok",
                    "solver_prediction",
                    self._model.model_id,
                    (stamp.world_key,),
                    (stamp,),
                    ((start, start + dt),),
                    (),
                    count,
                    ((stamp.world_key, "contacts"),) if overflow else (),
                )
                return out.report

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._workspace.close()

    def __enter__(self):
        if self._closed:
            raise RuntimeError("collision pipeline is closed")
        return self

    def __exit__(self, *args):
        self.close()
