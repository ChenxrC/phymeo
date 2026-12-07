"""Editable single-world declarations for fixed-base robot models."""

from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock

import numpy as np

from ..builders._robot_asset import RobotAsset
from ..builders.floating_urdf import FloatingRobotAsset
from ._format_importers import read_floating_urdf, read_mjcf, read_usd
from ._importers import read_urdf
from ._model import (
    AssetHandle,
    AssetRecord,
    BuilderIdentity,
    Model,
    ModelInstance,
    SourceHandle,
    _drive_ranges,
    _integer,
    _name,
    _orientation,
    _vector,
)


def _gain(value, count, label):
    raw = np.asarray(value)
    if raw.ndim == 0:
        scalar = _vector([value], 1, label)[0]
        if scalar < 0:
            raise ValueError(f"{label} must be nonnegative")
        return np.full(count, scalar)
    return _vector(value, count, label)


def _initial_values(record, q, qd):
    asset = object.__getattribute__(record, "asset")
    floating = isinstance(asset, FloatingRobotAsset)
    q_start, v_start = (7, 6) if floating else (0, 0)
    if q is None:
        if record.nq != record.nv and not floating:
            raise ValueError("provide initial_q for an asset with a non-scalar joint layout")
        q = np.zeros(record.nq)
        if floating:
            q[6] = 1
        if isinstance(asset, (RobotAsset, FloatingRobotAsset)):
            for i, (lo, hi) in enumerate(zip(asset.lower, asset.upper), q_start):
                if lo is not None and lo > 0:
                    q[i] = lo
                elif hi is not None and hi < 0:
                    q[i] = hi
    q = _vector(q, record.nq, "q")
    qd = _vector(np.zeros(record.nv) if qd is None else qd, record.nv, "qd")
    if floating:
        q = np.r_[q[:3], _orientation(q[3:7], "floating root orientation"), q[7:]]
    if isinstance(asset, (RobotAsset, FloatingRobotAsset)):
        for i, (lo, hi, speed) in enumerate(zip(asset.lower, asset.upper, asset.velocity_limit)):
            if (lo is not None and q[q_start+i] < lo) or (hi is not None and q[q_start+i] > hi):
                raise ValueError(f"initial position outside joint limits at index {i}")
            if speed is not None and abs(qd[v_start+i]) > speed:
                raise ValueError(f"initial velocity outside joint limits at index {i}")
    return q, qd


def _choose_drives(record, joints):
    if joints is None:
        return record
    if isinstance(joints, (str, bytes, set, frozenset, dict)):
        raise TypeError("actuated_joints requires an ordered sequence of joint names")
    names = tuple(_name(name, "actuated joint") for name in joints)
    if len(names) != len(set(names)):
        raise ValueError("duplicate actuated joint")
    lookup = record.name_to_index["joint"]
    for name in names:
        if name not in lookup:
            raise ValueError(f"unknown active joint {name!r}")
    indices = tuple(lookup[name] for name in names)
    q_indices = tuple(record.drive_q_indices[i] for i in indices)
    v_indices = tuple(record.drive_v_indices[i] for i in indices)
    if q_indices == record.drive_q_indices and v_indices == record.drive_v_indices:
        return record
    return replace(record, drive_q_indices=q_indices, drive_v_indices=v_indices)


@dataclass
class _PlacedInstance:
    row: ModelInstance
    authored_orientation: tuple

    def edit(self, **changes):
        # Reuse the original pose. Re-normalizing the previous FP64 result can
        # change its last bit and invalidate the build key on an unrelated edit.
        self.row = replace(self.row, base_orientation=self.authored_orientation, **changes)


class ModelBuilder:
    """Author a single SI, Z-up world. Each finalize call freezes a new model."""

    def __init__(self, *, world_key=0, gravity=(0.0, 0.0, -9.81)):
        self._world = _integer(world_key, "world key")
        self._gravity = tuple(_vector(gravity, 3, "gravity"))
        self._identity = BuilderIdentity()
        self._rows = {}
        self._names = set()
        self._asset_cache = {}
        self._pairs = ()
        self._coupled_pairs = ()
        self._lock = RLock()

    @property
    def world_key(self):
        return self._world

    @property
    def gravity(self):
        return self._gravity

    def add_urdf(
        self,
        path,
        *,
        name=None,
        world=None,
        fixed_base=True,
        options=None,
        base_position=(0, 0, 0),
        base_orientation=(0, 0, 0, 1),
        actuated_joints=None,
    ):
        """Import one fixed-base URDF. By default all active joints get drive channels."""
        if type(fixed_base) is not bool:
            raise TypeError("fixed_base requires a boolean")
        if not fixed_base:
            raise ValueError("E_BASE: this importer supports fixed_base=True")
        return self._import(read_urdf, path, name=name, world=world, options=options,
                            base_position=base_position, base_orientation=base_orientation,
                            actuated_joints=actuated_joints)

    def _import(self, reader, path, *, options=None, actuated_joints=None, **placement):
        with self._lock:
            record = reader(path, gravity=self.gravity, options=options, _cache=self._asset_cache)
            return self.add_asset(_choose_drives(record, actuated_joints), **placement)

    def add_mjcf(self, path, **kwargs):
        """Place a supported fixed-root MJCF articulation using the same instance options."""
        return self._import(read_mjcf, path, **kwargs)

    def add_usd(self, path, **kwargs):
        """Place a self-contained USDA articulation, converting authored units to SI."""
        return self._import(read_usd, path, **kwargs)

    def add_floating_urdf(self, path, *, name=None, world=None, options=None, actuated_joints=None,
                          initial_q=None, initial_qd=None):
        """Register a physical free root. Initial Q begins with world xyz and xyzw."""
        return self._import(read_floating_urdf, path, name=name, world=world, options=options,
                            actuated_joints=actuated_joints, initial_q=initial_q, initial_qd=initial_qd)

    def add_asset(
        self,
        record,
        *,
        name=None,
        world=None,
        base_position=(0, 0, 0),
        base_orientation=(0, 0, 0, 1),
        initial_q=None,
        initial_qd=None,
    ):
        """Place an already resolved record. Non-scalar layouts require explicit initial_q."""
        if type(record) is not AssetRecord:
            raise TypeError("add_asset requires an AssetRecord")
        if world is not None and _integer(world, "world key") != self.world_key:
            raise ValueError(f"unknown world key {world}; this builder owns world {self.world_key}")
        if record.gravity != self.gravity or (record.units, record.coordinates) != (
            "SI",
            "right-handed-z-up",
        ):
            raise ValueError("asset gravity, units and coordinates must match the builder")
        with self._lock:
            if name is None:
                stem = Path(record.source).stem or "asset"
                name = stem
                suffix = 2
                while name in self._names:
                    name = f"{stem}_{suffix}"
                    suffix += 1
            name = _name(name, "instance name")
            if name in self._names:
                raise ValueError(f"duplicate instance name {name!r} in world {self.world_key}")
            handle = AssetHandle(self._identity, self.world_key, len(self._rows), name)
            rated = _drive_ranges(record)[3]
            q, qd = _initial_values(record, initial_q, initial_qd)
            orientation = tuple(_vector(base_orientation, 4, "base_orientation"))
            row = ModelInstance(
                handle,
                record,
                q,
                qd,
                np.zeros(record.nd),
                np.zeros(record.nd),
                [0.0 if cap is None else cap for cap in rated],
                base_position=base_position,
                base_orientation=orientation,
            )
            self._rows[handle] = _PlacedInstance(row, orientation)
            self._names.add(name)
            return handle

    def _placed(self, handle):
        if type(handle) is not AssetHandle or handle not in self._rows:
            raise ValueError("expected a registered handle owned by this builder")
        return self._rows[handle]

    def add_body(self, body, *, name=None, world=None, base_position=(0, 0, 0),
                 base_orientation=(0, 0, 0, 1), linear_velocity=(0, 0, 0),
                 angular_velocity=(0, 0, 0)):
        """Register a fixed shape carrier or a dynamic body with a world-space COM velocity."""
        from ._rigid import rigid_asset_record

        record = rigid_asset_record(body, gravity=self.gravity)
        velocity = np.r_[_vector(linear_velocity, 3, "linear_velocity"),
                         _vector(angular_velocity, 3, "angular_velocity")]
        if body.fixed:
            if np.any(velocity):
                raise ValueError("fixed bodies require zero initial velocity")
            return self.add_asset(record, name=name, world=world, base_position=base_position,
                                  base_orientation=base_orientation)
        pose = np.r_[_vector(base_position, 3, "base_position"),
                     _orientation(base_orientation, "base_orientation")]
        return self.add_asset(record, name=name, world=world, initial_q=pose, initial_qd=velocity)

    def lookup(self, asset, kind, source_name):
        """Resolve a source name before freezing, for example a collider used in a pair."""
        with self._lock:
            record = self._placed(asset).row.record
            index = record.name_to_index[_name(kind, "source kind")][_name(source_name, "source name")]
            return SourceHandle(asset, kind, source_name, index)

    def add_pair(self, first, second, *, mode="internal", excluded=False, material=None):
        from ._rigid_contact import RigidPair, validate_rigid_pairs

        with self._lock:
            pair = RigidPair(first, second, mode=mode, excluded=excluded, material=material)
            self._pairs = validate_rigid_pairs(
                (p.row for p in self._rows.values()), (*self._pairs, pair)
            )
            return self._pairs[-1]

    def add_coupled_pair(self, first, second, *, material=None, excluded=False):
        """Route a whole-entity pair to a shared robot/free-body contact owner."""
        from ._coupled_specs import CoupledPair, validate_coupled_pairs

        with self._lock:
            pair = CoupledPair(first, second, material=material, excluded=excluded)
            self._coupled_pairs = validate_coupled_pairs(
                (p.row for p in self._rows.values()), (*self._coupled_pairs, pair)
            )
            return self._coupled_pairs[-1]

    def set_initial_state(self, asset, *, q, qd):
        """Replace an instance's complete Q/V initial state, including passive joints."""
        with self._lock:
            placed = self._placed(asset)
            if q is None or qd is None:
                raise ValueError("set_initial_state requires both q and qd")
            q, qd = _initial_values(placed.row.record, q, qd)
            placed.edit(q=q, qd=qd)

    def set_drive(self, asset, *, kp, kd, effort_limit):
        """Configure D drive channels. A scalar broadcasts to all of the instance's drives."""
        with self._lock:
            placed = self._placed(asset)
            record = placed.row.record
            d = record.nd
            effort = _gain(effort_limit, d, "effort_limit")
            for value, hard in zip(effort, _drive_ranges(record)[3]):
                if hard is not None and value > hard:
                    raise ValueError("configured effort_limit exceeds RobotAsset effort limit")
            placed.edit(kp=_gain(kp, d, "kp"), kd=_gain(kd, d, "kd"), effort_limit=effort)

    def finalize(self, *, device="cpu", precision="float64", precompile=None):
        """Freeze the physical declaration and layouts for the CPU FP64 authoring path."""
        if device != "cpu":
            raise ValueError("E_DEVICE: supported device is 'cpu'")
        if precision != "float64":
            raise ValueError("E_PRECISION: supported precision is 'float64'")
        if precompile is not None:
            raise ValueError("E_PRECOMPILE: solver precompilation is unavailable in this builder")
        with self._lock:
            return Model(
                self._identity,
                (self.world_key,),
                tuple(p.row for p in self._rows.values()),
                gravity=self.gravity,
                rigid_pairs=self._pairs,
                coupled_pairs=self._coupled_pairs,
            )
