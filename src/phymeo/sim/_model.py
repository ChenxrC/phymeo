"""Owned authoring records and independent Q/V/drive layouts; no runtime allocation."""

import posixpath
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from enum import StrEnum
from numbers import Integral
from types import MappingProxyType
from uuid import uuid4

import numpy as np

from ..actuation import Actuator
from ..actuation.actuator import _ActuatorBatch
from ..actuation.system import ActuationPlan
from ..core.scene import fingerprint
from ._particles import ParticleLayout


class JointTargetMode(StrEnum):
    """Effective target channels of the built-in scalar joint drive."""

    NONE = "none"
    POSITION = "position"
    VELOCITY = "velocity"
    POSITION_VELOCITY = "position_velocity"
    EFFORT = "effort"


def _name(value, label):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} requires a nonempty unpadded string")
    return value


def _integer(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{label} requires a nonnegative integer, not bool")
    return int(value)


def _vector(value, size, label):
    raw = np.asarray(value)
    if raw.shape != (size,) or raw.dtype.kind not in "iuf":
        raise ValueError(f"{label} requires a real vector of length {size}")
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{label} requires finite FP64 values")
    return np.frombuffer(array.tobytes(), dtype=np.float64)


def _orientation(value, label):
    """Normalize finite nonzero xyzw, choosing w positive (then first nonzero xyz)."""
    quaternion = _vector(value, 4, label)
    scale = float(np.max(np.abs(quaternion)))
    if scale == 0:
        raise ValueError(f"{label} requires a nonzero xyzw quaternion")
    normalized = quaternion / scale
    normalized /= np.sqrt(np.dot(normalized, normalized))
    for component in (normalized[3], *normalized[:3]):
        if component != 0:
            if component < 0:
                normalized = -normalized
            break
    normalized[normalized == 0] = 0.0  # One representation for signed zero in fingerprints.
    return _vector(normalized, 4, label)


def _attributes(value):
    """Include validated derived fields, not just dataclass constructor inputs."""
    attributes = {item.name: getattr(value, item.name) for item in fields(value)}
    attributes.update(getattr(value, "__dict__", {}))
    for cls in type(value).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        slots = (slots,) if isinstance(slots, str) else slots
        for name in slots:
            if name in ("__dict__", "__weakref__"):
                continue
            if name.startswith("__") and not name.endswith("__"):
                name = f"_{cls.__name__.lstrip('_')}{name}"
            if hasattr(value, name):
                attributes[name] = getattr(value, name)
    return attributes


@dataclass(frozen=True)
class _DataIdentity:
    module: str
    type_name: str
    attributes: Mapping


def _identity_data(value):
    """Adapt dataclass derived data to the existing explicit fingerprint encoder."""
    if is_dataclass(value) and not isinstance(value, type):
        return _DataIdentity(
            type(value).__module__, type(value).__qualname__, _identity_data(_attributes(value))
        )
    if isinstance(value, Mapping):
        return {key: _identity_data(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_identity_data(item) for item in value)
    return value


def _freeze(value):
    """Snapshot only explicit data accepted by the existing configuration fingerprint."""
    if isinstance(value, np.ndarray):
        fingerprint(value)  # Reject object arrays and nonfinite configuration data.
        return np.ndarray(value.shape, dtype=value.dtype, buffer=value.tobytes(order="C"))
    if isinstance(value, np.generic):
        fingerprint(value)
        return value
    if is_dataclass(value) and not isinstance(value, type):
        if not value.__dataclass_params__.frozen:
            raise TypeError("asset records require frozen dataclasses or plain data")
        result = object.__new__(type(value))
        for name, item in _attributes(value).items():
            object.__setattr__(result, name, _freeze(item))
        return result
    if isinstance(value, Mapping):
        return MappingProxyType(
            {_name(k, "configuration key"): _freeze(v) for k, v in value.items()}
        )
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    fingerprint(value)  # Opaque objects never fall back to repr/hash/object identity.
    return value


def _fresh_headers(value):
    """Expose an independent object/header tree over private immutable byte buffers."""
    if isinstance(value, np.ndarray):
        return np.ndarray(value.shape, dtype=value.dtype, buffer=value.base)
    if is_dataclass(value) and not isinstance(value, type):
        result = object.__new__(type(value))
        for name, item in _attributes(value).items():
            object.__setattr__(result, name, _fresh_headers(item))
        return result
    if isinstance(value, Mapping):
        return MappingProxyType({key: _fresh_headers(item) for key, item in value.items()})
    if isinstance(value, tuple):
        return tuple(_fresh_headers(item) for item in value)
    return value


class _HeaderIsolation:
    """Frozen ndarray contents alone do not protect shape/dtype header metadata."""

    _header_names = ()
    _headers_ready = False

    def __getattribute__(self, name):
        value = object.__getattribute__(self, name)
        if name in object.__getattribute__(self, "_header_names") and object.__getattribute__(
            self, "_headers_ready"
        ):
            return _fresh_headers(value)
        return value


def _digest(value):
    _name(value, "SHA256")
    result = value.lower()
    if len(result) != 64 or any(c not in "0123456789abcdef" for c in result):
        raise ValueError("source and dependency digests require 64 hexadecimal SHA256 digits")
    return result


def _path(value):
    value = _name(value, "resource path").replace("\\", "/")
    if "://" in value:
        raise ValueError("resource identity requires a filesystem path, not a URI")
    result = posixpath.normpath(value)
    if result in (".", "/"):
        raise ValueError("resource identity requires a file path")
    return result


def _dependencies(value):
    rows = value.items() if isinstance(value, Mapping) else value
    result = {}
    for row in rows:
        if isinstance(row, (str, bytes)) or len(row) != 2:
            raise ValueError("dependencies require (resource path, SHA256) pairs")
        path, digest = _path(row[0]), _digest(row[1])
        if path in result:
            raise ValueError(f"duplicate normalized dependency: {path}")
        result[path] = digest
    return tuple(sorted(result.items()))


@dataclass(frozen=True, eq=False)
class BuilderIdentity:
    """In-process builder authority. Reuse this object when freezing successive models."""

    token: str = field(default_factory=lambda: uuid4().hex, init=False)


@dataclass(frozen=True, eq=False)
class AssetHandle:
    """One registration, scoped by builder, external world key and instance index.

    Equal-looking reconstructed handles are not registered handles. Builders must
    issue a fresh handle for a new registration, even when reusing an asset file.
    """

    builder_id: BuilderIdentity
    world: int
    index: int
    name: str

    def __post_init__(self):
        if type(self.builder_id) is not BuilderIdentity:
            raise TypeError("handle builder_id requires BuilderIdentity")
        object.__setattr__(self, "world", _integer(self.world, "world key"))
        object.__setattr__(self, "index", _integer(self.index, "instance index"))
        _name(self.name, "instance name")


@dataclass(frozen=True, slots=True)
class SourceHandle:
    """An instance-qualified source catalog address, not a backend body/shape ID.

    ``local_index`` indexes AssetRecord.names[kind]. In particular, a root or
    folded link's catalog index is not a joint DOF or physical owner index.
    Consumers must validate ``asset`` against their model and resolve the exact
    kind/name in that instance's record before consuming an externally supplied
    address. Reconstructing these values does not register a new model object.
    """

    asset: AssetHandle
    kind: str
    source_name: str
    local_index: int

    def __post_init__(self):
        if type(self.asset) is not AssetHandle:
            raise TypeError("source address requires an AssetHandle")
        _name(self.kind, "source kind")
        _name(self.source_name, "source name")
        object.__setattr__(self, "local_index", _integer(self.local_index, "source local index"))

    @property
    def world_key(self):
        return self.asset.world


@dataclass(frozen=True, eq=False)
class AssetRecord(_HeaderIsolation):
    """Parsed physical input, provenance and coordinate maps, owned independently.

    No file is opened here. The importer supplies source/resource SHA256 values;
    this record hashes those identities together with the actual parsed data,
    gravity, units, coordinate convention, parser options and local name maps.
    Drives name independent channels, with explicit local Q and V indices.
    Frozen dataclasses may include derived data attributes; every attribute must
    belong to the same explicit data vocabulary. Opaque objects are rejected.
    Each public asset/options read preserves types but returns fresh array headers.
    """

    _header_names = ("asset", "options")

    asset: object
    source: str
    source_sha256: str
    nq: int
    nv: int
    drive_q_indices: tuple[int, ...] = ()
    drive_v_indices: tuple[int, ...] = ()
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    units: str = "SI"
    coordinates: str = "right-handed-z-up"
    options: Mapping = field(default_factory=dict)
    dependencies: tuple = ()
    names: Mapping = field(default_factory=dict)
    _urdf_friction: tuple = field(default=(), init=False, repr=False, compare=False)
    _mesh_files: tuple = field(default=(), init=False, repr=False, compare=False)
    _model_xml: bytes | None = field(default=None, init=False, repr=False, compare=False)
    _excluded_links: tuple = field(default=(), init=False, repr=False, compare=False)
    _urdf_source: bytes | None = field(default=None, init=False, repr=False, compare=False)
    identity: str = field(init=False)

    def __post_init__(self):
        for key in ("nq", "nv"):
            object.__setattr__(self, key, _integer(getattr(self, key), key))
        for key, bound in (("drive_q_indices", self.nq), ("drive_v_indices", self.nv)):
            values = tuple(_integer(i, key) for i in getattr(self, key))
            if len(set(values)) != len(values) or any(i >= bound for i in values):
                raise ValueError(f"{key} requires distinct in-range local indices")
            object.__setattr__(self, key, values)
        if len(self.drive_q_indices) != len(self.drive_v_indices):
            raise ValueError("Q and V drive maps must have the same channel count")
        if not isinstance(self.options, Mapping) or not isinstance(self.names, Mapping):
            raise TypeError("options and names require mappings")
        names = {}
        for kind, values in self.names.items():
            _name(kind, "name category")
            if isinstance(values, str):
                raise TypeError("local names require a sequence, not a string")
            values = tuple(_name(n, "local name") for n in values)
            if len(set(values)) != len(values):
                raise ValueError(f"duplicate local name in {kind}")
            names[kind] = values
        object.__setattr__(self, "asset", _freeze(self.asset))
        object.__setattr__(self, "source", _path(self.source))
        object.__setattr__(self, "source_sha256", _digest(self.source_sha256))
        object.__setattr__(self, "gravity", tuple(_vector(self.gravity, 3, "gravity")))
        _name(self.units, "units")
        _name(self.coordinates, "coordinates")
        object.__setattr__(self, "options", _freeze(self.options))
        object.__setattr__(self, "dependencies", _dependencies(self.dependencies))
        object.__setattr__(self, "names", MappingProxyType(names))
        content = {f.name: getattr(self, f.name) for f in fields(self) if f.init}
        object.__setattr__(self, "identity", fingerprint(_identity_data(content)))
        object.__setattr__(self, "_headers_ready", True)

    @property
    def nd(self):
        return len(self.drive_q_indices)

    @property
    def name_to_index(self):
        return MappingProxyType(
            {
                kind: MappingProxyType(dict(zip(names, range(len(names)))))
                for kind, names in self.names.items()
            }
        )


@dataclass(frozen=True, eq=False)
class ModelInstance(_HeaderIsolation):
    """An asset registration's initial coordinates, drives and rigid placement.

    base_position/base_orientation describe an additional world placement of the
    imported asset, in meters and xyzw. Identity placement preserves the source
    root pose. Nonzero finite quaternions are normalized with a canonical sign.
    root_pose() supplies composed root_xyz/root_xyzw metadata. It does not place
    the legacy kinematic tree; the adapter contract below also covers its existing
    world-anchored joint and fixed-site frames. Local geometry stays unchanged.
    """

    _header_names = (
        "q", "qd", "kp", "kd", "effort_limit", "base_position", "base_orientation",
    )

    handle: AssetHandle
    record: AssetRecord
    q: np.ndarray
    qd: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    effort_limit: np.ndarray
    base_position: np.ndarray = field(default=(0.0, 0.0, 0.0), kw_only=True)
    base_orientation: np.ndarray = field(default=(0.0, 0.0, 0.0, 1.0), kw_only=True)

    def __post_init__(self):
        if type(self.handle) is not AssetHandle or type(self.record) is not AssetRecord:
            raise TypeError("instance requires an AssetHandle and AssetRecord")
        sizes = dict(
            q=self.record.nq,
            qd=self.record.nv,
            kp=self.record.nd,
            kd=self.record.nd,
            effort_limit=self.record.nd,
        )
        for key, size in sizes.items():
            value = _vector(getattr(self, key), size, key)
            if key in ("kp", "kd", "effort_limit") and np.any(value < 0):
                raise ValueError(f"{key} must be nonnegative")
            object.__setattr__(self, key, value)
        object.__setattr__(self, "base_position", _vector(self.base_position, 3, "base_position"))
        object.__setattr__(
            self, "base_orientation", _orientation(self.base_orientation, "base_orientation")
        )
        object.__setattr__(self, "_headers_ready", True)

    def root_pose(self):
        """Return immutable (xyz, xyzw) for T_world_root = T_instance * T_asset_root.

        For RobotAsset (including supported subclasses), source root_xyz/root_xyzw
        supply T_asset_root. Generic assets have an identity source root. A legacy
        adapter writes the returned pose to its root fields exactly once, using
        the original record.asset. Those fields alone do not place the legacy
        RobotModel: parents==-1 joint frames and FoldedURDFAsset fixed sites
        (link_index=None) are already expressed in world coordinates. The adapter
        must apply T_instance once to those source world frames, not this composed
        root pose, which would apply the authored root again. Descendant relative
        frames, moving-site local frames and collider local vertices stay unchanged.
        This method only computes root metadata; it never edits or converts an asset.
        """
        from ..builders._robot_asset import RobotAsset

        asset = object.__getattribute__(self.record, "asset")
        if isinstance(asset, RobotAsset):
            source_position = _vector(asset.root_xyz, 3, "asset root_xyz")
            source_orientation = _orientation(asset.root_xyzw, "asset root_xyzw")
        else:
            source_position = np.zeros(3)
            source_orientation = np.array([0.0, 0.0, 0.0, 1.0])
        base = self.base_orientation
        vector, scalar = base[:3], base[3]
        with np.errstate(over="ignore", invalid="ignore"):
            position = self.base_position + source_position + 2 * np.cross(
                vector, np.cross(vector, source_position) + scalar * source_position
            )
            orientation = np.concatenate((
                scalar * source_orientation[:3]
                + source_orientation[3] * vector
                + np.cross(vector, source_orientation[:3]),
                [scalar * source_orientation[3] - np.dot(vector, source_orientation[:3])],
            ))
        return (
            tuple(float(value) for value in _vector(position, 3, "placed root position")),
            tuple(float(value) for value in _orientation(orientation, "placed root orientation")),
        )


def _drive_ranges(record):
    """Project declared fixed-base RobotAsset limits; generic assets declare none."""
    from ..builders._robot_asset import RobotAsset
    from ..builders.floating_urdf import FloatingRobotAsset

    # Internal frozen storage is safe to inspect without cloning the exposed tree.
    asset = object.__getattribute__(record, "asset")
    from ._multibody_asset import MultibodyAsset
    if isinstance(asset, MultibodyAsset):
        by_channel = asset.drive_bounds
        channels = dict(zip(asset.drive_v, asset.drive_names, strict=True))
        return tuple(tuple(by_channel[channels[v]][column] for v in record.drive_v_indices)
                     for column in range(4))
    if not isinstance(asset, (RobotAsset, FloatingRobotAsset)):
        absent = (None,) * record.nd
        return absent, absent, absent, absent
    n = len(asset.joint_names)
    q0, v0 = (7, 6) if isinstance(asset, FloatingRobotAsset) else (0, 0)
    if (record.nq, record.nv) != (q0+n, v0+n):
        raise ValueError("RobotAsset Q/V dimensions must match its scalar joint order")
    if any(i < q0 for i in record.drive_q_indices) or any(i < v0 for i in record.drive_v_indices):
        raise ValueError("floating root coordinates cannot be declared as joint drives")
    limits = {}
    for key in ("lower", "upper", "velocity_limit", "effort_limit"):
        values = getattr(asset, key)
        if len(values) != n:
            raise ValueError(f"RobotAsset {key} must match its scalar joint order")
        result = []
        for value in values:
            if value is None:
                result.append(None)
                continue
            number = float(_vector([value], 1, f"RobotAsset {key}")[0])
            if key in ("velocity_limit", "effort_limit") and number < 0:
                raise ValueError(f"RobotAsset {key} must be nonnegative when declared")
            result.append(number)
        limits[key] = result
    if any(
        lo is not None and hi is not None and lo > hi
        for lo, hi in zip(limits["lower"], limits["upper"])
    ):
        raise ValueError("RobotAsset position lower bound exceeds upper bound")
    return (
        tuple(limits["lower"][i-q0] for i in record.drive_q_indices),
        tuple(limits["upper"][i-q0] for i in record.drive_q_indices),
        tuple(limits["velocity_limit"][i-v0] for i in record.drive_v_indices),
        tuple(limits["effort_limit"][i-v0] for i in record.drive_v_indices),
    )


@dataclass(frozen=True, eq=False)
class Model(_HeaderIsolation):
    """Frozen CPU authoring data; no solver, state, device context or runtime owner.

    World order is caller-declared slot order, never inferred from integer keys.
    Instances are packed by world slot then registration index. Names and indices
    are unique within each world; the same asset/name can appear in other worlds.
    Fingerprints identify content, while model_id distinguishes independent owners.
    Drive ranges use D order and None for an undeclared physical limit. The effort
    array is the configured cap, checked against declared RobotAsset hard limits.
    Gravity must match every asset record. When omitted it is inferred from the
    first record, or defaults to (0, 0, -9.81) for an empty model. The build key
    separates device and precision choices from the physical declaration.
    """

    _header_names = ("initial_q", "initial_qd", "initial_target_q", "drive_effort_limit", "particles")

    builder_id: BuilderIdentity
    world_keys: tuple[int, ...]
    instances: tuple[ModelInstance, ...]
    gravity: tuple[float, float, float] | None = field(default=None, kw_only=True)
    rigid_pairs: tuple = field(default=(), kw_only=True)
    coupled_pairs: tuple = field(default=(), kw_only=True)
    particles: ParticleLayout | None = field(default=None, kw_only=True)
    terrain_colliders: tuple = field(default=(), kw_only=True)
    actuators: tuple[Actuator | _ActuatorBatch, ...] = field(default=(), kw_only=True)
    sites: tuple = field(default=(), kw_only=True)
    _site_bindings: Mapping = field(init=False, repr=False)
    actuation: ActuationPlan = field(init=False, repr=False)
    device: str = field(default="cpu", kw_only=True)
    _scene_identity: str | None = field(default=None, kw_only=True, repr=False)
    precision: str = field(default="float64", init=False)
    model_id: str = field(default_factory=lambda: uuid4().hex, init=False)
    fingerprint: str = field(init=False)
    build_key: str = field(init=False)
    initial_q: np.ndarray = field(init=False)
    initial_qd: np.ndarray = field(init=False)
    initial_target_q: np.ndarray = field(init=False)
    drive_effort_limit: np.ndarray = field(init=False)
    drive_position_lower: tuple[float | None, ...] = field(init=False)
    drive_position_upper: tuple[float | None, ...] = field(init=False)
    drive_velocity_limit: tuple[float | None, ...] = field(init=False)
    nq: int = field(init=False)
    nv: int = field(init=False)
    nd: int = field(init=False)
    world_q_starts: tuple[int, ...] = field(init=False)
    world_v_starts: tuple[int, ...] = field(init=False)
    world_drive_starts: tuple[int, ...] = field(init=False)
    _slots: Mapping = field(init=False, repr=False)
    _slices: Mapping = field(init=False, repr=False)
    _instances: Mapping = field(init=False, repr=False)
    _sources: Mapping = field(init=False, repr=False)

    def __post_init__(self):
        from ._multibody_asset import MultibodyAsset
        targets = ("cpu", "cuda", "cuda:<ordinal>")
        if not isinstance(self.device, str) or not re.fullmatch(r"cpu|cuda(?::(?:0|[1-9][0-9]*))?", self.device):
            raise ValueError(f"E_DEVICE: supported model targets are {targets}")
        if type(self.builder_id) is not BuilderIdentity:
            raise TypeError("model builder_id requires BuilderIdentity")
        worlds = tuple(_integer(w, "world key") for w in self.world_keys)
        if not worlds or len(set(worlds)) != len(worlds):
            raise ValueError("model requires nonempty unique world keys")
        slots = {key: i for i, key in enumerate(worlds)}
        rows, keys, names = tuple(self.instances), set(), set()
        for row in rows:
            if type(row) is not ModelInstance:
                raise TypeError("model instances require ModelInstance")
            h = row.handle
            if h.builder_id is not self.builder_id or h.world not in slots:
                raise ValueError("instance handle belongs to another builder or unknown world")
            if (h.world, h.index) in keys or (h.world, h.name) in names:
                raise ValueError("duplicate instance index or name within a world")
            keys.add((h.world, h.index))
            names.add((h.world, h.name))
        gravity = self.gravity
        if gravity is None:
            gravity = rows[0].record.gravity if rows else (0.0, 0.0, -9.81)
        gravity = tuple(float(value) for value in _vector(gravity, 3, "gravity"))
        if any(row.record.gravity != gravity for row in rows):
            raise ValueError("model gravity must match every asset record")
        object.__setattr__(self, "gravity", gravity)
        rows = tuple(sorted(rows, key=lambda row: (slots[row.handle.world], row.handle.index)))
        q, v, targets, slices = [], [], [], {}
        q_starts, v_starts, d_starts = [0], [0], [0]
        content, efforts, lower, upper, velocity = [], [], [], [], []
        slot = 0
        for row in rows:
            while slot < slots[row.handle.world]:
                q_starts.append(len(q))
                v_starts.append(len(v))
                d_starts.append(len(targets))
                slot += 1
            record = row.record
            q0, v0, cap = row.q, row.qd, row.effort_limit
            target = q0[list(record.drive_q_indices)]
            speed = v0[list(record.drive_v_indices)]
            lo, hi, vmax, hard = _drive_ranges(record)
            native_limits = isinstance(record.asset, MultibodyAsset)
            for j in range(record.nd):
                if hard[j] is not None and cap[j] > hard[j]:
                    raise ValueError("configured effort_limit exceeds RobotAsset effort limit")
                if native_limits:
                    # A compliant limit permits an initial violation and supplies a reaction.
                    continue
                if (lo[j] is not None and target[j] < lo[j]) or (
                    hi[j] is not None and target[j] > hi[j]
                ):
                    raise ValueError("initial driven position exceeds RobotAsset position limits")
                if vmax[j] is not None and abs(speed[j]) > vmax[j]:
                    raise ValueError("initial driven velocity exceeds RobotAsset velocity limit")
            starts = (len(q), len(v), len(targets))
            q.extend(q0)
            v.extend(v0)
            targets.extend(target)
            efforts.extend(cap)
            lower.extend(lo)
            upper.extend(hi)
            velocity.extend(vmax)
            slices[row.handle] = tuple(
                slice(a, b) for a, b in zip(starts, (len(q), len(v), len(targets)))
            )
            content.append(
                (
                    row.handle.world,
                    row.handle.index,
                    row.handle.name,
                    record.identity,
                    q0,
                    v0,
                    row.kp,
                    row.kd,
                    cap,
                    row.base_position,
                    row.base_orientation,
                )
            )
        while slot < len(worlds):
            q_starts.append(len(q))
            v_starts.append(len(v))
            d_starts.append(len(targets))
            slot += 1
        for key, value in dict(
            world_keys=worlds,
            instances=rows,
            _slots=MappingProxyType(slots),
            _slices=MappingProxyType(slices),
            _instances=MappingProxyType({row.handle: row for row in rows}),
            _sources=MappingProxyType({
                (row.handle, kind, name): SourceHandle(row.handle, kind, name, index)
                for row in rows
                for kind, source_names in row.record.names.items()
                for index, name in enumerate(source_names)
            }),
            nq=len(q),
            nv=len(v),
            nd=len(targets),
            world_q_starts=tuple(q_starts),
            world_v_starts=tuple(v_starts),
            world_drive_starts=tuple(d_starts),
            drive_position_lower=tuple(lower),
            drive_position_upper=tuple(upper),
            drive_velocity_limit=tuple(velocity),
        ).items():
            object.__setattr__(self, key, value)
        object.__setattr__(self, "initial_q", _vector(q, len(q), "initial_q"))
        object.__setattr__(self, "initial_qd", _vector(v, len(v), "initial_qd"))
        object.__setattr__(self, "initial_target_q", _vector(targets, len(targets), "targets"))
        object.__setattr__(
            self, "drive_effort_limit", _vector(efforts, len(efforts), "effort_limit")
        )
        identity = fingerprint(("phymeo-sim-model-v2", gravity, worlds, content))
        if self._scene_identity is not None:
            identity = fingerprint((identity, self._scene_identity))
        from ._sites import bind_sites

        object.__setattr__(self, "sites", tuple(self.sites))
        object.__setattr__(self, "_site_bindings", bind_sites(self))
        if self.sites:
            identity = fingerprint(("phymeo-sites-v1", identity, tuple(s.signature for s in self.sites)))
        object.__setattr__(self, "actuators", tuple(self.actuators))
        object.__setattr__(self, "actuation", ActuationPlan.compile(self))
        object.__setattr__(self, "actuators", tuple(self.actuation.execution_groups()))
        if self.actuators:
            identity = fingerprint(("phymeo-actuation-v2", identity, self.actuation.signature))
        if self.particles is not None:
            if rows or self.rigid_pairs or self.coupled_pairs or self.terrain_colliders:
                raise ValueError("E_SCENE: particles require particle-only worlds")
            object.__setattr__(self, "particles", _freeze(self.particles))
            object.__setattr__(self, "precision", "float32")
            identity = fingerprint(("phymeo-sim-particles-v1", identity, self.particles))
        from ._rigid_contact import resolve_rigid_source, rigid_pair_identity, validate_rigid_pairs

        terrain = tuple(self.terrain_colliders)
        if any(type(source) is not SourceHandle for source in terrain):
            raise TypeError("terrain requires collider source handles")
        if len(set(terrain)) != len(terrain):
            raise ValueError("duplicate terrain collider")
        for source in terrain:
            row, _ = resolve_rigid_source(rows, source)
            if not row.record.asset.fixed:
                raise ValueError("terrain colliders must belong to a fixed body")
        object.__setattr__(self, "terrain_colliders", terrain)
        if terrain:
            keys = sorted((s.asset.world, s.asset.index, s.local_index) for s in terrain)
            identity = fingerprint(("phymeo-sim-terrain-v1", identity, keys))

        pairs = validate_rigid_pairs(rows, self.rigid_pairs)
        object.__setattr__(self, "rigid_pairs", pairs)
        if pairs:
            identity = fingerprint(("phymeo-sim-rigid-pairs-v1", identity, rigid_pair_identity(pairs)))
        from ._coupled_specs import coupled_pair_identity, validate_coupled_pairs

        coupled = validate_coupled_pairs(rows, self.coupled_pairs)
        if coupled and pairs:
            raise ValueError("E_PAIR_OWNER: choose one contact response owner for this model")
        object.__setattr__(self, "coupled_pairs", coupled)
        if coupled:
            identity = fingerprint(("phymeo-sim-coupled-pairs-v1", identity, coupled_pair_identity(coupled)))
        object.__setattr__(self, "fingerprint", identity)
        object.__setattr__(
            self, "build_key",
            fingerprint(("phymeo-sim-build-v1", identity, self.device, self.precision)),
        )
        object.__setattr__(self, "_headers_ready", True)
        if self.device == "cuda" and self.particles is None and not any(
            isinstance(row.record.asset, MultibodyAsset) for row in rows
        ):
            # Pure admission only: no optional compiler, CUDA context, allocation,
            # or source-file reread occurs while freezing the declaration.
            from ._mujoco_model import validate_cuda_target

            validate_cuda_target(self)

    @property
    def joint_layout(self):
        """Public joint names, coordinate widths and native gather indices for one world."""
        return self.multibody_template.joint_effort_layout()

    @property
    def multibody_template(self):
        if getattr(self, "_multibody_layout", None) is None:
            raise NotImplementedError(getattr(self, "_multibody_error", "model has no multibody binding"))
        return self._multibody_layout.template

    @property
    def initial_time(self):
        layout = getattr(self, "_multibody_layout", None)
        reset = None if layout is None else getattr(layout.template.compilation, "keyframe_reset", None)
        return 0. if reset is None else reset.time

    def _initial_feedforward(self):
        layout = getattr(self, "_multibody_layout", None)
        reset = None if layout is None else getattr(layout.template.compilation, "keyframe_reset", None)
        if reset is None or not reset.ctrl:
            return np.zeros(self.nd)
        from ._multibody_asset import compiled_joint_motors
        ctrl = dict(reset.ctrl)
        by_dof = {m.dof: ctrl[m.ctrl] * m.gear for m in compiled_joint_motors(layout.template).values()
                  if m.ctrl in ctrl}
        return np.tile([by_dof.get(v, 0.) for v in layout.v_index[layout.drive_v]], len(self.world_keys))

    def joint_descriptions(self):
        from ._multibody_asset import describe_assets
        return dict(describe_assets(self.multibody_template))

    def kinematics(self, instance):
        """Create an isolated CPU forward-kinematics workspace for an authored instance."""
        from ._multibody_asset import MultibodyKinematics
        return MultibodyKinematics(self, instance)

    def editor_coordinates(self, instance, joint_types, nq):
        from ._multibody_asset import editor_coordinates
        return editor_coordinates(self.multibody_template, instance, joint_types, nq)

    def apply_initial_followers(self, instance, q, qd, authored):
        from ._multibody_asset import apply_initial_followers
        apply_initial_followers(self.multibody_template, instance, q, qd, authored)

    def bind_multibody(self, nworld):
        from ..builders.native_assembly import HomogeneousNativeBinding
        return HomogeneousNativeBinding(self.multibody_template, nworld, model=self)

    @property
    def physical_fingerprint(self):
        return self.fingerprint

    def world_slot(self, world):
        world = _integer(world, "world key")
        if world not in self._slots:
            raise ValueError(f"unknown world key: {world}")
        return self._slots[world]

    def _handle_slices(self, handle):
        if type(handle) is not AssetHandle:
            raise TypeError("expected AssetHandle")
        if handle.builder_id is not self.builder_id or handle not in self._slices:
            raise ValueError("foreign or unregistered asset handle")
        return self._slices[handle]

    def site(self, name, *, world=None):
        """Look up a site by its world-local name."""
        if world is None:
            if len(self.world_keys) != 1:
                raise ValueError("select a world for a site in a batched model")
            world = self.world_keys[0]
        self.world_slot(world)
        for site in self.sites:
            if site.name == name and site.world == world:
                return site
        raise KeyError(name)

    def joint_dof(self, joint):
        """Global velocity and joint_f index of a scalar joint."""
        if not isinstance(joint, SourceHandle) or joint.kind != "joint":
            raise TypeError("expected a joint source handle")
        if self.lookup(joint.asset, "joint", joint.source_name) != joint:
            raise ValueError("joint does not belong to this model")
        record = self.instance(joint.asset).record
        count = len(record.names["joint"])
        if (record.nq - count, record.nv - count) not in ((0, 0), (7, 6)):
            raise ValueError("joint_dof requires scalar joint coordinates")
        return self.v_slice(joint.asset).start + record.nv - count + joint.local_index

    def joint_target_mode(self, joint):
        """Read the mechanical target channels. Executed actuator chains provide effort."""
        if type(joint) is not SourceHandle or joint.kind != "joint":
            raise TypeError("expected a joint source handle")
        if self.lookup(joint.asset, joint.kind, joint.source_name) != joint:
            raise ValueError("joint does not belong to this model")
        instance = self.instance(joint.asset)
        record = instance.record
        v = record.nv - len(record.names["joint"]) + joint.local_index
        if v not in record.drive_v_indices:
            return JointTargetMode.NONE
        i = record.drive_v_indices.index(v)
        if instance.kp[i]:
            return JointTargetMode.POSITION_VELOCITY if instance.kd[i] else JointTargetMode.POSITION
        return JointTargetMode.VELOCITY if instance.kd[i] else JointTargetMode.EFFORT

    def q_slice(self, handle):
        return self._handle_slices(handle)[0]

    def v_slice(self, handle):
        return self._handle_slices(handle)[1]

    def drive_slice(self, handle):
        return self._handle_slices(handle)[2]

    def instance(self, handle):
        """Return the immutable registration belonging to this model's exact handle."""
        self._handle_slices(handle)
        return self._instances[handle]

    def find_instance(self, name, *, world=None):
        """Find an AssetHandle by name; a cross-world ambiguous name requires world."""
        name = _name(name, "instance name")
        if world is not None:
            world = self.world_keys[self.world_slot(world)]
        matches = [
            row.handle for row in self.instances
            if row.handle.name == name and (world is None or row.handle.world == world)
        ]
        if not matches:
            raise KeyError(f"unknown instance {name!r} in world {world!r}")
        if len(matches) > 1:
            raise ValueError(f"ambiguous instance {name!r}; specify world")
        return matches[0]

    def lookup(self, handle, kind, source_name):
        """Resolve an exact source catalog name within one registered instance."""
        row = self.instance(handle)
        kind = _name(kind, "source kind")
        source_name = _name(source_name, "source name")
        if kind not in row.record.names:
            raise KeyError(f"unknown source kind {kind!r} for instance {handle.name!r}")
        try:
            return self._sources[handle, kind, source_name]
        except KeyError:
            raise KeyError(
                f"unknown {kind} source {source_name!r} in instance {handle.name!r} "
                f"world {handle.world}"
            ) from None

    def state(self):
        particles = self.particles
        if particles is not None:
            from ..core.state import ParticleState

            return ParticleState(particles.position, particles.velocity)
        from ._buffers import State

        return State(self)

    def control(self):
        particles = self.particles
        if particles is not None:
            from ..core.state import StepInputs

            return StepInputs.zeros(particles.model.particle_count, dtype=np.float32)
        from ._buffers import Control

        return Control(self)
