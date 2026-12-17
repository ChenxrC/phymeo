"""Editable scene declarations with stable world and instance identities."""

from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock

import numpy as np

from ..actuation.actuator import Actuator, bind_actuator
from ..actuation.transmissions.point_to_point import SiteTransmission
from ..builders._robot_asset import RobotAsset
from ..builders.floating_urdf import FloatingRobotAsset
from ..core.validation import finite_real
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
from ._particles import ParticleHandle, ParticleLayout, mpm_material_parameters
from ._sites import Site, register_site

_UNSET = object()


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
    from ._multibody_asset import MultibodyAsset
    if isinstance(asset, MultibodyAsset):
        if q is None:
            q = asset.initial_q
        if qd is None:
            qd = asset.initial_qd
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


def _selected_mjcf_state(record, selection, position, orientation):
    from xml.etree import ElementTree as ET

    from ..builders._mjcf_declarations import keyframe_state
    from ..dynamics.rotation import matrix_quaternion, quaternion_matrix

    q, v = _initial_values(record, None, None)
    slices = getattr(record.asset, "slices", None)
    if slices is None:
        slices = {name: (slice(i, i+1), slice(i, i+1)) for i, name in enumerate(record.names["joint"])}
    q, v, fields = keyframe_state(ET.fromstring(record._model_xml), record.source, selection, slices, q, v)
    translation = _vector(position, 3, "base_position")
    rotation = quaternion_matrix(_orientation(orientation, "base_orientation")[None])[0]
    for qs, vs in slices.values():
        if qs.stop - qs.start == 7:
            root = q[qs]
            root[:3] = translation + rotation @ root[:3]
            if not np.array_equal(rotation, np.eye(3)):
                root[3:] = matrix_quaternion(rotation @ quaternion_matrix(root[None, 3:])[0])
                # MuJoCo free-joint linear velocity is in world axes, angular velocity is local.
                v[vs][:3] = rotation @ v[vs][:3]
    return q, v, fields


def _choose_drives(record, joints, key_fields=()):
    if key_fields:
        record = _replace_record(record, options={**record.options, "_mjcf_key_fields": key_fields})
    if joints is None:
        return record
    if isinstance(joints, (str, bytes, set, frozenset, dict)):
        raise TypeError("actuated_joints requires an ordered sequence of joint names")
    names = tuple(_name(name, "actuated joint") for name in joints)
    if len(names) != len(set(names)):
        raise ValueError("duplicate actuated joint")
    lookup = record.name_to_index.get("drive", record.name_to_index["joint"])
    # The selector takes joint names even when an imported motor has its own name.
    motor_joints = getattr(object.__getattribute__(record, "asset"), "motor_joints", ())
    if motor_joints:
        targets = dict(motor_joints)
        lookup = {targets.get(drive, drive): index for drive, index in lookup.items()}
    for name in names:
        if name not in lookup:
            raise ValueError(f"unknown active joint {name!r}")
    indices = tuple(lookup[name] for name in names)
    q_indices = tuple(record.drive_q_indices[i] for i in indices)
    v_indices = tuple(record.drive_v_indices[i] for i in indices)
    if q_indices == record.drive_q_indices and v_indices == record.drive_v_indices:
        return record
    return _replace_record(record, drive_q_indices=q_indices, drive_v_indices=v_indices)


def _replace_record(record, **changes):
    selected = replace(record, **changes)
    object.__setattr__(selected, "_urdf_friction", record._urdf_friction)
    object.__setattr__(selected, "_urdf_source", record._urdf_source)
    object.__setattr__(selected, "_mesh_files", record._mesh_files)
    object.__setattr__(selected, "_model_xml", record._model_xml)
    object.__setattr__(selected, "_excluded_links", record._excluded_links)
    return selected


@dataclass
class _PlacedInstance:
    row: ModelInstance
    authored_orientation: tuple

    def edit(self, **changes):
        # Reuse the original pose. Re-normalizing the previous FP64 result can
        # change its last bit and invalidate the build key on an unrelated edit.
        self.row = replace(self.row, base_orientation=self.authored_orientation, **changes)


@dataclass
class _BodyDraft:
    handle: AssetHandle
    pose: object
    mass: object
    fixed: bool
    velocity: tuple
    shapes: tuple = ()

    def freeze(self, gravity, *, catalog_only=False):
        from ._rigid import RigidBody, rigid_asset_record

        # Pair admission needs registered shape names/materials, not mass. Its
        # temporary fixed carrier never enters Model or a physical runtime.
        fixed = self.fixed or catalog_only
        try:
            body = RigidBody(self.shapes, None if catalog_only else self.mass, fixed=fixed)
            record = rigid_asset_record(body, gravity=gravity)
        except (ValueError, TypeError) as error:
            raise ValueError(f"body {self.handle.name!r}: {error}") from error
        q = [] if fixed else (*self.pose.position, *self.pose.rotation_xyzw)
        qd = [] if fixed else self.velocity
        return ModelInstance(
            self.handle, record, q, qd, [], [], [],
            base_position=self.pose.position if fixed else (0, 0, 0),
            base_orientation=self.pose.rotation_xyzw if fixed else (0, 0, 0, 1),
        )


class ModelBuilder:
    """Author SI, Z-up worlds. Each finalize call freezes a new model."""

    def __init__(self, *, world_key=_UNSET, world_keys=None, gravity=(0.0, 0.0, -9.81),
                 default_ground=False, ground_material=None):
        from ._rigid import ContactMaterial

        if type(default_ground) is not bool:
            raise TypeError("default_ground requires a boolean")
        self._implicit_world = world_keys is None and world_key is _UNSET
        if ground_material is not None and type(ground_material) is not ContactMaterial:
            raise TypeError("ground_material requires a ContactMaterial")
        if world_keys is None:
            world_keys = (0 if world_key is _UNSET else world_key,)
        elif world_key is not _UNSET:
            raise ValueError("specify either world_key or world_keys")
        if not isinstance(world_keys, (tuple, list)):
            raise TypeError("world_keys requires an ordered tuple or list")
        self._world_keys = tuple(_integer(key, "world key") for key in world_keys)
        if not self._world_keys or len(set(self._world_keys)) != len(self._world_keys):
            raise ValueError("world_keys must be nonempty and unique")
        self._gravity = tuple(_vector(gravity, 3, "gravity"))
        self._identity = BuilderIdentity()
        self._actuators = []
        self._sites = []
        self._rows = {}
        self._body_drafts = {}
        self._names = {key: set() for key in self._world_keys}
        self._asset_cache = {}
        self._multibody_imports = {}
        self._multibody_settings = None
        self._particles = {}
        self._mpm_parameters = {}
        self._elastic_meshes = []
        self._world_gravity = dict.fromkeys(self.world_keys, self._gravity)
        self._shared_ground_height = None
        self._ground_heights = {}
        self._contact_materials = {}
        self._distance_constraints = []
        self._pairs = ()
        self._coupled_pairs = ()
        self._default_ground = default_ground
        self._ground_enabled = dict.fromkeys(self._world_keys, default_ground)
        self._ground_material = ground_material
        self._world_ground_materials = {}
        self._ground_handles = {}
        self._terrain = {}
        self._lock = RLock()

    @property
    def world_key(self):
        """Default world used when a placement omits its world keyword."""
        return self._world_keys[0]

    @property
    def world_keys(self):
        return self._world_keys

    def _new_handle(self, world, name, stem):
        key = self.world_key if world is None else _integer(world, "world key")
        if key not in self._names:
            raise ValueError(f"unknown world key {key}; registered keys are {self.world_keys}")
        names = self._names[key]
        if name is None:
            name = stem
            suffix = 2
            while name in names:
                name = f"{stem}_{suffix}"
                suffix += 1
        name = _name(name, "instance name")
        if name in names:
            raise ValueError(f"duplicate instance name {name!r} in world {key}")
        index = len(names)
        # Once a generated ground was published, its ordinal stays reserved
        # for subsequent freezes, even when a custom terrain replaces it.
        ground = self._ground_handles.get(key)
        if ground is not None and index >= ground.index:
            index += 1
        return AssetHandle(self._identity, key, index, name)

    def set_default_ground(self, enabled, *, world=None):
        """Choose whether to add a missing Z=0 plane in this logical world."""
        if type(enabled) is not bool:
            raise TypeError("enabled requires a boolean")
        world = self.world_key if world is None else _integer(world, "world")
        with self._lock:
            if world not in self._ground_enabled:
                raise ValueError(f"unknown world {world}")
            self._ground_enabled[world] = enabled

    def set_terrain(self, handle):
        """Designate a registered static body's colliders as the terrain."""
        from ._rigid import RigidBody

        with self._lock:
            draft = self._body_drafts.get(handle)
            if draft is not None:
                valid = draft.fixed and any(s.collision for s in draft.shapes)
            else:
                body = self._placed(handle).row.record.asset
                valid = type(body) is RigidBody and body.fixed and any(s.collision for s in body.shapes)
            if not valid:
                raise ValueError("terrain requires a registered static body with collision geometry")
            self._terrain[handle.world] = handle

    def _ground_rows(self, rows):
        from ..dynamics.rotation import quaternion_matrix
        from ._rigid import ContactMaterial, Plane, RigidBody, Shape, rigid_asset_record

        explicit = {world for world in self.world_keys if self._declared_ground_height(world) is not None}
        automatic = {world for world, active in self._ground_enabled.items() if active} - explicit
        needed = (automatic - self._terrain.keys()) | explicit
        terrain = []
        for row in rows:
            world = row.handle.world
            named = self._terrain.get(world)
            if (named is None and world not in automatic) or (named is not None and named is not row.handle):
                continue
            body = row.record.asset
            if type(body) is not RigidBody or not body.fixed:
                continue
            orientation = quaternion_matrix(np.asarray(row.base_orientation)[None])[0]
            for index, shape in enumerate(s for s in body.shapes if s.collision):
                selected = named is not None
                if not selected and type(shape.geometry) is Plane:
                    local = quaternion_matrix(np.asarray(shape.orientation)[None])[0]
                    selected = (orientation @ local @ shape.geometry.normal)[2] > 1e-10
                if selected:
                    terrain.append(SourceHandle(row.handle, "collider", shape.name, index))
                    if world not in explicit:
                        needed.discard(world)
        if not needed:
            return (), tuple(terrain)
        records = {}
        added = []
        for world in self.world_keys:
            if world not in needed:
                continue
            material = self._world_ground_materials.get(world, self._ground_material)
            if material not in records:
                body = RigidBody((Shape("surface", Plane(), visual=True, mass=False,
                                        material=material or ContactMaterial()),), fixed=True)
                record = rigid_asset_record(body, gravity=self.gravity)
                records[material] = replace(record, options={**record.options, "default_ground": True,
                                                             "profile_material": material is None})
            record = records[material]
            handle = self._ground_handles.get(world)
            if handle is None or handle.name in self._names[world]:
                fresh = self._new_handle(world, None, "ground")
                handle = (fresh if handle is None
                          else AssetHandle(self._identity, world, handle.index, fresh.name))
                self._ground_handles[world] = handle
            height = self._declared_ground_height(world)
            added.append(ModelInstance(handle, record, [], [], [], [], [],
                                       base_position=(0., 0., 0. if height is None else height)))
            terrain.append(SourceHandle(handle, "collider", "surface", 0))
        return tuple(added), tuple(terrain)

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
        articulation=None,
        options=None,
        base_position=(0, 0, 0),
        base_orientation=(0, 0, 0, 1),
        actuated_joints=None,
    ):
        """Import a URDF with a fixed or floating base and its independent drive channels."""
        if type(fixed_base) is not bool:
            raise TypeError("fixed_base requires a boolean")
        if articulation is not None:
            return self._import_articulation("urdf", path, articulation, name=name, world=world,
                                             base_position=base_position, base_orientation=base_orientation,
                                             options=options, actuated_joints=actuated_joints, floating=not fixed_base)
        reader = read_urdf if fixed_base else read_floating_urdf
        return self._import(reader, path, name=name, world=world, options=options,
                            base_position=base_position, base_orientation=base_orientation,
                            actuated_joints=actuated_joints)

    def _import(self, reader, path, *, options=None, actuated_joints=None, keyframe=None, **placement):
        with self._lock:
            try:
                record = reader(path, gravity=self.gravity, options=options, _cache=self._asset_cache)
            except (ValueError, NotImplementedError) as portable_error:
                if reader not in (read_urdf, read_mjcf) or set(options or {}) - {"enable_self_collisions"}:
                    raise
                from ._articulation_import import native_articulation_record
                try:
                    kind = "urdf" if reader is read_urdf else "mjcf"
                    if kind == "mjcf" and options:
                        raise portable_error
                    record = native_articulation_record(kind, path, self.gravity, options or {})
                except (OSError, ValueError, NotImplementedError) as native_error:
                    raise ValueError(f"{portable_error}; multibody import: {native_error}") from native_error
            key_fields = ()
            if keyframe is not None:
                if reader is not read_mjcf:
                    raise ValueError("keyframe requires an MJCF asset")
                if any(placement.get(k) is not None for k in ("initial_q", "initial_qd")):
                    raise ValueError("choose a keyframe or explicit initial coordinates")
                q, v, key_fields = _selected_mjcf_state(record, keyframe, placement.get("base_position", (0., 0., 0.)),
                                            placement.get("base_orientation", (0., 0., 0., 1.)))
                placement.update(initial_q=q, initial_qd=v)
            if reader is read_floating_urdf and "base_position" in placement:
                q, qd = _initial_values(record, None, None)
                q = q.copy()
                q[:3] = _vector(placement.pop("base_position"), 3, "base_position")
                q[3:7] = _orientation(placement.pop("base_orientation"), "base_orientation")
                placement.update(initial_q=q, initial_qd=qd)
            return self.add_asset(_choose_drives(record, actuated_joints, key_fields), **placement)

    def configure_multibody(self, **settings):
        """Author scene-wide dynamics, contact and geometry declarations for the prototype."""
        allowed = {"timestep", "integrator", "capture_visuals", "capture_frames", "static_shapes",
                   "rigid_shapes", "excluded_body_pairs", "visual_only", "public_joint_names",
                   "materials", "body_materials", "shape_materials", "contact_pairs", "world_gravity",
                   "solver_options", "stage_joints", "joint_equalities", "connects", "welds"}
        unknown = settings.keys() - allowed
        if unknown:
            raise ValueError(f"unknown multibody settings: {sorted(unknown)}")
        from copy import deepcopy
        with self._lock:
            self._multibody_settings = deepcopy(settings)

    def _import_articulation(self, kind, path, articulation, *, name=None, world=None,
                             base_position=(0., 0., 0.), base_orientation=(0., 0., 0., 1.),
                             options=None, actuated_joints=None, floating=False, keyframe=None):
        from ._articulation_import import ArticulationOptions, native_articulation_record
        if not isinstance(articulation, ArticulationOptions):
            raise TypeError("articulation requires ArticulationOptions")
        if options or actuated_joints is not None:
            raise ValueError("put articulated import settings in ArticulationOptions")
        with self._lock:
            handle = self._new_handle(world, name, Path(path).stem)
            record = None
            if keyframe is not None:
                record = native_articulation_record("mjcf", path, self.gravity, {})
            asset = articulation._instance(kind, handle, path, self.gravity, base_position,
                                          base_orientation, self._asset_cache, record=record, floating=floating)
            if record is not None:
                from ..builders.native_assembly import NativeJointInput
                if asset.joint_coordinates or any(j.position is not None or j.velocity is not None for j in asset.joints):
                    raise ValueError("choose a keyframe or explicit initial coordinates")
                q, v, key_fields = _selected_mjcf_state(record, keyframe, base_position, base_orientation)
                inputs = {joint.name: joint for joint in asset.joints}
                coordinates = []
                for joint, (qs, vs) in record.asset.slices.items():
                    if qs.stop - qs.start == 1:
                        inputs[joint] = replace(inputs.get(joint, NativeJointInput(joint)),
                                                position=q[qs.start], velocity=v[vs.start])
                    else:
                        coordinates.append((joint, tuple(q[qs]), tuple(v[vs])))
                asset = replace(asset, joints=tuple(inputs.values()), joint_coordinates=tuple(coordinates),
                                keyframe_fields=key_fields)
            self._multibody_imports[handle] = asset
            self._names[handle.world].add(handle.name)
            return handle

    def add_mjcf(self, path, *, articulation=None, keyframe=None, **kwargs):
        """Restore a saved MJCF key by name or zero-based index; default to the model reset state."""
        if articulation is not None:
            return self._import_articulation("mjcf", path, articulation, keyframe=keyframe, **kwargs)
        return self._import(read_mjcf, path, keyframe=keyframe, **kwargs)

    def add_usd(self, path, *, articulation=None, **kwargs):
        """Place a composed USD articulation, converting its units and up axis to SI/Z-up."""
        if articulation is not None:
            return self._import_articulation("usd", path, articulation, **kwargs)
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
        if record.gravity != self.gravity or (record.units, record.coordinates) != (
            "SI",
            "right-handed-z-up",
        ):
            raise ValueError("asset gravity, units and coordinates must match the builder")
        with self._lock:
            handle = self._new_handle(world, name, Path(record.source).stem or "asset")
            rated = _drive_ranges(record)[3]
            q, qd = _initial_values(record, initial_q, initial_qd)
            orientation = tuple(_vector(base_orientation, 4, "base_orientation"))
            authored = {v: (kp, kd) for _, _, v, kp, kd, _ in record.options.get("usd_drives", ())}
            gains = [authored.get(v, (0., 0.)) for v in record.drive_v_indices]
            row = ModelInstance(
                handle,
                record,
                q,
                qd,
                [g[0] for g in gains],
                [g[1] for g in gains],
                [0.0 if cap is None else cap for cap in rated],
                base_position=base_position,
                base_orientation=orientation,
            )
            self._rows[handle] = _PlacedInstance(row, orientation)
            self._names[handle.world].add(handle.name)
            return handle

    def _placed(self, handle):
        if type(handle) is not AssetHandle or handle not in self._rows:
            raise ValueError("expected a registered handle owned by this builder")
        return self._rows[handle]

    def add_body(self, body=None, *, name=None, world=None, base_position=_UNSET,
                 base_orientation=_UNSET, linear_velocity=(0, 0, 0),
                 angular_velocity=(0, 0, 0), pose=None, mass_properties=None, motion=None):
        """Register a complete RigidBody, or start a two-stage body declaration.

        Without body, add_shape supplies immutable named shapes and finalize
        resolves mass. motion is 'dynamic' or 'static'; kinematic needs an actual
        motion owner and is rejected. Velocities are world COM linear/angular.
        Complete RigidBody registration retains its original immediate checks.
        """
        from ._rigid import ExplicitMass, Pose, ShapeMass, rigid_asset_record

        velocity = np.r_[_vector(linear_velocity, 3, "linear_velocity"),
                         _vector(angular_velocity, 3, "angular_velocity")]
        if body is not None and (pose is not None or mass_properties is not None or motion is not None):
            raise ValueError("complete RigidBody cannot be combined with staged pose/mass_properties/motion")
        if pose is not None and (base_position is not _UNSET or base_orientation is not _UNSET):
            raise ValueError("pose cannot be combined with base_position/base_orientation")
        base_position = (0, 0, 0) if base_position is _UNSET else base_position
        base_orientation = (0, 0, 0, 1) if base_orientation is _UNSET else base_orientation
        if body is None:
            motion = "dynamic" if motion is None else motion
            if motion not in ("dynamic", "static"):
                raise ValueError("E_MOTION: staged bodies support dynamic/static; kinematic has no motion owner")
            if mass_properties is not None and type(mass_properties) not in (ExplicitMass, ShapeMass):
                raise TypeError("mass_properties requires ExplicitMass, ShapeMass or None")
            pose = Pose(base_position, base_orientation) if pose is None else pose
            if type(pose) is not Pose:
                raise TypeError("pose requires Pose")
            if motion == "static" and np.any(velocity):
                raise ValueError("static bodies require zero initial velocity")
            with self._lock:
                handle = self._new_handle(world, name, "body")
                draft = _BodyDraft(handle, pose, mass_properties, motion == "static", tuple(velocity))
                self._body_drafts[handle] = draft
                self._names[handle.world].add(handle.name)
                return handle
        record = rigid_asset_record(body, gravity=self.gravity)
        if body.fixed:
            if np.any(velocity):
                raise ValueError("fixed bodies require zero initial velocity")
            return self.add_asset(record, name=name, world=world, base_position=base_position,
                                  base_orientation=base_orientation)
        pose = np.r_[_vector(base_position, 3, "base_position"),
                     _orientation(base_orientation, "base_orientation")]
        return self.add_asset(record, name=name, world=world, initial_q=pose, initial_qd=velocity)

    def _body_draft(self, handle):
        if type(handle) is not AssetHandle or handle not in self._body_drafts:
            raise ValueError("expected a staged body handle owned by this builder")
        return self._body_drafts[handle]

    def add_shape(self, body, geometry, *, name, material=None, density=None,
                  pose=None, visual=False, collision=True, mass=True):
        """Attach one shape; return its stable all-shape catalog address.

        Roles are explicit and independent. mass=False excludes display or
        collision copies from integration. density overrides ShapeMass.density.
        Shape handles use kind='shape'; add_pair resolves collider addresses by
        name, so an all-shape index is never confused with a collider index.
        """
        from ._rigid import ContactMaterial, Plane, Pose, Shape

        with self._lock:
            draft = self._body_draft(body)
            pose = Pose() if pose is None else pose
            if type(pose) is not Pose:
                raise TypeError("shape pose requires Pose")
            shape = Shape(name, geometry, position=pose.position, orientation=pose.rotation_xyzw,
                          visual=visual, collision=collision, mass=mass, density=density,
                          material=ContactMaterial() if material is None else material)
            if any(s.name == name for s in draft.shapes):
                raise ValueError(f"duplicate shape name {name!r} in body {body.name!r}")
            if not draft.fixed and type(geometry) is Plane:
                raise ValueError("an infinite plane requires a static body")
            if len(draft.shapes) >= 256:
                raise ValueError("a body supports at most 256 shapes")
            handle = SourceHandle(body, "shape", name, len(draft.shapes))
            draft.shapes = (*draft.shapes, shape)
            return handle

    def set_mass_properties(self, body, mass_properties):
        """Replace a staged mass declaration; prior frozen models remain owned."""
        from ._rigid import ExplicitMass, ShapeMass

        if mass_properties is not None and type(mass_properties) not in (ExplicitMass, ShapeMass):
            raise TypeError("mass_properties requires ExplicitMass, ShapeMass or None")
        with self._lock:
            self._body_draft(body).mass = mass_properties

    def set_shape(self, shape, *, geometry=_UNSET, pose=_UNSET, density=_UNSET):
        """Repair staged geometry, local pose or density without renumbering roles.

        Names and roles are fixed at registration to preserve all previously
        issued shape/collider addresses. A failed edit changes no declaration.
        """
        from ._rigid import Plane, Pose

        with self._lock:
            if type(shape) is not SourceHandle:
                raise TypeError("shape requires a SourceHandle")
            draft = self._body_draft(shape.asset)
            if self.lookup(shape.asset, shape.kind, shape.source_name) != shape:
                raise ValueError("shape source name/index does not match this builder")
            if shape.kind not in ("shape", "collider", "visual"):
                raise ValueError("source is not a registered shape")
            index = next(i for i, s in enumerate(draft.shapes) if s.name == shape.source_name)
            changes = {}
            if geometry is not _UNSET:
                changes["geometry"] = geometry
            if pose is not _UNSET:
                if type(pose) is not Pose:
                    raise TypeError("shape pose requires Pose")
                changes.update(position=pose.position, orientation=pose.rotation_xyzw)
            if density is not _UNSET:
                changes["density"] = density
            updated = replace(draft.shapes[index], **changes)
            if not draft.fixed and type(updated.geometry) is Plane:
                raise ValueError("an infinite plane requires a static body")
            draft.shapes = (*draft.shapes[:index], updated, *draft.shapes[index + 1:])

    def set_shape_density(self, shape, density):
        self.set_shape(shape, density=density)

    def _pair_catalog_rows(self):
        # Reuse the existing pair validator without prematurely integrating the
        # mass of unfinished declarations. Empty bodies have no pairable shape.
        return (*tuple(p.row for p in self._rows.values()),
                *(draft.freeze(self.gravity, catalog_only=True)
                  for draft in self._body_drafts.values() if draft.shapes))

    def _collider_source(self, source):
        if type(source) is not SourceHandle:
            raise TypeError("pair endpoints require SourceHandle")
        try:
            expected = self.lookup(source.asset, source.kind, source.source_name)
        except KeyError as error:
            raise ValueError("pair source is not registered in this builder") from error
        if expected != source:
            raise ValueError("pair source name/index does not match this builder")
        if source.kind == "shape":
            try:
                return self.lookup(source.asset, "collider", source.source_name)
            except KeyError as error:
                raise ValueError("a non-collision shape cannot be a contact pair endpoint") from error
        return source

    def lookup(self, asset, kind, source_name):
        """Resolve a source name before freezing, for example a collider used in a pair."""
        with self._lock:
            if type(asset) is AssetHandle and asset in self._body_drafts:
                from ._rigid import _shape_catalog

                names = _shape_catalog(self._body_drafts[asset].shapes)
                category = names[_name(kind, "source kind")]
                source_name = _name(source_name, "source name")
                if source_name not in category:
                    raise KeyError(source_name)
                return SourceHandle(asset, kind, source_name, category.index(source_name))
            record = self._placed(asset).row.record
            index = record.name_to_index[_name(kind, "source kind")][_name(source_name, "source name")]
            return SourceHandle(asset, kind, source_name, index)

    def add_pair(self, first, second, *, mode="internal", excluded=False, material=None):
        from ._rigid_contact import RigidPair, validate_rigid_pairs

        with self._lock:
            pair = RigidPair(self._collider_source(first), self._collider_source(second),
                             mode=mode, excluded=excluded, material=material)
            self._pairs = validate_rigid_pairs(
                self._pair_catalog_rows(), (*self._pairs, pair)
            )
            return self._pairs[-1]

    def add_coupled_pair(self, first, second, *, material=None, excluded=False):
        """Route a whole-entity pair to a shared robot/free-body contact owner."""
        from ._coupled_specs import CoupledPair, validate_coupled_pairs

        with self._lock:
            pair = CoupledPair(first, second, material=material, excluded=excluded)
            self._coupled_pairs = validate_coupled_pairs(
                self._pair_catalog_rows(), (*self._coupled_pairs, pair)
            )
            return self._coupled_pairs[-1]

    def set_initial_state(self, asset, *, q, qd):
        """Replace an instance's complete Q/V initial state, including passive joints."""
        with self._lock:
            if q is None or qd is None:
                raise ValueError("set_initial_state requires both q and qd")
            if type(asset) is AssetHandle and asset in self._body_drafts:
                from ._rigid import Pose

                draft = self._body_drafts[asset]
                q = _vector(q, 0 if draft.fixed else 7, "q")
                qd = _vector(qd, 0 if draft.fixed else 6, "qd")
                if not draft.fixed:
                    pose = Pose(q[:3], q[3:])
                    draft.pose, draft.velocity = pose, tuple(qd)
                return
            placed = self._placed(asset)
            q, qd = _initial_values(placed.row.record, q, qd)
            placed.edit(q=q, qd=qd)

    def add_site(self, *, body, position=(0, 0, 0), rotation_xyzw=(0, 0, 0, 1), name=None, world=None) -> Site:
        """Register a massless local frame on a link, a rigid body or the world (body=None)."""
        with self._lock:
            return register_site(self, body, position, rotation_xyzw, name, world)

    def add_actuator(self, model=None, *, joint=None, controller=None, motor=None,
                     transmission=None, transmissions=None, limits=None, sensor=None, name=None,
                     actuator=None, effort_limit=None, command_interface=None,
                     power_supply=None, effort_mode=None, timestep=None) -> Actuator:
        """Register a drive by its components or a reusable Actuator definition.

        Bind a single joint or supply one transmission per named mechanical port.
        timestep sets the physical model period in seconds. The controller can
        specify its own timestep or follow the model.
        A DC motor consumes duty and selects TYX on the finalized model device.
        Each call returns a separate bound Actuator for commands and state reads.
        """
        with self._lock:
            if actuator is not None and model is not None:
                raise ValueError("provide exactly one actuator definition or model")
            if name is None:
                name = getattr(model if model is not None else motor, "name", None)
            label = f"actuator-{len(self._actuators)}" if name is None else name
            actuator = bind_actuator(
                model if actuator is None else actuator, name=label, joint=joint,
                controller=controller, motor=motor, transmission=transmission,
                transmissions=transmissions, timestep=timestep,
                limits=limits, sensor=sensor, effort_limit=effort_limit,
                command_interface=command_interface, power_supply=power_supply, effort_mode=effort_mode,
            )
            for _, binding in actuator._connections:
                if isinstance(binding, SiteTransmission):
                    for site in binding.sites:
                        if site not in self._sites:
                            raise ValueError("actuator site does not belong to this builder")
                else:
                    for source in binding.joints:
                        if self.lookup(source.asset, "joint", source.source_name) != source:
                            raise ValueError("actuator joint does not match this builder")
            if any(a.name == label and a.world == actuator.world for a in self._actuators):
                raise ValueError("duplicate actuator name in world")
            self._actuators.append(actuator)
            return actuator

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

    def add_world(self, world_key, *, gravity=None):
        """Register another independent particle world; keys are not array offsets."""
        key = _integer(world_key, "world key")
        value = self.gravity if gravity is None else tuple(_vector(gravity, 3, "gravity"))
        with self._lock:
            if key in self._world_gravity:
                raise ValueError("duplicate world key")
            self._world_keys += (key,)
            self._names[key] = set()
            self._world_gravity[key] = value
            self._ground_enabled[key] = self._default_ground
        return key

    def replicate(self, template, *, copy_count):
        """Append independent worlds from a single-world builder; share resolved asset records.

        A fresh builder starts at world zero. Existing authored or explicitly registered
        worlds are preserved. Return the new world keys in placement order.
        """
        from ._replication import replicate
        return replicate(self, template, copy_count)

    def _particle_world(self, world):
        key = self.world_key if world is None else _integer(world, "world key")
        if key not in self._world_gravity:
            raise ValueError(f"unknown particle world {key}")
        return key

    def _declared_ground_height(self, world):
        return self._ground_heights.get(world, self._shared_ground_height)

    def add_ground_plane(self, *, world=None, height=0.0):
        """Add a horizontal collision plane at world Z=height (metres).

        Omit world to cover current and future worlds, including replicated
        worlds. A world-specific height overrides the shared declaration.
        """
        height = finite_real(height, "height")
        with self._lock:
            if world is None:
                if self._shared_ground_height is not None:
                    raise ValueError("builder already has a shared ground plane")
                self._shared_ground_height = height
                return
            key = _integer(world, "world")
            if key not in self._names:
                raise ValueError(f"unknown world {key}")
            if key in self._ground_heights:
                raise ValueError("world already has a ground plane")
            self._ground_heights[key] = height

    def set_particle_contact_material(self, *, friction, restitution, world=None):
        """Set world-wide Coulomb friction and normal restitution for particles and floor."""
        mu = finite_real(friction, "friction")
        e = finite_real(restitution, "restitution")
        if mu < 0 or not 0 <= e <= 1:
            raise ValueError("friction must be nonnegative and restitution in [0, 1]")
        with self._lock:
            self._contact_materials[self._particle_world(world)] = (mu, e)

    def add_particle(self, position, *, inverse_mass, velocity=(0, 0, 0), world=None, radius=0.0,
                     mpm_material=None):
        """Register a particle, optionally with per-particle MPM constitutive parameters."""
        material = mpm_material_parameters(mpm_material)
        weight = finite_real(inverse_mass, "inverse_mass")
        if weight < 0:
            raise ValueError("inverse_mass must be nonnegative")
        radius = finite_real(radius, "radius")
        if radius < 0:
            raise ValueError("radius must be nonnegative")
        row = (_vector(position, 3, "position"), _vector(velocity, 3, "velocity"), weight, radius)
        with self._lock:
            handle = ParticleHandle(len(self._particles), self._particle_world(world))
            self._particles[handle] = row
            if material:
                self._mpm_parameters[handle.index] = material
            return handle

    def add_soft_mesh(self, vertices, tetrahedra, *, density, young_modulus, poisson_ratio,
                      pinned=(), world=None, velocity=(0, 0, 0), self_contact_distance=0., contact_distance=0., friction=0.):
        """Append tetrahedra in metres. Positive self_contact_distance enables surface contact."""
        return self._mesh_particles(vertices, tetrahedra, 3, density, young_modulus, poisson_ratio,
                                    1., pinned, world, velocity, distance=self_contact_distance,
                                    clearance=contact_distance, friction=friction)

    def add_cloth_mesh(self, vertices, triangles, *, density, thickness, young_modulus, poisson_ratio,
                       pinned=(), world=None, velocity=(0, 0, 0), bending_stiffness=0., self_contact_distance=0.,
                       contact_distance=0., friction=0.):
        """Append a membrane. Thickness and optional self-contact clearance are in metres."""
        return self._mesh_particles(vertices, triangles, 2, density, young_modulus, poisson_ratio,
                                    thickness, pinned, world, velocity, bending_stiffness, self_contact_distance,
                                    contact_distance, friction)

    def _mesh_particles(self, vertices, cells, dim, rho, young, nu, thickness, pinned, world, velocity, bending=0., distance=0.,
                        clearance=0., friction=0.):
        from ._deformable import contact_parameter, prepare_mesh

        gap = contact_parameter(distance, "self_contact_distance")
        clearance = contact_parameter(clearance, "contact_distance")
        friction = contact_parameter(friction, "friction")
        initial = _vector(velocity, 3, "velocity")
        mesh, weights = prepare_mesh(vertices, cells, dim, rho, young, nu, thickness, pinned, bending)
        mesh = replace(mesh, self_contact_distance=gap, contact_distance=clearance, friction=friction)
        with self._lock:
            key = self._particle_world(world)
            start = len(self._particles)
            records = {ParticleHandle(start + i, key): (tuple(point), initial if weights[i] else (0., 0., 0.), float(weights[i]), 0.)
                       for i, point in enumerate(mesh.rest)}
            self._elastic_meshes.append(mesh.shifted(key, start))
            self._particles.update(records)
            return tuple(records)

    def add_distance_constraint(self, first, second, *, rest_length, compliance=0.0):
        """Connect two registered particles; length in metres, compliance in m/N."""
        rest = finite_real(rest_length, "rest_length")
        compliance = finite_real(compliance, "compliance")
        if rest < 0 or compliance < 0:
            raise ValueError("rest_length and compliance must be nonnegative")
        with self._lock:
            if first not in self._particles or second not in self._particles or first is second:
                raise ValueError("expected two distinct particles registered with this builder")
            if first.world != second.world:
                raise ValueError("a distance constraint cannot connect different worlds")
            self._distance_constraints.append((first.index, second.index, rest, compliance))

    def finalize(self, *, device="cpu", precision=None, precompile=None):
        """Freeze FP32 particles or FP64 assets for the selected execution target."""
        if precompile is not None:
            raise ValueError("E_PRECOMPILE: solver precompilation is unavailable in this builder")
        with self._lock:
            particles = None
            rows, terrain = (), ()
            if not self._particles and (self._contact_materials
                                        or any(g != self.gravity for g in self._world_gravity.values())):
                raise ValueError("particle world declarations require particles")
            if self._particles:
                authored, spheres = self._particles, ()
                if self._multibody_imports or self._multibody_settings is not None:
                    raise ValueError("E_SCENE: mixed particle and asset scenes are unsupported")
                if self._rows or self._body_drafts:
                    from ._deformable import bind_spheres

                    if not self._elastic_meshes or self._pairs or self._coupled_pairs or self._terrain:
                        raise ValueError("E_SCENE: mixed particle and asset scenes are unsupported")
                    bodies = (*tuple(p.row for p in self._rows.values()),
                              *(draft.freeze(self.gravity) for draft in self._body_drafts.values()))
                    authored, spheres = bind_spheres(self._particles, self._elastic_meshes, bodies)
                heights = {}
                materials = dict(self._contact_materials)
                for world, enabled in self._ground_enabled.items():
                    height = self._declared_ground_height(world)
                    if height is not None or enabled:
                        heights[world] = 0.0 if height is None else height
                        mat = self._world_ground_materials.get(world, self._ground_material)
                        if mat is not None:
                            materials.setdefault(world, (mat.friction, mat.restitution))
                particles = ParticleLayout.compile(
                    authored, self._distance_constraints, self.gravity,
                    self._world_gravity, heights, materials, tuple(self._mpm_parameters.items()), self._elastic_meshes, spheres,
                )
            else:
                rows = (*tuple(p.row for p in self._rows.values()),
                        *(draft.freeze(self.gravity) for draft in self._body_drafts.values()))
                floors, terrain = self._ground_rows(rows)
                rows += floors
            expected = "float32" if particles is not None else "float64"
            if precision is not None and precision != expected:
                raise ValueError(f"E_PRECISION: supported precision is {expected!r}")
            model = Model(
                self._identity,
                self.world_keys,
                rows,
                gravity=self.gravity,
                rigid_pairs=self._pairs,
                coupled_pairs=self._coupled_pairs,
                particles=particles,
                terrain_colliders=terrain,
                actuators=tuple(self._actuators),
                sites=tuple(self._sites),
                device=device,
            )

            from ._multibody_compiler import prepare_model
            return prepare_model(model, self._multibody_imports, self._multibody_settings)


class SceneBuilder(ModelBuilder):
    """Interactive Z-up worlds with a physical floor at zero unless terrain is authored."""

    def __init__(self, *, world_key=_UNSET, world_keys=None, gravity=(0.0, 0.0, -9.81),
                 default_ground=True, ground_material=None):
        super().__init__(world_key=world_key, world_keys=world_keys, gravity=gravity,
                         default_ground=default_ground, ground_material=ground_material)
