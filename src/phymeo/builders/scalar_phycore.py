"""Lower scalar assets into the autonomous PhyCore profile."""

from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .._joint_constraints import JointConstraint
from ..constraints.collision_shapes import CollisionKey
from ..core.robot import RobotModel
from ..dynamics._mimic_coordinates import compile_mimic_coordinates
from ..dynamics.floating_robot import FloatingRobotModel, FloatingRobotState
from ..dynamics.robot_dynamics import _mass_from_terms, _world_inertia, robot_com_kinematics
from ..dynamics.rotation import quaternion_matrix
from ..geometry.visual import VisualInstance, VisualScene
from ..solvers.floating_tree import _inertial_geometry
from ._phycore_fixed import FixedArticulation, read_fixed_articulation
from ._robot_asset import _NonDiagonalLinkInertia
from ._robot_xml import _attributes, _child, _children, _number
from .authored_shapes import local_shapes, shape_identity, visual_instance, visual_mesh
from .collision_sources import (
    CollisionSourceMapping,
    SourceGeometry,
    _digest,
    native_exclusion_arguments,
)
from .floating_urdf import load_floating_urdf
from .native_assembly import (
    NativeAssetIdentity,
    NativeJointInput,
    NativeTemplate,
    bounded_velocity_target,
)
from .native_frames import NativeFrameMetadata, NativeJointFrame
from .phycore_equalities import ImportedEqualities
from .phycore_options import CUDA_DENSE_DOFS
from .primitive_phycore import (
    _compile_body_equalities,
    _free_body_input,
    _geometry_input,
    _mass_and_inertia,
    _wxyz,
    body_equality_arguments,
    native_contact_arguments,
    require_rounded_primitives,
)
from .urdf import load_urdf
from .urdf_import_options import (
    authored_visuals,
    consume_control_metadata,
    consume_joint_controller_tags,
    take_compiler_options,
)


@dataclass(frozen=True)
class ScalarCompilation:
    """Immutable authored and derived inputs for one native scalar articulation."""

    model: RobotModel | FixedArticulation
    robot_pose: tuple
    joint_names: tuple[str, ...]
    joints: tuple[NativeJointInput, ...]
    self_collision: bool
    limits: tuple
    geom_rows: tuple
    collision_source: CollisionSourceMapping
    timestep: float
    gravity: tuple
    integrator: str
    floating: FloatingRobotModel | None = None
    root_body: str | None = None
    free_objects: tuple = ()
    mimic: tuple = ()
    static_geom_frames: tuple = ()
    static_shapes: tuple = ()
    excluded_geom_pairs: tuple = ()
    no_self_groups: tuple = ()
    mixed_roots: bool = False
    geom_contacts: tuple = ()
    contact_pairs: tuple = ()
    solver_options: tuple = ()
    world_gravity: tuple = ()
    weld_names: tuple[str, ...] = ()
    weld_rows: tuple = ()
    connect_names: tuple[str, ...] = ()
    connect_rows: tuple = ()
    joint_equalities: tuple = ()
    joint_equality_names: tuple[str, ...] = ()
    imported_equalities: ImportedEqualities = ImportedEqualities()
    sites: tuple = ()
    site_rows: tuple = ()
    tendons: tuple = ()
    tendon_actuators: tuple = ()
    keyframe_reset: object = None
    spatial_actuators: tuple = ()
    tendon_equalities: tuple = ()
    tendon_equality_names: tuple = ()
    constraints: tuple = ()

    @property
    def imported_actuators(self):
        return self.tendon_actuators + self.spatial_actuators

    @property
    def imported_actuator_offset(self):
        return len(self.joints)

    @property
    def extended(self):
        return isinstance(self.model, FixedArticulation)

    @property
    def has_free_root(self):
        return self.model.floating if self.extended else self.floating is not None

    @property
    def free_start(self):
        return len(self.model.bodies) + 1 if self.extended else len(self.joints) + 2

    @property
    def scalar_offsets(self):
        return (1, 7, 6) if self.has_free_root else (0, 0, 0)

    def body_reference_frames(self, body_bindings):
        """Resolve body frames at native qpos0, before applying authored initial joint state."""
        if self.extended:
            local = [(body.parent, body.position, body.rotation) for body in self.model.bodies]
        else:
            local = [(0, *self.robot_pose)]
            local.extend((parent + 2, position, rotation) for parent, position, rotation in zip(
                self.model.parents, self.model.joint_position, self.model.joint_orientation, strict=True
            ))
        local.extend((0, body.position, body.orientation_xyzw) for body, _, _ in self.free_objects)
        frames = [(np.zeros(3), np.eye(3))]
        rotations = quaternion_matrix(np.asarray([q for _, _, q in local]))
        for (parent, position, _), rotation in zip(local, rotations, strict=True):
            p, r = frames[parent]
            frames.append((p + r @ position, r @ rotation))
        return {None: (*frames[0], 0),
                **{name: (*frames[index], index) for name, index in body_bindings}}

    def bind_equalities(self, body_bindings, welds=(), connects=(), joints=()):
        imported = self.imported_equalities
        welds, connects = (*welds, *imported.welds), (*connects, *imported.connects)
        joints = (*joints, *imported.joints)
        rows = (_compile_body_equalities(welds, connects, self.body_reference_frames(body_bindings))
                if welds or connects else dict(weld_names=(), weld_rows=(), connect_names=(), connect_rows=()))
        from .phycore_equalities import bind_kinematic_equalities

        joint_indices = {name: index for index, name in enumerate(self.joint_names)}
        site_indices = {name: index for index, (name, *_) in enumerate(self.sites)}
        body_indices = {None: 0, **dict(body_bindings)}
        tendon_indices = {row.name: i for i, row in enumerate(self.tendons)}
        tendon_names = tuple(row[0] for row in imported.tendons)
        tendon_rows = tuple((tendon_indices[first], tendon_indices.get(second, -1), *data)
                            for _, first, second, *data in imported.tendons)
        rows = bind_kinematic_equalities(
            rows, joints, imported.sites, joint_indices, site_indices, extra_names=tendon_names,
        )
        return dict(**rows, tendon_equality_names=tendon_names, tendon_equalities=tendon_rows,
                    site_rows=tuple((body_indices[body], position, _wxyz(rotation))
                                    for _, body, position, rotation in self.sites))

    @property
    def free_bindings(self):
        root = ()
        if self.has_free_root:
            com = self.model.bodies[0].com if self.extended else self.floating.root_com_m
            root = ((self.root_body, 1, 0, 0, tuple(com)),)
        _, q0, v0 = self.scalar_offsets
        n = len(self.joints)
        return root + tuple((shape.name, self.free_start + i, q0 + n + i * 7, v0 + n + i * 6,
                             getattr(shape, "com", (0., 0., 0.)))
                            for i, (shape, _, _) in enumerate(self.free_objects))

    @property
    def principal_inertia(self):
        if self.extended:
            robot_inertia = tuple(body.inertia for body in self.model.bodies)
        else:
            root = (0., 0., 0.) if self.floating is None else self.floating.root.inertia_diagonal[0]
            robot_inertia = (tuple(root), *map(tuple, self.model.inertia_diagonal))
        return robot_inertia + tuple(inertia for _, _, inertia in self.free_objects)

    @property
    def inertia_frames(self):
        identity = (1., 0., 0., 0.)
        free_frames = tuple(_wxyz(getattr(body, "inertia_rotation_xyzw", (0., 0., 0., 1.)))
                            for body, _, _ in self.free_objects)
        if self.extended:
            return (tuple(_wxyz(body.inertia_frame) for body in self.model.bodies)
                    + free_frames)
        root = identity if self.floating is None else _wxyz(self.floating.root_inertia_frame_xyzw)
        return (root, *((identity,) * len(self.joints)), *free_frames)

    def reference_inertia(self, armatures):
        """Recompute articulated qpos0 weights for one ordered scalar armature vector."""
        if self.extended:
            return self.model.reference(armatures)
        return _reference_inertia(self.model, armatures, floating=self.floating, pose=self.robot_pose)

    def upload_model(self, frontend):
        from .phycore_actuators import require_actuator_input_contracts

        require_actuator_input_contracts(frontend, self.imported_actuators)
        if getattr(frontend, "CYLINDER_INPUT_CONTRACT", None) != 1 and (
            any(row[2] == "cylinder" for row in self.geom_rows)
            or any(part.kind == "cylinder" for body, _, _ in self.free_objects
                   for part in local_shapes(body))
        ):
            raise ValueError("PhyCore cylinder input contract v1 is required")
        require_rounded_primitives(frontend, (row[2] for row in self.geom_rows))
        require_rounded_primitives(frontend, (part.kind for body, _, _ in self.free_objects
                                             for part in local_shapes(body)))
        mesh_inputs = {}
        statics = tuple(_geometry_input(frontend, shape, mesh_inputs) for shape in self.static_shapes)
        robot_rows = self.geom_rows[len(statics):]
        extra = {}
        if self.mixed_roots and getattr(frontend, "MIXED_ROOT_INPUT_CONTRACT", None) != 1:
            raise ValueError("PhyCore mixed root input contract v1 is required")
        if self.no_self_groups:
            if getattr(frontend, "COLLISION_GROUP_INPUT_CONTRACT", None) != 1:
                raise ValueError("PhyCore collision group input contract v1 is required")
            extra["no_self_groups"] = self.no_self_groups
        if self.extended:
            from .primitive_phycore import _convex_mesh_input

            if self.has_free_root and getattr(frontend, "FLOATING_FIXED_INPUT_CONTRACT", None) != 1:
                raise ValueError("PhyCore floating fixed-body input contract v1 is required")
            meshes = tuple(_convex_mesh_input(item, mesh_inputs) for item in self.model.meshes)
            extra.update(
                fixed_bodies=tuple(
                    (b.parent, b.dof, b.position, _wxyz(b.rotation), b.mass, b.com,
                     b.inertia, _wxyz(b.inertia_frame)) for b in self.model.bodies
                ),
                mimic=self.mimic,
            )
            geom = tuple(frontend.Geometry(kind, size, p, _wxyz(q), friction, dim,
                                           None if index is None else meshes[index])
                         for _, _, kind, size, p, q, friction, dim, index in robot_rows)
        else:
            geom = tuple(frontend.Geometry(kind, size, p, _wxyz(q), friction, dim)
                         for _, _, kind, size, p, q, friction, dim in robot_rows)
        if ("continuous" in self.model.joint_types
                and getattr(frontend, "CONTINUOUS_INPUT_CONTRACT", None) != 1):
            raise ValueError("PhyCore continuous joint input contract v1 is required")
        joints = tuple(
            frontend.ScalarJoint(kind, tuple(axis), limits[:2], row.armature, row.damping,
                                 row.frictionloss, row.kp, row.kd, row.effort_limit, spec)
            for kind, axis, limits, row, spec in zip(self.model.joint_types, self.model.joint_axis,
                                                     self.limits, self.joints, self.constraints, strict=True)
        )
        base, orientation = self.robot_pose
        if self.extended:
            moving = self.model.moving
            links = tuple((body.position, _wxyz(body.rotation)) for body in moving)
            masses, com, inertia = (tuple(getattr(body, name) for body in moving)
                                   for name in ("mass", "com", "inertia"))
        else:
            links = tuple((position, _wxyz(rotation)) for position, rotation in zip(
                self.model.joint_position, self.model.joint_orientation, strict=True
            ))
            masses, com, inertia = self.model.mass, self.model.com, self.model.inertia_diagonal
        armatures = [row.armature for row in self.joints]
        if self.tendons:
            if getattr(frontend, "TENDON_INPUT_CONTRACT", None) != 4:
                raise ValueError("PhyCore tendon input contract v4 is required")
            mean, body_weights, dof_weights, actuator_acc, extra["tendons"] = self.model.reference(
                armatures, tendons=self.tendons, sites=self.sites, joint_names=self.joint_names,
                geometries=self.geom_rows,
            )
            extra["tendon_equalities"] = self.tendon_equalities
            from .phycore_actuators import bind_tendon_actuators

            extra["tendon_actuators"] = bind_tendon_actuators(frontend, self.tendon_actuators, self.tendons)
        else:
            mean, body_weights, dof_weights, actuator_acc = self.reference_inertia(armatures)
        if self.spatial_actuators:
            from .phycore_actuators import JOINT_TRANSMISSIONS, bind_target_actuators

            transmissions = {row.transmission for row in self.spatial_actuators}
            if transmissions - JOINT_TRANSMISSIONS and getattr(frontend, "SPATIAL_ACTUATOR_INPUT_CONTRACT", None) != 1:
                raise ValueError("PhyCore spatial actuator input contract v1 is required")
            if transmissions & JOINT_TRANSMISSIONS and getattr(frontend, "JOINT_ACTUATOR_INPUT_CONTRACT", None) != 1:
                raise ValueError("PhyCore joint actuator input contract v1 is required")
            site_ids = {name: i for i, (name, *_rest) in enumerate(self.sites)}
            body_ids = {body.name: i for i, body in enumerate(self.model.bodies, 1)}
            joint_ids = {name: i for i, name in enumerate(self.joint_names, int(self.has_free_root))}
            extra["spatial_actuators"] = bind_target_actuators(
                self.spatial_actuators, joint_ids, body_ids, site_ids,
            )
        root = self.floating
        free_root = None if root is None else (
            1. / root.root.inverse_mass[0], root.root_com_m,
            root.root.inertia_diagonal[0], self.inertia_frames[0],
        )
        if self.extended and self.has_free_root:
            root_body = self.model.bodies[0]
            free_root = root_body.mass, root_body.com, root_body.inertia, self.inertia_frames[0]
        free_objects = tuple(
            _free_body_input(frontend, shape, mass, inertia, mesh_inputs)
            for shape, mass, inertia in self.free_objects
        )
        if ((self.weld_rows or self.connect_rows)
                and getattr(frontend, "ARTICULATED_BODY_EQUALITY_INPUT_CONTRACT", None) != 1):
            raise ValueError("PhyCore articulated body equality input contract v1 is required")
        if self.joint_equalities:
            if getattr(frontend, "JOINT_EQUALITY_INPUT_CONTRACT", None) != 1:
                raise ValueError("PhyCore joint equality input contract v1 is required")
            extra["joint_equalities"] = self.joint_equalities
        if self.site_rows:
            if getattr(frontend, "EXTENDED_EQUALITY_INPUT_CONTRACT", None) != 1:
                raise ValueError("PhyCore site input contract v1 is required")
            extra["sites"] = self.site_rows
        return frontend.put_articulated_model(
            statics + geom, tuple(row[1] for row in self.geom_rows),
            base_pose=(base, _wxyz(orientation)), link_poses=links, parents=self.model.parents,
            masses=masses, com=com, inertia=inertia,
            joints=joints, mean_inertia=mean, body_weights=body_weights, dof_weights=dof_weights,
            actuator_acc=actuator_acc, self_collision=self.self_collision,
            timestep=self.timestep, gravity=self.gravity, free_root=free_root,
            **({"integrator": self.integrator} if self.integrator != "euler" else {}),
            **({"free_objects": free_objects} if free_objects else {}),
            **extra,
            **body_equality_arguments(frontend, self.weld_rows, self.connect_rows),
            **native_contact_arguments(frontend, self.geom_contacts, self.contact_pairs),
            **native_exclusion_arguments(frontend, self.excluded_geom_pairs),
        )

    def initial_coordinates(self):
        _, _, root_dofs = self.scalar_offsets
        position, rotation = self.robot_pose
        root_q = () if not root_dofs else (*position, *_wxyz(rotation))
        root_v = (0.,) * root_dofs
        free_q = tuple(value for shape, _, _ in self.free_objects
                       for value in (*shape.position, *_wxyz(shape.orientation_xyzw)))
        free_v = (0.,) * (6 * len(self.free_objects))
        return ((*root_q, *(row.position for row in self.joints), *free_q),
                (*root_v, *(row.velocity for row in self.joints), *free_v))

    def create_initial_bank(self, frontend, model, **capacity):
        q, v = self.initial_coordinates()
        root_dofs = self.scalar_offsets[2]
        ids = tuple(row[0] for row in self.static_geom_frames)
        poses = tuple(row[1] for row in self.static_geom_frames)
        rotations = np.asarray([row[2] for row in self.static_geom_frames]).reshape(-1, 3, 3)
        use_indices = ids != tuple(range(len(ids)))
        if use_indices and getattr(frontend, "STATIC_GEOM_INPUT_CONTRACT", None) != 1:
            raise RuntimeError("autonomous static geometry indices require frontend contract v1")
        return frontend.make_primitive_data(
            model, q,
            poses, rotations, **capacity,
            **({"static_geom_ids": ids} if use_indices else {}),
            qvel=v,
            ctrl=(*(row.kp * row.target_position + row.kd * bounded_velocity_target(
                row.target_velocity, row.velocity_limit) for row in self.joints),
                  *((0.,) * len(self.imported_actuators))),
            generalized_force=(*(0.,) * root_dofs, *(row.applied_force for row in self.joints),
                               *(0.,) * (6 * len(self.free_objects))),
            **({"keyframe_reset": self.keyframe_reset} if self.keyframe_reset is not None else {}),
        )


def _reference_inertia(model, armatures, *, floating, pose):
    """Reference weights from the same PHYMEO scalar mechanics used by its importers."""
    n = model.dof_count
    q = np.zeros(n)
    base_dofs = 0
    if floating is None:
        geometry, linear, angular = robot_com_kinematics(model, q)
        masses, inertia = model.mass, _world_inertia(model, geometry)
    else:
        base_dofs = 6
        state = FloatingRobotState(np.r_[pose[0], pose[1], q], np.zeros(base_dofs + n))
        geometry, _, masses, linear, angular, inertia = _inertial_geometry(floating, state)
        # PHYMEO uses world COM velocity and world angular velocity. The Host
        # stores world origin velocity and body-local angular velocity.
        rotation = geometry.rotation[0]
        to_public = np.eye(base_dofs + n)
        to_public[3:6, 3:6] = rotation
        to_public[:3, 3:6] = np.cross(rotation.T, rotation @ floating.root_com_m).T
        linear, angular = linear @ to_public, angular @ to_public
    matrix = _mass_from_terms(masses, linear, angular, inertia)
    scalar = np.arange(base_dofs, base_dofs + n)
    matrix[scalar, scalar] += armatures
    inverse = np.linalg.solve(matrix, np.eye(base_dofs + n))
    dof_weights = inverse.diagonal().copy()
    actuator_acc = np.linalg.norm(inverse[:, scalar], axis=0)
    body_weights = np.column_stack(tuple(
        np.sum((jacobian @ inverse) * jacobian, axis=(1, 2)) / 3
        for jacobian in (linear, angular)
    ))
    # Match the existing aligned-slide reference convention for an independent leaf.
    if floating is None:
        has_children = np.bincount(model.parents + 1, minlength=n + 1)[1:] > 0
        aligned = np.count_nonzero(np.abs(model.joint_axis) > 1e-14, axis=1) == 1
        at_origin = np.all(np.abs(model.com) < 1e-6, axis=1)
        simple_slides = ((model.parents == -1) & ~has_children & aligned & at_origin
                         & (np.asarray(model.joint_types) == "prismatic"))
        dof_weights[simple_slides] = 1 / np.maximum(1e-15, model.mass[simple_slides])
        body_weights[simple_slides, 0] = dof_weights[simple_slides]
    else:
        # Native constraint reference weights group the FREE translations and rotations.
        dof_weights[:3] = dof_weights[:3].mean()
        dof_weights[3:6] = dof_weights[3:6].mean()
    for row in body_weights:
        smaller, larger = np.argsort(row)
        if row[smaller] < 1e-15 < row[larger]:
            row[smaller] = row[larger]
    mean = float(np.trace(matrix) / (base_dofs + n))
    with np.errstate(over="ignore", under="ignore"):
        moments = model.inertia_diagonal if floating is None else np.vstack(
            (floating.root.inertia_diagonal, model.inertia_diagonal)
        )
        positive = np.asarray([*masses, *moments.flat, mean,
                               *dof_weights, *actuator_acc], dtype=np.float32)
        weights = body_weights.astype(np.float32)
    if not (np.isfinite(positive).all() and np.all(positive > 0) and np.isfinite(weights).all()):
        raise ValueError("articulated mass, inertia and reference weights require representable FP32")
    return mean, body_weights, dof_weights, actuator_acc


def _resolved_joint(asset, robot, index, row, *, follower=False, native_actuated=False, passive=(None, None)):
    if row is None:
        row = NativeJointInput(robot.joint_names[index])
    full = isinstance(robot, FixedArticulation)
    damping, friction = (robot.damping[index], robot.friction[index]) if full else passive
    return resolve_scalar_input(row, dict(asset.joint_defaults), bounds=(robot.lower[index], robot.upper[index]),
                                velocity_limit=robot.velocity_limit[index], effort_limit=robot.effort_limit[index],
                                damping=0. if damping is None else damping, friction=1e-5 if friction is None else friction,
                                armature=.01, continuous=full and robot.joint_types[index] == "continuous",
                                follower=follower, native_actuated=native_actuated)


def resolve_scalar_input(row, defaults, *, bounds, velocity_limit, effort_limit, damping, friction,
                         armature, continuous=False, follower=False, native_actuated=False):
    updates = {}
    kp, kd = (0., 0.) if native_actuated else (500., 50.)
    for key, default in (
        ("kp", kp), ("kd", kd), ("armature", armature), ("damping", damping), ("frictionloss", friction),
        ("limit_ke", None), ("limit_kd", None),
        ("position", 0.), ("velocity", 0.), ("target_velocity", 0.),
        ("effort_limit", effort_limit), ("velocity_limit", velocity_limit),
        ("lower_limit", bounds[0]), ("upper_limit", bounds[1]),
    ):
        if getattr(row, key) is None:
            updates[key] = 0. if follower and key in {"kp", "kd"} else defaults.get(key, default)
    row = replace(row, **updates)
    if row.target_position is None:
        row = replace(row, target_position=row.position)
    if row.effort_limit is None:
        row = replace(row, effort_limit=0.)
    with np.errstate(over="ignore", under="ignore"):
        position_limits = np.asarray([row.lower_limit, row.upper_limit], np.float32)
        target_v = bounded_velocity_target(row.target_velocity, row.velocity_limit)
        ctrl = np.asarray(row.kp * row.target_position + row.kd * target_v, np.float32)
    if continuous and (row.lower_limit is not None or row.upper_limit is not None):
        raise ValueError(f"continuous joint {row.name!r} cannot have position limits")
    # PhyCore builds the limit rows directly, so authored point intervals need
    # no temporary padding. Reject distinct endpoints lost to FP32 rounding.
    if not np.isfinite(ctrl) or (not continuous and (
        not np.isfinite(position_limits).all()
        or (row.lower_limit != row.upper_limit and position_limits[0] >= position_limits[1])
    )):
        raise ValueError("autonomous position limits and initial ctrl must be valid in FP32")
    return row


def _bind_mimic(robot, authored, joints):
    """Retain the mechanical constraint and compose the follower's servo command."""
    count = len(joints)
    if not isinstance(robot, FixedArticulation) or not robot.relations:
        return joints, tuple(range(count)), tuple((i, 1., 0.) for i in range(count)), ()
    endpoints = {name for driver, follower, _, _ in robot.relations for name in (driver, follower)}
    members = tuple(i for i, name in enumerate(robot.joint_names) if name in endpoints)

    def select(values):
        return tuple(values[i] for i in members)

    graph = compile_mimic_coordinates(
        select(robot.joint_names), select(robot.joint_types), select(robot.lower), select(robot.upper),
        select(robot.velocity_limit), select(robot.effort_limit), robot.relations,
        allow_point_intersection=True,
    )
    constraints = tuple((members[d], members[f], gain, offset) for d, f, gain, offset in graph.indices)
    followers = {f for _, f, _, _ in constraints}
    independent = tuple(i for i in range(count) if i not in followers)
    columns = {i: column for column, i in enumerate(independent)}
    joints = list(joints)
    target_bindings = [(columns[i], 1., 0.) if i in columns else None for i in range(count)]
    for local, i in enumerate(members):
        if i not in followers:
            continue
        row = joints[i]
        column, = np.flatnonzero(graph.matrix[local])
        driver_index = members[graph.independent_indices[column]]
        ratio, offset = float(graph.matrix[local, column]), float(graph.offset_vector[local])
        if not np.isfinite(np.float32([ratio, offset])).all() or np.float32(ratio) == 0:
            raise ValueError("autonomous mimic target map must be representable in FP32")
        target_bindings[i] = (columns[driver_index], ratio, offset)
        driver = joints[driver_index]
        source = authored.get(row.name)
        q, v = ratio * driver.position + offset, ratio * driver.velocity
        if source is not None:
            if source.target_position is not None or source.target_velocity is not None:
                raise ValueError("mimic follower cannot own an independent target command")
            if any(x is not None and not np.isclose(x, y, atol=1e-12, rtol=0)
                   for x, y in ((source.position, q), (source.velocity, v))):
                raise ValueError("conflicting initial mimic position/velocity")
        joints[i] = replace(row, position=q, velocity=v, target_position=ratio * driver.target_position + offset,
                            target_velocity=ratio * driver.target_velocity)
    return tuple(joints), independent, tuple(target_bindings), constraints


def _static_geom_frames(geoms, model, asset):
    """Seed world-welded geometry skipped by native kinematics in both banks."""
    fixed = {0: (np.zeros(3), np.eye(3))}
    if isinstance(model, FixedArticulation) and not asset.floating:
        for index, body in enumerate(model.bodies, 1):
            if body.dof < 0 and body.parent in fixed:
                parent_position, parent_rotation = fixed[body.parent]
                rotation = quaternion_matrix(np.asarray([body.rotation]))[0]
                fixed[index] = (parent_position + parent_rotation @ body.position,
                                parent_rotation @ rotation)
    elif not asset.floating:
        fixed[1] = (asset.position, quaternion_matrix(np.asarray([asset.orientation_xyzw]))[0])
    frames = []
    for index, row in enumerate(geoms):
        if row[1] in fixed:
            position, rotation = fixed[row[1]]
            geometry_rotation = quaternion_matrix(np.asarray([row[5]]))[0]
            frames.append((index, tuple(position + rotation @ row[4]),
                           tuple(map(tuple, rotation @ geometry_rotation))))
    return tuple(frames)


def _robot_geometries(robot, asset):
    friction = dict(asset.body_friction)
    unknown = friction.keys() - {robot.root_link, *robot.link_names}
    if unknown:
        raise ValueError(f"{asset.name}: unknown source body for friction: {sorted(unknown)}")
    if friction.keys() - {collider.link_name for collider in robot.collisions}:
        raise ValueError("autonomous body friction requires a colliding source link")
    for collider in robot.collisions:
        shape = collider.shape
        if shape.kind == "sphere":
            kind, size = "sphere", (shape.radius,)
        elif shape.kind == "cylinder":
            kind, size = "cylinder", shape.curved.dimensions_m
        elif shape.kind == "hull":
            # The URDF importer emits a hull only for its box primitive.
            local_rotation = quaternion_matrix(np.asarray([collider.origin_xyzw]))[0]
            vertices = (np.asarray(collider.local_vertices) - collider.origin_xyz) @ local_rotation
            kind, size = "box", tuple(np.ptp(vertices, axis=0) / 2)
        else:
            raise NotImplementedError("autonomous URDF collisions require sphere, box or cylinder")
        name = f"{asset.name}::{collider.link_name}::{collider.name}"
        yield (name, collider.link_index + 2, kind, size, collider.origin_xyz, collider.origin_xyzw,
               (friction.get(collider.link_name, 1.), .005, .0001), 3)


def _take_floating_passive(root):
    """Bind authored passive loads by joint name before topology reorders DOFs."""
    passive = {}
    for joint in root.findall("joint"):
        dynamics = _child(joint, "dynamics", "floating URDF joint", required=False)
        if dynamics is None or joint.get("type") == "fixed":
            continue
        name = joint.attrib["name"]
        _attributes(dynamics, {"damping", "friction"}, name)
        _children(dynamics, set(), name)
        row = tuple(_number(dynamics, k, name) if k in dynamics.attrib else None
                    for k in ("damping", "friction"))
        if any(value is not None and value < 0 for value in row):
            raise ValueError(f"joint {name!r} requires nonnegative passive damping and friction")
        passive[name] = row
        joint.remove(dynamics)
    return passive


def compile_scalar_scene(assets, *, statics, free_objects, sources=None, **options):
    if sources is None:
        sources = tuple(read_articulation_source(asset) for asset in assets)
    if len(assets) == 1:
        return compile_scalar_template(
            assets[0], statics=statics, free_objects=free_objects, parsed_source=sources[0], **options,
        )
    if len({asset.name for asset in assets}) != len(assets):
        raise ValueError("duplicate autonomous asset instance name")
    floating = tuple(asset for asset in assets if asset.floating)
    if len(floating) > 1:
        raise NotImplementedError("autonomous assemblies support at most one floating articulation")
    # Native qpos/dof place the articulated free root first. Public bindings
    # still carry each instance's own names and authored frames.
    ordered = sorted(zip(assets, sources, strict=True), key=lambda row: not row[0].floating)
    pieces = tuple(compile_scalar_template(
        asset, statics=statics if i == 0 else (),
        free_objects=free_objects if i == len(assets) - 1 else (), retain_bodies=True,
        parsed_source=source, **options,
    ) for i, (asset, source) in enumerate(ordered))
    return _assemble_scalar_scene(pieces)


def _assemble_scalar_scene(pieces):
    """Join cold declarations in one world, with one native DOF and geom space."""
    first = pieces[0].compilation
    last = pieces[-1].compilation
    models = [piece.compilation.model for piece in pieces]
    fields = ("joint_types", "joint_axis", "lower", "upper", "effort_limit",
              "velocity_limit", "damping", "friction", "meshes", "diagnostics")
    merged = {key: tuple(row for model in models for row in getattr(model, key)) for key in fields}
    bodies, parents, joint_bodies, geoms, source_rows, groups = [], [], [], [], [], [0]
    joints, controls, targets, followers, mimic, static_frames, identities = [], [], [], [], [], [], []
    body_offset = dof_offset = geom_offset = mesh_offset = command_offset = 0
    j0, q0, v0 = first.scalar_offsets
    for group, (piece, model) in enumerate(zip(pieces, models, strict=True), 1):
        c = piece.compilation
        def remap_body(body):
            return body + body_offset if body else 0

        bodies.extend(replace(body, parent=remap_body(body.parent),
                              dof=body.dof + dof_offset if body.dof >= 0 else -1)
                      for body in model.bodies)
        parents.extend(parent + dof_offset if parent >= 0 else -1 for parent in model.parents)
        joint_bodies.extend(remap_body(body) for body in model.joint_bodies)
        groups.extend([0 if c.self_collision else group] * len(model.bodies))
        geoms.extend((row[0], remap_body(row[1]), *row[2:-1],
                      row[-1] + mesh_offset if row[-1] is not None else None)
                     for row in c.geom_rows)
        source_rows.extend(replace(
            row, key=CollisionKey(0, remap_body(row.key.body), row.key.shape),
            native_geom_id=row.native_geom_id + geom_offset,
            native_body_id=remap_body(row.native_body_id),
        ) for row in c.collision_source.geoms)
        static_frames.extend((index + geom_offset, pos, rot)
                             for index, pos, rot in c.static_geom_frames)
        joint_shift, qpos_shift, dof_shift = (0, 0, 0) if group == 1 else (j0, q0, v0)
        for name, joint, qpos, dof, actuator in piece.joint_bindings:
            joints.append((name, joint + dof_offset + joint_shift,
                           qpos + dof_offset + qpos_shift, dof + dof_offset + dof_shift,
                           actuator + dof_offset if actuator is not None else None))
        controls.extend((name, actuator + dof_offset, *params)
                        for name, actuator, *params in piece.scalar_controls)
        targets.extend((name, cmd + command_offset, ratio, offset)
                       for name, cmd, ratio, offset in piece.target_bindings)
        followers.extend((name, actuator + dof_offset, cmd + command_offset, *params)
                         for name, actuator, cmd, *params in piece.follower_drives)
        mimic.extend((a + dof_offset + j0, b + dof_offset + j0, ratio, offset)
                     for a, b, ratio, offset in c.mimic)
        identities.extend(replace(asset, bodies=tuple(
            (source, public, remap_body(body)) for source, public, body in asset.bodies
        )) for asset in piece.asset_identities)
        body_offset += len(model.bodies)
        dof_offset += len(c.joints)
        geom_offset += len(c.collision_source.geoms)
        mesh_offset += len(model.meshes)
        command_offset += len(piece.scalar_controls)
    if len({row.geom_name for row in source_rows}) != len(source_rows):
        raise ValueError("duplicate autonomous geometry name")
    names = tuple(body.name for body in bodies) + tuple(row[0].name for row in last.free_objects)
    if len(set(names)) != len(names):
        raise ValueError("duplicate autonomous body name")
    joint_names = tuple(name for piece in pieces for name in piece.compilation.joint_names)
    model = replace(first.model, **merged, bodies=tuple(bodies), joint_names=joint_names,
                    parents=tuple(parents), joint_bodies=tuple(joint_bodies), relations=(), geometries=())
    source = CollisionSourceMapping(
        _digest(("phymeo-scalar-scene-v2", [p.compilation.collision_source.identity for p in pieces])),
        "scene", 0, tuple(source_rows), (),
    )
    compilation = replace(
        first, model=model, joint_names=joint_names, self_collision=True, geom_rows=tuple(geoms),
        collision_source=source, joints=tuple(row for p in pieces for row in p.compilation.joints),
        constraints=tuple(row for p in pieces for row in p.compilation.constraints),
        limits=tuple(row for p in pieces for row in p.compilation.limits), mimic=tuple(mimic),
        imported_equalities=ImportedEqualities.combine(p.compilation.imported_equalities for p in pieces),
        sites=tuple(row for p in pieces for row in p.compilation.sites),
        tendons=tuple(row for p in pieces for row in p.compilation.tendons),
        tendon_actuators=tuple(row for p in pieces for row in p.compilation.tendon_actuators),
        spatial_actuators=tuple(row for p in pieces for row in p.compilation.spatial_actuators),
        free_objects=last.free_objects, static_geom_frames=tuple(static_frames),
        no_self_groups=tuple(groups + [0] * len(last.free_objects)) if any(groups) else (),
        mixed_roots=first.has_free_root,
    )
    frames = None if pieces[0].frame_metadata is None else NativeFrameMetadata(
        tuple(row for p in pieces for row in p.frame_metadata.bodies),
        tuple(row for p in pieces for row in p.frame_metadata.joints),
        urdf_roots=tuple(row for p in pieces for row in p.frame_metadata.urdf_roots),
    )
    visuals = None if pieces[0].visual_scene is None else VisualScene(
        tuple(row for p in pieces for row in p.visual_scene.instances),
        tuple(row for p in pieces for row in p.visual_scene.meshes),
    )
    compilation = replace(compilation, **compilation.bind_equalities(
        tuple((name, i + 1) for i, name in enumerate(names))
    ))
    return replace(
        pieces[0], compilation=compilation,
        joint_bindings=tuple(joints), body_bindings=tuple((name, i + 1) for i, name in enumerate(names)),
        shape_bindings=tuple((row.geom_name, row.native_geom_id) for row in source_rows),
        asset_sources=tuple(row for p in pieces for row in p.asset_sources),
        joint_dimensions=tuple(row for p in pieces for row in p.joint_dimensions),
        joint_limits=tuple(row for p in pieces for row in p.joint_limits),
        import_diagnostics=tuple(row for p in pieces for row in p.import_diagnostics),
        target_bindings=tuple(targets), scalar_controls=tuple(controls), follower_drives=tuple(followers),
        frame_metadata=frames, visual_scene=visuals, asset_identities=tuple(identities),
    )


def read_articulation_source(asset):
    source = asset.model_xml if asset.model_xml is not None else (asset.urdf_xml.encode("utf8") if asset.urdf_xml is not None else Path(asset.path).read_bytes())
    xml = ET.fromstring(source)
    if xml.tag == "mujoco":
        from ._mjcf_declarations import expand_articulation_defaults
        from ._mjcf_include import expand_includes
        from .mjcf import _pose
        expand_includes(xml, asset.path)
        expand_articulation_defaults(xml)
        compiler = xml.find("compiler")
        settings = {} if compiler is None else compiler.attrib
        for node in xml.iter():
            if node.tag in {"body", "inertial", "geom", "site"} and "euler" in node.attrib:
                _, quat = _pose(node, node.get("name", node.tag), settings.get("angle", "degree") == "degree",
                                settings.get("eulerseq", "xyz"))
                del node.attrib["euler"]
                node.set("quat", " ".join(map(str, quat[[3, 0, 1, 2]])))
    return source, xml


def compile_scalar_template(asset, *, timestep, gravity, statics, integrator,
                            capture_visuals, capture_frames, free_objects=(), retain_bodies=False,
                            parsed_source=None, cpu=False, multi_dof_bodies=()):
    """Compile scalar asset declarations with their original source frames."""
    source, xml = read_articulation_source(asset) if parsed_source is None else parsed_source
    mjcf = xml.tag == "mujoco"
    if xml.tag != "robot" and not mjcf:
        raise NotImplementedError("autonomous PhyCore requires a scalar URDF or MJCF asset")
    if mjcf and (asset.floating or asset.urdf_xml is not None or asset.resource_roots):
        raise NotImplementedError("autonomous MJCF requires a fixed-base file without resource overrides")
    import_options = None if mjcf else take_compiler_options(xml)
    import_notes = []
    if mjcf:
        from ._mjcf_declarations import consume_observers, validate_keyframe_activations
        notes, keyframes = consume_observers(xml, asset.name)
        import_notes.extend(notes)
    else:
        import_notes.extend(consume_joint_controller_tags(xml, asset.name))
        consume_control_metadata(xml)
    display = (authored_visuals(xml, asset, import_options)
               if capture_visuals and import_options is not None and not import_options.discard_visual else None)
    extended = bool(
        mjcf
        # The native articulated importer does not build the separate generic
        # CCD table, whose fixed capacity is unrelated to PhyCore CPU storage.
        or len(xml.findall("joint")) + (6 if asset.floating else 0) > CUDA_DENSE_DOFS
        or asset.joint_motors
        or retain_bodies
        or not xml.findall("joint")
        or xml.findall("joint[@type='fixed']")
        or xml.findall("joint[@type='continuous']")
        or xml.findall(".//collision/geometry/mesh")
        or xml.findall("joint/mimic")
        or (not asset.floating and xml.findall("joint/dynamics"))
    )
    passive = {}
    floating = None
    mjcf_frames = ()
    imported_equalities = ImportedEqualities()
    sites = ()
    tendons = ()
    tendon_actuators = spatial_actuators = ()
    if mjcf:
        from ._phycore_mjcf import read_mjcf_articulation

        (model, mjcf_frames, armatures, sites, imported_equalities, tendons,
         tendon_actuators, spatial_actuators, display) = read_mjcf_articulation(asset, xml)
        validate_keyframe_activations(keyframes, (*tendon_actuators, *spatial_actuators), asset.name)
        robot = model
    if not extended:
        if any(geom.tag not in {"sphere", "box", "cylinder"}
               for geom in xml.findall(".//collision/geometry/*")):
            raise NotImplementedError("autonomous scalar URDF collisions require sphere, box or cylinder")
        compact_xml = deepcopy(xml) if asset.floating else xml
        if asset.floating:
            passive = _take_floating_passive(compact_xml)
        loader = load_floating_urdf if asset.floating else load_urdf
        try:
            robot = loader(asset.path, gravity=gravity, collapse_fixed_joints=False,
                           source=ET.tostring(compact_xml), depth_first=True)
        except _NonDiagonalLinkInertia:
            # PhyCore already accepts principal moments and an independent
            # inertia frame. Keep the untouched authored poses and passives.
            extended = True
            passive = {}
        else:
            floating = robot.model if asset.floating else None
            model = robot.model if floating is None else floating.children
    if extended and not mjcf:
        if asset.floating:
            _attributes(xml, {"name", "version"}, "floating URDF")
            _children(xml, {"link", "joint", "material"}, "floating URDF")
            if xml.get("version", "1.0") != "1.0":
                raise ValueError("floating URDF requires version 1.0")
        robot = model = read_fixed_articulation(asset, xml, import_options=import_options,
                                               multi_dof_bodies=multi_dof_bodies)
    if model is None:
        raise NotImplementedError("autonomous floating URDF requires scalar child joints")
    n = model.dof_count
    supplied = {row.name: row for row in asset.joints}
    if supplied.keys() - set(robot.joint_names):
        raise ValueError(f"{asset.name}: unknown autonomous joint inputs")
    if mjcf and "armature" not in dict(asset.joint_defaults):
        for name, armature in zip(robot.joint_names, armatures, strict=True):
            row = supplied.get(name, NativeJointInput(name))
            if row.armature is None:
                supplied[name] = replace(row, armature=armature)
    followers = {row[1] for row in robot.relations} if extended else set()
    if followers and not asset.prepare_follower_drives:
        raise NotImplementedError("autonomous mimic requires prepared follower drives")
    from .phycore_actuators import JOINT_TRANSMISSIONS

    if asset.joint_motors:
        from .phycore_actuators import urdf_joint_motors

        if mjcf:
            raise ValueError("joint_motors requires URDF")
        spatial_actuators = urdf_joint_motors(asset, robot.joint_names, followers, supplied)
    native_axes = {row.target for row in spatial_actuators if row.transmission in JOINT_TRANSMISSIONS}
    joints = tuple(_resolved_joint(asset, robot, i, supplied.get(name), follower=name in followers,
                                  native_actuated=f"{asset.name}::{name}" in native_axes,
                                  passive=passive.get(name, (None, None)))
                   for i, name in enumerate(robot.joint_names))
    joints, independent, target_bindings, mimic = _bind_mimic(robot, supplied, joints)
    limits = tuple((j.lower_limit, j.upper_limit, j.velocity_limit) for j in joints)
    joint_names = tuple(asset.name + "::" + joint.name for joint in joints)
    source_hash = sha256(source).hexdigest()
    if extended:
        bodies = tuple(body.name for body in model.bodies)
        links = tuple(body.split("::", 1)[1] for body in bodies)
        robot_geoms = model.geometries
    else:
        links = (robot.root_link, *robot.link_names)
        bodies = tuple(f"{asset.name}::{link}" for link in links)
        robot_geoms = tuple(sorted(_robot_geometries(robot, asset), key=lambda item: item[1]))
    geoms = tuple((shape.name, 0, shape.kind, shape.size, shape.position, shape.orientation_xyzw,
                   shape.friction, shape.contact_dim, *((None,) if extended else ()))
                  for shape in statics) + robot_geoms
    scene_bodies = bodies + tuple(shape.name for shape in free_objects)
    free_parts = tuple((i, shape) for i, body in enumerate(free_objects)
                       for shape in local_shapes(body))
    free_geoms = tuple((shape.name, len(bodies) + 1 + i, shape.kind, shape.size, shape.position,
                        shape.orientation_xyzw, shape.friction, shape.contact_dim,
                        *((None,) if extended else ()))
                       for i, shape in free_parts)
    scene_geoms = geoms + free_geoms
    if (len(set(scene_bodies)) != len(scene_bodies)
            or len({g[0] for g in scene_geoms}) != len(scene_geoms)):
        raise ValueError("duplicate autonomous geometry name")
    rows = []
    counts = [0] * (len(scene_bodies) + 1)
    names = (None, *scene_bodies)
    for index, geom in enumerate(scene_geoms):
        geom_name, body = geom[:2]
        rows.append(SourceGeometry(CollisionKey(0, body, counts[body]), index,
                                   names[body], geom_name, body))
        counts[body] += 1
    mesh_identities = tuple(sha256(item.visual.vertices.tobytes() + item.visual.triangles.tobytes()).hexdigest()
                            for item in model.meshes) if extended else ()
    identity_inputs = ("phymeo-scalar-v1", source_hash, asset.name, scene_geoms, mesh_identities,
                       tuple(shape_identity(part) for _, part in free_parts))
    surfaces = tuple(shape_identity(shape) for shape in statics if shape.mesh is not None)
    identity = _digest(identity_inputs + ((surfaces,) if surfaces else ()))
    collision = CollisionSourceMapping(identity, asset.name, 0, tuple(rows), ())
    if mjcf:
        from ._phycore_mjcf import joint_constraint

        elements = {node.get("name"): node for node in xml.findall(".//worldbody//joint")}
        constraints = tuple(joint_constraint(elements[row.name], row.limit_ke, row.limit_kd,
                                             native_default=asset.source_format != "usd") for row in joints)
    else:
        constraints = tuple(JointConstraint.from_gains(row.limit_ke, row.limit_kd) for row in joints)
    compilation = ScalarCompilation(
        model, (asset.position, asset.orientation_xyzw), joint_names, joints,
        asset.self_collision, limits, geoms, collision, float(timestep), tuple(gravity), integrator,
        floating, bodies[0] if asset.floating else None,
        tuple((shape, *_mass_and_inertia(shape)) for shape in free_objects),
        mimic,
        _static_geom_frames(geoms, model, asset),
        static_shapes=statics, constraints=constraints,
        imported_equalities=imported_equalities,
        sites=sites,
        tendons=tendons,
        tendon_actuators=tendon_actuators,
        spatial_actuators=spatial_actuators,
    )
    j0, q0, v0 = compilation.scalar_offsets
    root_bindings = ((asset.name + "::free", 0, 0, 0, None),) if asset.floating else ()
    root_dimensions = ((7, 6),) if asset.floating else ()
    root_com = (0., 0., 0.) if floating is None else tuple(floating.root_com_m)
    if extended:
        com = tuple(body.com for body in model.bodies)
        joint_frames = mjcf_frames
        if not mjcf:
            source_joints = {row.find("child").attrib["link"]: row for row in xml.findall("joint")}
            joint_frames = tuple(
                NativeJointFrame(asset.name, source_joints[link].attrib["name"],
                                 ("revolute" if source_joints[link].attrib["type"] == "continuous"
                                  else source_joints[link].attrib["type"]), names[body.parent], body.name,
                                 (*body.position, *body.rotation), (0., 0., 0., 0., 0., 0., 1.),
                                 None if body.dof < 0 else model.joint_axis[body.dof])
                for link, body in zip(links[1:], model.bodies[1:], strict=True)
            )
    else:
        com = (root_com, *map(tuple, model.com))
        joint_frames = tuple(NativeJointFrame(
            asset.name, row.name, model.joint_types[i], bodies[model.parents[i] + 1], bodies[i + 1],
            (*model.joint_position[i], *model.joint_orientation[i]),
            (0., 0., 0., 0., 0., 0., 1.), tuple(model.joint_axis[i]),
        ) for i, row in enumerate(joints))
    frames = NativeFrameMetadata(
        tuple(zip(scene_bodies, (*com, *(getattr(body, "com", (0., 0., 0.))
                                        for body in free_objects)), strict=True)),
        joint_frames,
        urdf_roots=() if mjcf else ((asset.name, bodies[0], 7 if asset.floating else 0,
                                      6 if asset.floating else 0),),
    )
    authored_bodies = set() if display is None else {item.body for item in display.instances}
    hidden_geoms = {shape.name for _, shape in free_parts if not shape.visible}
    visuals = VisualScene(
        tuple(visual_instance(shape, None) for shape in statics if shape.visible) + tuple(
        VisualInstance(g[0], names[g[1]], g[2], () if g[2] == "mesh" else g[3], g[4], g[5],
                       (.5, .5, .5, 1.), mesh=g[0] if g[2] == "mesh" else None)
        for g in scene_geoms[len(statics):]
        if names[g[1]] not in authored_bodies and g[0] not in hidden_geoms
    ) + (() if display is None else display.instances),
        (tuple(item.visual for item in model.meshes) if extended and not mjcf else ())
        + tuple(visual_mesh(shape) for shape in statics if shape.mesh is not None and shape.visible)
        + tuple(part.mesh.visual for _, part in free_parts if part.mesh is not None and part.visible)
        + (() if display is None else display.meshes)) if capture_visuals else None
    diagnostics = tuple(import_notes) + (model.diagnostics if extended else ()) + tuple(
        f"initial_position_outside_limit: {name}: {row.position} outside {bound[:2]}; unchanged"
        for name, row, bound in zip(joint_names, joints, limits, strict=True)
        if bound[0] is not None and not bound[0] <= row.position <= bound[1]
    ) + tuple(
        f"{name}: velocity_limit={row.velocity_limit} bounds the servo target; native solver does not clamp velocity"
        for name, row in zip(joint_names, joints, strict=True)
        if row.velocity_limit is not None
    )
    body_bindings = tuple((name, i + 1) for i, name in enumerate(scene_bodies))
    if mjcf:
        compilation = replace(compilation, **compilation.bind_equalities(body_bindings))
    return NativeTemplate(
        compilation, None,
        root_bindings + tuple((name, j0+i, q0+i, v0+i, i) for i, name in enumerate(joint_names))
        + tuple((shape.name + "::free", j0 + n + i, q0 + n + 7*i, v0 + n + 6*i, None)
                for i, shape in enumerate(free_objects)),
        body_bindings,
        tuple((geom[0], i) for i, geom in enumerate(scene_geoms)), ((asset.name, asset.path, asset.source_digest or source_hash),),
        qualification=f"native {'floating' if asset.floating else 'fixed-base'} PhyCore {integrator}",
        joint_dimensions=root_dimensions + ((1, 1),) * n + ((7, 6),) * len(free_objects),
        scalar_controls=tuple((joint_names[i], i, joints[i].kp, joints[i].kd,
                               joints[i].target_position, joints[i].target_velocity) for i in independent),
        target_bindings=tuple((name, *binding) for name, binding in zip(joint_names, target_bindings, strict=True)),
        follower_drives=tuple((name, i, *binding, joints[i].kp, joints[i].kd)
                              for i, (name, binding) in enumerate(zip(joint_names, target_bindings, strict=True))
                              if i not in independent),
        joint_limits=tuple((name, *bound) for name, bound in zip(joint_names, limits, strict=True)),
        import_diagnostics=diagnostics,
        asset_identities=(NativeAssetIdentity(asset.name, asset.source_format or ("mjcf" if mjcf else "urdf"), robot.name, tuple(
            (source_name, name, i + 1) for i, (source_name, name) in enumerate(zip(links, bodies, strict=True))
        )),),
        frame_metadata=frames if capture_frames else None, visual_scene=visuals,
    )
