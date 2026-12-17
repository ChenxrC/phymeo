"""Compile Stage joint trees into native joint and coordinate rows."""

from dataclasses import dataclass, replace

import numpy as np

from ..dynamics.rotation import matrix_quaternion, quaternion_matrix
from .authored_shapes import local_shapes
from .native_frames import NativeJointFrame
from .phycore_actuators import (
    JOINT_TRANSMISSIONS,
    bind_tendon_actuators,
    require_actuator_input_contracts,
)
from .phycore_equalities import ImportedEqualities, bind_kinematic_equalities
from .phycore_tendons import (
    add_tendon_armature,
    reference_tendon_parameters,
    reference_tendon_paths,
)
from .primitive_phycore import (
    PrimitiveCompilation,
    _compile_body_equalities,
    _geometry_input,
    _wxyz,
    body_equality_arguments,
    native_contact_arguments,
    native_exclusion_arguments,
    require_rounded_primitives,
)


@dataclass(frozen=True)
class StageJoint:
    @staticmethod
    def scalar_axis(kind, axis, *, limit_lower=None, limit_upper=None, limit_ke=None,
                    limit_kd=None, armature=0., friction=0.):
        """Lower authored physical gains only after the joint tree has its inertia."""
        from .._joint_constraints import JointConstraint

        low = -1.e10 if limit_lower is None else limit_lower
        high = 1.e10 if limit_upper is None else limit_upper
        if not np.isfinite((low, high)).all() or low > high or max(abs(low), abs(high)) > float(np.finfo(np.float32).max):
            raise ValueError("invalid scalar position limits")
        if low < high and np.float32(low) == np.float32(high):
            raise ValueError("distinct scalar limits collapse in FP32")
        limits = None if low <= -1.e10 and high >= 1.e10 else (low, high)
        spec = JointConstraint.from_gains(limit_ke, limit_kd)
        return kind, axis, limits, armature, friction, spec

    name: str
    kind: str
    child: str
    parent_anchor: tuple
    child_anchor: tuple
    axes: tuple
    position: tuple
    velocity: tuple
    parent: str | None = None
    filter_parent: bool = True


@dataclass(frozen=True)
class StageJointCompilation(PrimitiveCompilation):
    native_joints: tuple = ()
    qpos: tuple = ()
    initial_qpos: tuple = ()
    mocap_ids: tuple = ()
    qvel: tuple = ()
    inverse_weights: tuple = ()
    mean_inertia: float = 1.
    free_rows: tuple = ()
    body_parents: tuple = ()
    parent_filters: tuple = ()
    no_self_groups: tuple = ()
    fixed_geom_poses: tuple = ()
    imported_equalities: ImportedEqualities = ImportedEqualities()
    sites: tuple = ()
    site_rows: tuple = ()
    joint_equalities: tuple = ()
    joint_equality_names: tuple = ()
    keyframe_reset: object = None
    spatial_actuators: tuple = ()
    actuator_rows: tuple = ()
    actuator_acceleration: tuple = ()
    tendons: tuple = ()
    tendon_actuators: tuple = ()
    tendon_rows: tuple = ()
    tendon_equalities: tuple = ()
    tendon_equality_names: tuple = ()
    joints: tuple = ()
    joint_names: tuple = ()
    managed_indices: tuple = ()
    managed_acceleration: tuple = ()
    mimic: tuple = ()

    @property
    def imported_actuators(self):
        return self.tendon_actuators + self.spatial_actuators

    @property
    def imported_actuator_offset(self):
        return len(self.joints)

    @property
    def free_bindings(self):
        return self.free_rows

    def upload_model(self, frontend):
        require_actuator_input_contracts(frontend, self.imported_actuators)
        if getattr(frontend, "STAGE_JOINT_INPUT_CONTRACT", None) != 7:
            raise ValueError("PhyCore Stage joint input contract v7 is required")
        require_rounded_primitives(frontend, (
            s.kind for s in (*self.statics, *(p for b in self.bodies for p in local_shapes(b)))
        ))
        meshes = {}
        return frontend.put_stage_joint_model(
            tuple(frontend.JointTreeBody(
                body.position, _wxyz(body.orientation_xyzw), mass, inertia,
                getattr(body, "com", (0., 0., 0.)),
                _wxyz(getattr(body, "inertia_rotation_xyzw", (0., 0., 0., 1.))),
                tuple(_geometry_input(frontend, part, meshes) for part in local_shapes(body)),
            ) for body, mass, inertia in zip(self.bodies, self.mass, self.principal_inertia, strict=True)),
            tuple(_geometry_input(frontend, shape, meshes) for shape in self.statics),
            self.native_joints, self.qpos, self.inverse_weights, self.mean_inertia,
            timestep=self.timestep, gravity=self.gravity, integrator=self.integrator,
            **({"mocap_ids": self.mocap_ids} if self.mocap_ids else {}),
            body_parents=self.body_parents, parent_filters=self.parent_filters,
            no_self_groups=self.no_self_groups,
            sites=self.site_rows, spatial_actuators=self.actuator_rows,
            actuator_acceleration=self.actuator_acceleration,
            joint_equalities=self.joint_equalities,
            tendons=self.tendon_rows, tendon_equalities=self.tendon_equalities,
            tendon_actuators=bind_tendon_actuators(frontend, self.tendon_actuators, self.tendons),
            managed_drives=tuple((joint, row, acc) for (joint, _, _), row, acc in
                                 zip(self.managed_indices, self.joints, self.managed_acceleration, strict=True)),
            mimic=self.mimic,
            **body_equality_arguments(frontend, self.weld_rows, self.connect_rows),
            **native_contact_arguments(frontend, self.geom_contacts, self.contact_pairs),
            **native_exclusion_arguments(frontend, self.excluded_geom_pairs),
        )

    def initial_coordinates(self):
        return self.initial_qpos, self.qvel

    def create_initial_bank(self, frontend, model, **capacity):
        forces = [0.] * len(self.qvel)
        for (_, _, dof), row in zip(self.managed_indices, self.joints, strict=True):
            forces[dof] = row.applied_force
        from .native_assembly import bounded_velocity_target

        ctrl = tuple(row.kp * row.target_position + row.kd * bounded_velocity_target(
            row.target_velocity, row.velocity_limit) for row in self.joints)
        return frontend.make_primitive_data(
            model, self.initial_qpos, tuple(position for _, position, _ in self.fixed_geom_poses),
            tuple(rotation for _, _, rotation in self.fixed_geom_poses), qvel=self.qvel,
            static_geom_ids=tuple(geom for geom, _, _ in self.fixed_geom_poses),
            ctrl=(*ctrl, *((0.,) * len(self.imported_actuators))),
            generalized_force=forces, **capacity,
            **({"keyframe_reset": self.keyframe_reset} if self.keyframe_reset is not None else {}),
        )


def _reference_joint(body, joint):
    p1, p2 = np.asarray(joint.parent_anchor[:3]), np.asarray(joint.child_anchor[:3])
    r1, r2 = quaternion_matrix(np.asarray([joint.parent_anchor[3:], joint.child_anchor[3:]]))
    rotation = r1 @ r2.T
    body = replace(body, position=tuple(p1 - rotation @ p2),
                   orientation_xyzw=tuple(matrix_quaternion(rotation)))
    return body, r2


def order_stage_bodies(bodies, joints):
    """Keep each articulated subtree in native depth-first order."""
    names = {body.name: body for body in bodies}
    if len(names) != len(bodies):
        raise ValueError("duplicate primitive identity")
    parents = {}
    for joint in joints:
        if (joint.child in parents or (joint.child not in names and "::" not in joint.child)
                or (joint.parent is not None and joint.parent not in names and "::" not in joint.parent)):
            raise ValueError("Stage joints require distinct authored bodies or compiled robot link endpoints")
        parents[joint.child] = joint.parent
    children = {None: []}
    for body in bodies:
        parent = parents.get(body.name)
        children.setdefault(parent if parent in names else None, []).append(body)
    ordered = []
    remaining = children[None][::-1]
    while remaining:
        body = remaining.pop()
        ordered.append(body)
        remaining.extend(reversed(children.get(body.name, ())))
    if len(ordered) != len(bodies):
        raise ValueError("Stage joint tree contains a cycle")
    return tuple(ordered)


def _simple_translation(body, axes):
    """A sliding body whose joint anchors and inertial frame coincide with its origin."""
    com = getattr(body, "com", (0., 0., 0.))
    quat = getattr(body, "inertia_rotation_xyzw", (0., 0., 0., 1.))
    return (bool(axes) and np.max(np.abs(com)) < 1e-14 and np.max(np.abs(quat[:3])) < 1e-14
            and all(kind == "slide" and np.max(np.abs(anchor)) < 1e-14
                    and np.count_nonzero(np.abs(axis) > 1e-14) == 1 for anchor, kind, axis, _ in axes))


def tree_reference(compilation, fixed_joints=None):
    """Compute reference inertia using the native DOF order, including unmanaged axes."""
    nv = len(compilation.qvel)
    joint_axes = [[] for _ in compilation.bodies]
    for body_id, kind, anchor, axis, _, armature, *_ in compilation.native_joints:
        if kind == "free":
            axes = [("free_slide", direction) for direction in np.eye(3)]
            axes.extend(("hinge", direction) for direction in np.eye(3))
        elif kind == "ball":
            axes = [("hinge", direction) for direction in np.eye(3)]
        else:
            axes = [(kind, axis)]
        joint_axes[body_id - 1].extend(
            (anchor, coordinate, direction, inertia)
            for (coordinate, direction), inertia in zip(
                axes, armature or (0.,) * len(axes), strict=True,
            )
        )
    matrix = np.zeros((nv, nv))
    rotations = [np.eye(3)]
    origins = [np.zeros(3)]
    moving_axes = [()]
    jacobians = []
    rest = {None: (origins[0], rotations[0], 0)}
    fixed_geoms = [
        (i, shape.position, quaternion_matrix(np.asarray([shape.orientation_xyzw]))[0])
        for i, shape in enumerate(compilation.statics)
    ]
    geom_id = len(fixed_geoms)
    column = 0
    parents_with_children = set(compilation.body_parents)
    has_tendon_inertia = any(t.armature for t in compilation.tendons)
    simple_translations = []
    for body_id, (body, mass, inertia, parent, axes) in enumerate(zip(
        compilation.bodies, compilation.mass, compilation.principal_inertia,
        compilation.body_parents, joint_axes, strict=True,
    ), 1):
        relative = quaternion_matrix(np.asarray([body.orientation_xyzw]))[0]
        rotation = rotations[parent] @ relative
        origin = origins[parent] + rotations[parent] @ body.position
        center = origin + rotation @ getattr(body, "com", (0., 0., 0.))
        rotations.append(rotation)
        origins.append(origin)
        inherited = list(moving_axes[parent])
        rest[body.name] = (origin, rotation, body_id)
        # Simple translating leaves use inverse body mass for constraint
        # regularization. Keep inv(M) itself for actual actuator accelerations.
        fixed_root = parent == 0 or (compilation.body_parents[parent - 1] == 0 and not joint_axes[parent - 1])
        if (fixed_root and body_id not in parents_with_children and mass > 0 and not has_tendon_inertia
                and _simple_translation(body, axes)):
            simple_translations.append((body_id - 1, slice(column, column + len(axes)), 1. / max(mass, 1e-15)))
        for anchor, kind, axis, armature in axes:
            # FREE translations use world coordinates. Every rotation is
            # resolved in the zero joint configuration before building J.
            direction = np.asarray(axis) if kind == "free_slide" else rotation @ axis
            inherited.append((column, kind, direction, origin + rotation @ anchor))
            matrix[column, column] += armature
            column += 1
        moving_axes.append(tuple(inherited))
        for part in local_shapes(body):
            if not inherited:
                fixed_geoms.append((
                    geom_id, origin + rotation @ part.position,
                    rotation @ quaternion_matrix(np.asarray([part.orientation_xyzw]))[0],
                ))
            geom_id += 1
        linear = np.zeros((3, nv))
        angular = np.zeros_like(linear)
        for index, kind, direction, joint_origin in inherited:
            if kind in ("slide", "free_slide"):
                linear[:, index] = direction
            else:
                linear[:, index] = np.cross(direction, center - joint_origin)
                angular[:, index] = direction
        basis = rotation @ quaternion_matrix(np.asarray([
            getattr(body, "inertia_rotation_xyzw", (0., 0., 0., 1.))
        ]))[0]
        tensor = (basis * inertia) @ basis.T
        matrix += mass * linear.T @ linear + angular.T @ tensor @ angular
        jacobians.append((linear, angular))
    tendon_paths = ()
    if compilation.tendons:
        geometry = [
            (part.name, index, part.kind, part.size, part.position, part.orientation_xyzw)
            for index, parts in enumerate((compilation.statics, *(local_shapes(body) for body in compilation.bodies)))
            for part in parts
        ]
        linear, angular = zip(*jacobians, strict=True)
        tendon_paths = reference_tendon_paths(
            compilation.tendons, compilation.bodies, fixed_joints, compilation.sites, geometry,
            origins, rotations, linear, angular,
        )
        add_tendon_armature(matrix, tendon_paths)
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Stage joint axes have singular reference inertia") from exc
    inverse = np.linalg.inv(matrix)
    pairs = [tuple(float(np.sum((jacobian @ inverse) * jacobian) / 3)
                   for jacobian in body_jacobians) for body_jacobians in jacobians]
    dof_weights = inverse.diagonal().copy()
    for body, dofs, weight in simple_translations:
        pairs[body] = (weight, 0.)
        dof_weights[dofs] = weight
    return inverse, (tuple(dof_weights), tuple(pairs)), float(np.trace(matrix)), fixed_geoms, tendon_paths, rest


def prepare_tree_reference(compilation, welds=(), connects=(), *,
                           joint_equalities=(), scalar_joint_ids=None, fixed_joints=None):
    inverse, weights, trace, fixed_geoms, tendon_paths, rest = tree_reference(compilation, fixed_joints)
    imported = compilation.imported_equalities
    site_ids = {name: i for i, (name, *_) in enumerate(compilation.sites)}
    tendon_ids = {row.name: i for i, row in enumerate(compilation.tendons)}
    tendon_names = tuple(row[0] for row in imported.tendons)
    tendon_equalities = tuple((tendon_ids[first], tendon_ids.get(second, -1), *data)
                              for _, first, second, *data in imported.tendons)
    equality_rows = bind_kinematic_equalities(
        _compile_body_equalities(welds, connects, rest), (*joint_equalities, *imported.joints),
        imported.sites, scalar_joint_ids or {}, site_ids, extra_names=tendon_names,
    )
    return replace(
        compilation, inverse_weights=weights,
        mean_inertia=trace, fixed_geom_poses=tuple(fixed_geoms),
        actuator_acceleration=_reference_actuator_acceleration(compilation, inverse),
        managed_acceleration=tuple(float(np.linalg.norm(inverse[:, dof]))
                                   for _, _, dof in compilation.managed_indices),
        tendon_rows=reference_tendon_parameters(tendon_paths, inverse),
        tendon_equalities=tendon_equalities, tendon_equality_names=tendon_names,
        **equality_rows,
    )


def _reference_actuator_acceleration(compilation, inverse):
    if not compilation.actuator_rows:
        return ()
    address = []
    qpos = dof = 0
    for _, kind, *_ in compilation.native_joints:
        width = 6 if kind == "free" else 3 if kind == "ball" else 1
        address.append((kind, qpos, dof, width))
        qpos += width + int(kind in {"free", "ball"})
        dof += width
    acceleration = []
    for transmission, target, _, gear, *_ in compilation.actuator_rows:
        if transmission not in JOINT_TRANSMISSIONS:
            acceleration.append(0.)
            continue
        kind, qpos, dof, width = address[target]
        moment = np.asarray(gear[:width])
        if kind == "free" and transmission == "jointinparent":
            w, x, y, z = compilation.qpos[qpos + 3:qpos + 7]
            rotation = quaternion_matrix(np.asarray([[x, y, z, w]]))[0]
            moment[3:] = rotation.T @ moment[3:]
        acceleration.append(float(np.linalg.norm(inverse[:, dof:dof + width] @ moment)))
    return tuple(acceleration)


def free_joint_row(body_id, *, constraint=None):
    params = () if constraint is None else (constraint,)
    return (body_id, "free", (0., 0., 0.), (0., 0., 1.), None, (), (), params, (0.,) * 6)


def lower_stage_joint(body, body_id, joint):
    """Lower one authored joint at the body's assigned native index."""
    if joint.kind == "free":
        if joint.parent is not None:
            raise ValueError(f"{joint.name}: free joints require a world parent")
        if joint.parent_anchor != (0., 0., 0., 0., 0., 0., 1.) or joint.child_anchor != joint.parent_anchor:
            raise ValueError(f"{joint.name}: free joints require identity anchors")
        reference = (*body.position, *_wxyz(body.orientation_xyzw))
        initial = (*joint.position[:3], *_wxyz(joint.position[3:])) if joint.position else reference
        frame = NativeJointFrame("", joint.name, "free", "world", body.name,
                                 joint.parent_anchor, joint.child_anchor, None, (3, 3), (),
                                 parent_is_world=True)
        return body, (free_joint_row(body_id),), reference, initial, joint.velocity or (0.,) * 6, frame
    body, joint_rotation = _reference_joint(body, joint)
    anchor = joint.child_anchor[:3]
    if joint.kind == "ball":
        reference = (1., 0., 0., 0.)
        initial = _wxyz(joint.position) if joint.position else reference
        rows = ((body_id, "ball", anchor, tuple(joint_rotation[:, 0]), None,
                 (0.,) * 3, (0.,) * 3, (None,) * 3, (0.,) * 3),)
        linear_count, dof_count = 0, 3
    else:
        rows = tuple(
            (body_id, kind, anchor, tuple(joint_rotation @ axis), limits,
             (armature,), (friction,), (constraint,), (0.,))
            for kind, axis, limits, armature, friction, constraint in joint.axes
        )
        dof_count = len(rows)
        linear_count = sum(row[1] == "slide" for row in rows)
        reference = (0.,) * dof_count
        initial = joint.position or reference
    frame = NativeJointFrame(
        "", joint.name, joint.kind, joint.parent or "world", body.name,
        joint.parent_anchor, joint.child_anchor, None,
        (linear_count, dof_count - linear_count), tuple(row[1] for row in joint.axes),
        parent_is_world=joint.parent is None,
    )
    return body, rows, reference, initial, joint.velocity or (0.,) * dof_count, frame
