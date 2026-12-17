"""Autonomous MJCF lowering for native quaternion and multi-joint body coordinates."""

from dataclasses import replace
from hashlib import sha256

import numpy as np

from .._joint_constraints import JointConstraint
from ..dynamics.rotation import matrix_quaternion, quaternion_matrix
from ..geometry.visual import VisualScene
from ._mjcf_geometry import MjcfGeometry
from ._phycore_mjcf import (
    _autolimits,
    _equalities,
    _inertia,
    _nonnegative,
    _pose,
    _read_joint,
    _structure,
    joint_constraint,
    read_site,
)
from ._robot_asset import unit_axis
from ._robot_xml import _attributes, _child, _children, _name, _number, _numbers
from .authored_shapes import NativeCompoundBody
from .native_assembly import NativeAssetIdentity, NativeJointInput, NativeStaticShape
from .native_frames import NativeJointFrame
from .phycore_actuators import bind_target_actuators, read_mjcf_actuators
from .phycore_equalities import ImportedEqualities
from .phycore_options import resolve_jacobian
from .phycore_tendons import read_mjcf_tendons
from .primitive_phycore import _wxyz, build_primitive_template
from .scalar_phycore import compile_scalar_template
from .stage_joint_phycore import (
    StageJointCompilation,
    free_joint_row,
    lower_stage_joint,
    prepare_tree_reference,
)
from .urdf_import_options import consume_joint_controller_tags

_ZERO = (0., 0., 0.)
_IDENTITY = (0., 0., 0., 1.)
_WIDTHS = {"free": (7, 6), "ball": (4, 3), "slide": (1, 1), "hinge": (1, 1)}
_KINDS = {"free": "free", "ball": "ball", "slide": "prismatic", "hinge": "revolute"}


def _joint_nodes(body):
    return tuple(element for element in body if element.tag in {"joint", "freejoint"})


def uses_mjcf_joint_tree(xml):
    if xml.tag != "mujoco":
        return False
    if xml.find("asset/hfield") is not None:
        return True
    if xml.find("worldbody//body[@mocap='true']") is not None:
        return True
    if not any(_joint_nodes(b) for b in xml.findall("worldbody//body")):
        return True
    return any(
        len(nodes) > 1 or any(
            joint.tag == "freejoint" or joint.get("type") in {"ball", "free"}
            or (joint.get("type") == "slide" and (joint.get("limited") == "false" or "range" not in joint.attrib))
            or any(float(value) for value in joint.get("pos", "").split())
            for joint in nodes
        )
        for body in xml.findall("worldbody//body") for nodes in (_joint_nodes(body),)
    )


def _planar_joints(xml):
    """Two translations in the plane followed by rotation about its normal."""
    rows = {}
    for joint in xml.findall("joint[@type='planar']"):
        name = _name(joint, "name", "planar joint")
        _attributes(joint, {"name", "type"}, name)
        _children(joint, {"origin", "parent", "child", "axis", "limit", "dynamics"}, name)
        axis = _child(joint, "axis", name, required=False)
        normal = (1., 0., 0.)
        if axis is not None:
            _attributes(axis, {"xyz"}, name)
            _children(axis, set(), name)
            normal = unit_axis(_numbers(axis, "xyz", 3, name), name)
        helper = (1., 0., 0.) if np.allclose(np.abs(normal), (0., 1., 0.)) else (0., 1., 0.)
        u = unit_axis(np.cross(helper, normal), name)
        axes = (tuple(u), tuple(np.cross(normal, u)), tuple(normal))
        limit = _child(joint, "limit", name, required=False)
        bounds = None
        effort = velocity = 0.
        if limit is not None:
            _attributes(limit, {"lower", "upper", "velocity", "effort"}, name)
            _children(limit, set(), name)
            effort = _nonnegative(limit, "effort", name, 0.)
            velocity = _nonnegative(limit, "velocity", name, 0.)
            if "lower" in limit.attrib or "upper" in limit.attrib:
                bounds = (_number(limit, "lower", name), _number(limit, "upper", name))
                if bounds[0] > bounds[1]:
                    raise ValueError(f"{name}: reversed planar joint limits")
        dynamics = _child(joint, "dynamics", name, required=False)
        if dynamics is not None:
            _attributes(dynamics, {"damping", "friction"}, name)
            _children(dynamics, set(), name)
        damping, friction = (0. if dynamics is None or key not in dynamics.attrib
                             else _number(dynamics, key, name) for key in ("damping", "friction"))
        if min(damping, friction) < 0:
            raise ValueError(f"{name}: negative planar joint damping or friction")
        child = _name(_child(joint, "child", name), "link", name)
        rows[child] = (name, axes, bounds, damping, friction, effort, velocity)
    return rows


def read_mjcf_tree_catalog(root):
    world, angle = _structure(root)
    autolimits = _autolimits(root)
    rows = []
    for body in world.iter("body"):
        for element in _joint_nodes(body):
            name, kind, _, _, bounds, *_ = _read_joint(element, angle, autolimits)
            rows.append((name, _KINDS[kind], *(bounds or (-np.inf, np.inf))))
    if len({row[0] for row in rows}) != len(rows):
        raise ValueError("duplicate MJCF joint name")
    return tuple(rows)


def compile_joint_tree_scene(assets, sources, *, statics, authored_bodies, stage_joints,
                             timestep, gravity, integrator, capture_visuals, capture_frames,
                             solver_options, world_gravity, welds, connects, joint_equalities, cpu=False):
    """Build one native tree from imported assets and ordered authored bodies."""
    bodies, parents, filters, groups = [], [], [], [0]
    native, qpos, qvel, bindings, widths, frames, free = [], [], [], [], [], [], []
    identities, asset_sources, imported_equalities = [], [], []
    mocap_ids = []
    sites, actuators, tendons, tendon_actuators = [], [], [], []
    managed, managed_names, managed_indices, mimic = [], [], [], []
    controls, targets, followers, limits, diagnostics, visuals = [], [], [], [], [], []
    mjcf_visuals = []
    statics = list(statics)
    welds, connects = list(welds), list(connects)

    joints_by_child = {joint.child: joint for joint in stage_joints}
    authored_children = {}
    authored_initial = {}
    named_free = {joint.name for joint in stage_joints if joint.kind == "free"}
    urdf_roots = []
    axis_controls = {}
    imports = tuple(enumerate(zip(assets, sources, strict=True), 1))
    assets_by_name = {asset.name: (group, (asset, source)) for group, (asset, source) in imports}
    body_offsets = {}
    imported_count = 0
    for _, (asset, (_, xml)) in imports:
        body_offsets[asset.name] = imported_count
        # Keep unnamed MJCF geometry identities in source order when mounting reorders bodies.
        imported_count += len(xml.findall("link" if xml.tag == "robot" else "worldbody//body"))
    authored_names = {body.name for body in authored_bodies}
    attached_assets, attachments = set(), {}
    for joint in stage_joints:
        if joint.child in authored_names:
            continue
        asset_name, _, _ = joint.child.partition("::")
        if asset_name not in assets_by_name or asset_name in attached_assets:
            raise ValueError(f"{joint.name}: expected one Stage attachment per imported asset root")
        attached_assets.add(asset_name)
        attachments.setdefault(joint.parent, []).append((assets_by_name[asset_name], joint))
    for body in authored_bodies:
        joint = joints_by_child.get(body.name)
        parent = joint.parent if joint is not None else None
        authored_children.setdefault(parent, []).append(body)

    def lower_attachment(body, body_id, joint):
        body, rows, reference, initial, velocity, frame = lower_stage_joint(body, body_id, joint)
        bindings.append((joint.name, len(native) if rows else -1, len(qpos), len(qvel), None))
        widths.append((len(reference), len(velocity)))
        if joint.kind == "free":
            free.append((body.name, body_id, len(qpos), len(qvel), getattr(body, "com", _ZERO)))
        authored_initial[len(qpos)] = initial
        qpos.extend(reference)
        qvel.extend(velocity)
        native.extend(rows)
        frames.append(frame)
        return body

    def append_children(parent_name, parent_id):
        # Native sparse subtree DOFs must stay contiguous after mounting a payload.
        for body in authored_children.pop(parent_name, ()):
            body_id = len(bodies) + 1
            joint = joints_by_child.get(body.name)
            parents.append(parent_id)
            groups.append(0)
            if joint is None:
                filters.append(False)
                bindings.append((body.name + "::free", len(native), len(qpos), len(qvel), None))
                widths.append((7, 6))
                free.append((body.name, body_id, len(qpos), len(qvel), getattr(body, "com", _ZERO)))
                qpos.extend((*body.position, *_wxyz(body.orientation_xyzw)))
                qvel.extend((0.,) * 6)
                native.append(free_joint_row(body_id))
            else:
                body = lower_attachment(body, body_id, joint)
                filters.append(joint.filter_parent and parent_id != 0)
            bodies.append(body)
            append_children(body.name, body_id)
        for (group, (asset, (source, xml))), joint in attachments.pop(parent_name, ()):
            append_asset(asset, source, xml, group, mount=joint, parent_id=parent_id)

    initial_coordinates = {asset.name: dict((n, (q, v)) for n, q, v in asset.joint_coordinates)
                           for asset in assets}

    def append_urdf(asset, source, xml, group, mount, parent_id):
        diagnostics.extend(consume_joint_controller_tags(xml, asset.name))
        planar = _planar_joints(xml)
        floating = {}
        for joint in xml.findall("joint[@type='floating']"):
            name = _name(joint, "name", "floating joint")
            _attributes(joint, {"name", "type"}, name)
            _children(joint, {"parent", "child", "origin", "limit", "dynamics"}, name)
            limit = _child(joint, "limit", name, required=False)
            if limit is not None:
                if "lower" in limit.attrib or "upper" in limit.attrib:
                    raise ValueError(f"{name}: scalar position limits cannot bound a floating joint")
                _attributes(limit, {"effort", "velocity"}, name)
                _children(limit, set(), name)
                # URDF ratings describe motors; a passive floating joint has no motor.
                for key in limit.attrib:
                    _nonnegative(limit, key, name, 0.)
            dynamics = _child(joint, "dynamics", name, required=False)
            damping = friction = 0.
            if dynamics is not None:
                _attributes(dynamics, {"damping", "friction"}, name)
                _children(dynamics, set(), name)
                damping = _nonnegative(dynamics, "damping", name, 0.)
                friction = _nonnegative(dynamics, "friction", name, 0.)
            floating[_name(_child(joint, "child", name), "link", name)] = (name, damping, friction)
        planar_names = {row[0] for row in planar.values()}
        planar_inputs = {j.name: j for j in asset.joints if j.name in planar_names}
        scalar_asset = replace(asset, joints=tuple(j for j in asset.joints if j.name not in planar_names))
        piece = compile_scalar_template(
            scalar_asset, timestep=timestep, gravity=gravity, statics=(), integrator=integrator,
            capture_visuals=capture_visuals, capture_frames=capture_frames,
            retain_bodies=True, parsed_source=(source, xml), multi_dof_bodies=planar.keys() | floating.keys(),
        )
        compiled = piece.compilation
        actuators.extend(compiled.spatial_actuators)
        actuator_start, command_start = len(managed), len(controls)
        # Reserve the asset's control and adapter rows before visiting nested assets.
        managed.extend(compiled.joints)
        managed_names.extend(compiled.joint_names)
        managed_indices.extend((None,) * len(compiled.joints))
        controls.extend((name, actuator_start + i, *data) for name, i, *data in piece.scalar_controls)
        targets.extend((name, command_start + cmd, *data) for name, cmd, *data in piece.target_bindings)
        followers.extend((name, actuator_start + i, command_start + cmd, *data)
                         for name, i, cmd, *data in piece.follower_drives)
        parts = [[] for _ in compiled.model.bodies]
        for name, owner, kind, size, pos, rotation, friction, dim, mesh_id in compiled.geom_rows:
            mesh = None if mesh_id is None else compiled.model.meshes[mesh_id]
            parts[owner - 1].append(NativeStaticShape(name, kind, size, pos, rotation, friction, dim, mesh=mesh))
        joint_bindings = {}
        imported_children = {}
        body_ids = {0: parent_id}
        for local_id, body in enumerate(compiled.model.bodies, 1):
            imported_children.setdefault(body.parent, []).append(local_id)
        roots = imported_children.get(0, ())
        if mount is None and capture_frames:
            urdf_roots.extend(piece.frame_metadata.urdf_roots)
        if mount is not None and (
            asset.floating or len(roots) != 1 or compiled.model.bodies[roots[0] - 1].name != mount.child
        ):
            raise ValueError(f"{mount.name}: child must be the asset's single fixed root link")

        def visit_urdf(local_id):
            body = compiled.model.bodies[local_id - 1]
            shapes = parts[local_id - 1]
            body_id = len(bodies) + 1
            body_ids[local_id] = body_id
            native_body = NativeCompoundBody(
                body.name, body.position, body.rotation, tuple(shapes), body.mass,
                body.inertia, body.com, body.inertia_frame,
            )
            attached = mount is not None and body.parent == 0
            if attached:
                native_body = lower_attachment(native_body, body_id, mount)
            bodies.append(native_body)
            parents.append(body_ids[body.parent])
            filters.append(bool(body.parent) or (attached and parent_id != 0 and mount.filter_parent))
            groups.append(0 if asset.self_collision else group)
            if local_id == 1 and asset.floating:
                bindings.append((asset.name + "::free", len(native), len(qpos), len(qvel), None))
                widths.append((7, 6))
                free.append((body.name, body_id, len(qpos), len(qvel), body.com))
                qpos.extend((*body.position, *_wxyz(body.rotation)))
                qvel.extend((0.,) * 6)
                native.append(free_joint_row(body_id))
            link = body.name.removeprefix(asset.name + "::")
            if link in floating:
                # An interior URDF free joint has coordinates relative to its
                # authored origin. A world-parent native free joint would lose
                # that frame. Three local slides followed by a ball retain it.
                name, damping, friction = floating[link]
                public = asset.name + "::" + name
                named_free.add(public)
                bindings.append((public, len(native), len(qpos), len(qvel), None))
                widths.append((7, 6))
                for axis in np.eye(3):
                    native.append((body_id, "slide", _ZERO, tuple(axis), None,
                                   (0.,), (friction,), (), (damping,)))
                native.append((body_id, "ball", _ZERO, (0., 0., 1.), None,
                               (0.,) * 3, (friction,) * 3, (), (damping,) * 3))
                qpos.extend((*_ZERO, 1., 0., 0., 0.))
                qvel.extend((0.,) * 6)
            planar_joint = planar.get(link)
            if planar_joint is not None:
                name, axes, bounds, damping, friction, effort, velocity = planar_joint
                public = asset.name + "::" + name
                requested = planar_inputs.get(name, NativeJointInput(name))
                allowed = {"name", "kp", "kd", "effort_limit", "applied_force", "limit_ke", "limit_kd"}
                if requested.applied_force or any(v is not None for k, v in vars(requested).items() if k not in allowed):
                    raise ValueError(f"{public}: set planar state and targets by DOF component")
                defaults = dict(asset.joint_defaults)
                spec = JointConstraint.from_gains(
                    requested.limit_ke if requested.limit_ke is not None else defaults.get("limit_ke"),
                    requested.limit_kd if requested.limit_kd is not None else defaults.get("limit_kd"),
                )
                axis_controls[public] = tuple(f"{public}::axis{i}" for i in range(len(axes)))
                bindings.append((public, len(native), len(qpos), len(qvel), None))
                widths.append((3, 3))
                for i, (axis, control_name) in enumerate(zip(axes, axis_controls[public], strict=True)):
                    axis_bounds = bounds if i < 2 else None
                    low, high = axis_bounds or (None, None)
                    drive = NativeJointInput(name, kp=requested.kp or 0., kd=requested.kd or 0.,
                                             target_position=0., target_velocity=0., position=0., velocity=0.,
                                             armature=0., damping=damping, frictionloss=friction,
                                             lower_limit=low, upper_limit=high, velocity_limit=velocity,
                                             effort_limit=effort if requested.effort_limit is None else requested.effort_limit)
                    targets.append((control_name, len(controls), 1., 0.))
                    controls.append((control_name, len(managed), drive.kp, drive.kd, 0., 0.))
                    managed_indices.append((len(native), len(qpos) + i, len(qvel) + i))
                    managed_names.append(control_name)
                    managed.append(drive)
                    native.append((body_id, "slide" if i < 2 else "hinge", _ZERO, axis, axis_bounds,
                                   (0.,), (friction,), (spec,), (damping,)))
                qpos.extend((0., 0., 0.))
                qvel.extend((0., 0., 0.))
            if body.dof >= 0:
                i = body.dof
                kind = compiled.model.joint_types[i]
                row = compiled.joints[i]
                name = compiled.joint_names[i]
                joint, q, dof = len(native), len(qpos), len(qvel)
                actuator = actuator_start + i
                bindings.append((name, joint, q, dof, actuator))
                widths.append((1, 1))
                native.append((
                    body_id, "slide" if kind == "prismatic" else "hinge", _ZERO, compiled.model.joint_axis[i],
                    (row.lower_limit, row.upper_limit) if kind != "continuous" else None,
                    (row.armature,), (row.frictionloss,), (compiled.constraints[i],), (row.damping,),
                ))
                qpos.append(0.)
                qvel.append(row.velocity)
                joint_bindings[i] = joint
                managed_indices[actuator] = (joint, q, dof)
            for child_id in imported_children.get(local_id, ()):
                visit_urdf(child_id)
            append_children(body.name, body_id)

        for local_id in roots:
            visit_urdf(local_id)
        mimic.extend((joint_bindings[driver], joint_bindings[follower], ratio, bias)
                     for driver, follower, ratio, bias in compiled.mimic)
        limits.extend(piece.joint_limits)
        diagnostics.extend(piece.import_diagnostics)
        if piece.frame_metadata is not None:
            for frame in piece.frame_metadata.joints:
                if frame.kind == "planar":
                    axes = planar[frame.child_body.removeprefix(asset.name + "::")][1]
                    frame = replace(frame, kind="d6", dof_dimensions=(2, 1), dof_axes=axes)
                elif frame.kind == "floating":
                    frame = replace(frame, kind="free", dof_dimensions=(3, 3))
                frames.append(frame)
        if piece.visual_scene is not None:
            visuals.append((frozenset(name for name, _ in piece.body_bindings), piece.visual_scene))
        identity, = piece.asset_identities
        identities.append(replace(identity, bodies=tuple(
            (source_name, name, body_ids[i]) for source_name, name, i in identity.bodies
        )))
        asset_sources.extend(piece.asset_sources)

    def append_asset(asset, source, xml, group, *, mount=None, parent_id=0):
        if xml.tag == "robot":
            append_urdf(asset, source, xml, group, mount, parent_id)
            return
        if xml.tag != "mujoco":
            raise NotImplementedError("joint trees require a URDF or MJCF robot asset")
        # A scalar initial coordinate uses the same source input on both import paths.
        # Preserve drive overrides for the explicit capability check below.
        # A USD scalar articulation keeps its public drive catalog when a nonzero
        # child anchor requires the general joint tree representation.
        managed_scalars = asset.source_format == "usd"
        requested = {row.name: row for row in asset.joints} if managed_scalars else {
            row.name: row for row in asset.joints if row.limit_ke is not None or row.limit_kd is not None
        }
        defaults = dict(asset.joint_defaults)
        for row in asset.joints:
            if not managed_scalars and replace(
                row, position=None, velocity=None, limit_ke=None, limit_kd=None,
            ) != NativeJointInput(row.name):
                raise NotImplementedError("MJCF joint trees use authored native drive parameters")
            if row.position is not None or row.velocity is not None:
                coordinates = initial_coordinates[asset.name]
                if row.name in coordinates:
                    raise ValueError(f"{asset.name}::{row.name}: duplicate initial joint coordinates")
                coordinates[row.name] = (None if row.position is None else (row.position,),
                                         None if row.velocity is None else (row.velocity,))
        if (asset.floating or asset.urdf_xml is not None or asset.resource_roots
                or (defaults.keys() - {"limit_ke", "limit_kd"} and not managed_scalars)):
            raise NotImplementedError("MJCF joint trees use authored native coordinates and model parameters")
        from ._mjcf_declarations import consume_observers, validate_keyframe_activations
        notes, keyframes = consume_observers(xml, asset.name)
        diagnostics.extend(notes)
        world, angle = _structure(xml)
        geometry = MjcfGeometry(xml, asset)
        roots = world.findall("body")
        if mount is not None and (
            len(roots) != 1 or f"{asset.name}::{roots[0].get('name')}" != mount.child
            or _joint_nodes(roots[0])
        ):
            raise ValueError(f"{mount.name}: child must be the asset's single fixed root link")
        autolimits = _autolimits(xml)
        base = quaternion_matrix(np.asarray([asset.orientation_xyzw]))[0]
        names, joints, scalar_joints, site_names = set(), set(), set(), set()
        joint_bounds = {}
        prefix = asset.name + "::"
        asset_bodies = []
        friction_by_name = dict(asset.body_friction)
        colliding = set()
        geom_types = {}
        imported_body_count = body_offsets[asset.name]

        def visit(node, parent, attachment=None, inherited="main"):
            nonlocal imported_body_count
            imported_body_count += 1
            source_name = _name(node, "name", "MJCF body")
            if source_name in names:
                raise ValueError(f"{prefix}{source_name}: duplicate MJCF body name")
            names.add(source_name)
            name = prefix + source_name
            _attributes(node, {"name", "pos", "quat", "childclass", "mocap"}, name)
            _children(node, {"body", "joint", "freejoint", "inertial", "geom", "site"}, name)
            position, rotation = _pose(node, name)
            if parent == 0:
                position = tuple(np.asarray(asset.position) + base @ position)
                rotation = tuple(matrix_quaternion(base @ quaternion_matrix(np.asarray([rotation]))[0]))
            basis = quaternion_matrix(np.asarray([rotation]))[0]
            body_id = len(bodies) + 1
            nodes = _joint_nodes(node)
            flag = node.get("mocap", "false")
            if flag not in {"false", "true"}:
                raise ValueError(f"{name}: mocap must be true or false")
            if flag == "true":
                if parent or attachment or nodes:
                    raise ValueError(f"{name}: mocap body must be a jointless world child")
                mocap_ids.append(body_id)
            parts = []
            inertia_parts = []
            inherited = node.get("childclass", inherited)
            for index, element in enumerate(node.findall("geom")):
                label = prefix + (element.get("name") or f"__geom_{imported_body_count}_{index}")
                effective, shape, collision = geometry.read(element, label, name, friction_by_name.get(source_name), inherited)
                inertia_parts.append((effective, shape))
                geom_name = label.removeprefix(prefix)
                if collision:
                    geom_types[geom_name] = shape.kind
                    parts.append(shape)
                    colliding.add(source_name)
            mass, com, inertia, inertia_rotation = _inertia(node, name, inertia_parts, geometry)
            if nodes and not mass:
                raise ValueError(f"{name}: moving MJCF bodies require explicit inertia")
            native_body = NativeCompoundBody(
                name, position, rotation, tuple(parts), mass, inertia, com, inertia_rotation,
            )
            if attachment is not None:
                native_body = lower_attachment(native_body, body_id, attachment)
            bodies.append(native_body)
            parents.append(parent)
            filters.append(parent != 0 and (attachment is None or attachment.filter_parent))
            groups.append(0 if asset.self_collision else group)
            asset_bodies.append((source_name, name, body_id))
            for element in nodes:
                joint, kind, anchor, axis, joint_range, armature, friction, damping = _read_joint(
                    element, angle, autolimits,
                )
                if joint in joints:
                    raise ValueError(f"{prefix}{joint}: duplicate MJCF joint name")
                joints.add(joint)
                qwidth, vwidth = _WIDTHS[kind]
                if qwidth == vwidth == 1:
                    scalar_joints.add(joint)
                    joint_bounds[joint] = joint_range
                if joint_range is not None and not managed_scalars:
                    limits.append((prefix + joint, *joint_range, None))
                actuator = None
                velocity = 0.
                gains = requested.get(joint)
                ke = gains.limit_ke if gains and gains.limit_ke is not None else defaults.get("limit_ke")
                kd = gains.limit_kd if gains and gains.limit_kd is not None else defaults.get("limit_kd")
                spec = joint_constraint(element, ke, kd, native_default=not managed_scalars)
                if not managed_scalars and kind != "free":
                    requested.pop(joint, None)
                if managed_scalars and vwidth == qwidth == 1:
                    from .scalar_phycore import resolve_scalar_input

                    row = resolve_scalar_input(requested.pop(joint, NativeJointInput(joint)), dict(asset.joint_defaults),
                                               bounds=joint_range, velocity_limit=None, effort_limit=None,
                                               damping=damping, friction=friction, armature=armature)
                    public = prefix + joint
                    joint_range = row.lower_limit, row.upper_limit
                    friction, armature, damping, velocity = row.frictionloss, row.armature, row.damping, row.velocity
                    actuator = len(managed)
                    targets.append((public, len(controls), 1., 0.))
                    controls.append((public, actuator, row.kp, row.kd, row.target_position, row.target_velocity))
                    limits.append((public, *joint_range, row.velocity_limit))
                    managed_indices.append((len(native), len(qpos), len(qvel)))
                    managed_names.append(public)
                    managed.append(row)
                bindings.append((prefix + joint, len(native), len(qpos), len(qvel), actuator))
                widths.append((qwidth, vwidth))
                qvel.extend((velocity,) * vwidth)
                if kind == "free":
                    if parent or len(nodes) != 1:
                        raise ValueError(f"{prefix}{joint}: FREE must be the sole joint of a world child")
                    named_free.add(prefix + joint)
                    free.append((name, body_id, len(qpos), len(qvel) - vwidth, com))
                    qpos.extend((*position, *_wxyz(rotation)))
                    native.append(free_joint_row(body_id, constraint=spec))
                    continue
                qpos.extend((1., 0., 0., 0.) if kind == "ball" else (0.,))
                native.append((body_id, kind, anchor, axis, joint_range, (armature,) * vwidth,
                               (friction,) * vwidth, (spec,), (damping,) * vwidth))
                frames.append(NativeJointFrame(
                    asset.name, joint, _KINDS[kind], bodies[parent - 1].name if parent else "world", name,
                    (*(np.asarray(position) + basis @ anchor), *rotation), (*anchor, *_IDENTITY),
                    None if kind == "ball" else axis, (vwidth, 0) if kind == "slide" else (0, vwidth),
                    parent_is_world=not parent,
                ))
            for site in node.findall("site"):
                sites.append(read_site(site, name, asset, base, site_names))
            for child in node.findall("body"):
                visit(child, body_id, inherited=inherited)
            append_children(name, body_id)

        for i, element in enumerate(world.findall("geom")):
            local = element.get("name") or f"__world_geom_{i}"
            _, shape, collision = geometry.read(element, prefix + local, None, None)
            if collision:
                statics.append(shape)
                geom_types[local] = shape.kind
        for site in world.findall("site"):
            sites.append(read_site(site, None, asset, base, site_names))
        for node in roots:
            visit(node, parent_id, mount)
        if capture_visuals:
            mjcf_visuals.append(geometry.visual_scene())
        if friction_by_name.keys() - colliding:
            raise ValueError("autonomous body friction requires a colliding source body")
        asset_tendons = read_mjcf_tendons(
            xml, asset.name, scalar_joints, site_names, geom_types, autolimits=autolimits,
        )
        tendons.extend(asset_tendons)
        equality = _equalities(xml, asset, names, site_names, asset_tendons)
        imported_equalities.append(equality)
        welds.extend(equality.welds)
        connects.extend(equality.connects)
        tendon_rows, rows = read_mjcf_actuators(
            xml, asset.name, asset_tendons, site_names, names, joints, autolimits=autolimits,
            joint_bounds=joint_bounds,
        )
        validate_keyframe_activations(keyframes, (*tendon_rows, *rows), asset.name)
        tendon_actuators.extend(tendon_rows)
        actuators.extend(rows)
        if requested:
            raise ValueError(f"{asset.name}: unknown scalar joint inputs {sorted(requested)}")
        identities.append(NativeAssetIdentity(asset.name, asset.source_format or "mjcf", xml.get("model", ""), tuple(asset_bodies)))
        asset_sources.append((asset.name, asset.path, asset.source_digest or sha256(source).hexdigest()))

    for group, (asset, (source, xml)) in imports:
        if asset.name not in attached_assets:
            append_asset(asset, source, xml, group)
    append_children(None, 0)
    if authored_children or attachments:
        pending = next(iter(authored_children or attachments))
        raise ValueError(f"Stage joint parent {pending!r} is unresolved or forms an articulation cycle")
    solver_options = resolve_jacobian(solver_options, len(qvel), cpu=cpu)
    template = build_primitive_template(
        tuple(bodies), tuple(statics), timestep=timestep, gravity=gravity, integrator=integrator,
        capture_visuals=capture_visuals, capture_frames=capture_frames,
        native_options=solver_options, gravity_rows=world_gravity,
    )
    body_ids = {None: 0, **dict(template.body_bindings)}
    site_ids = {name: index for index, (name, *_rest) in enumerate(sites)}
    joint_ids = {name: index for name, index, *_rest in bindings}
    if len(joint_ids) != len(bindings):
        raise ValueError("duplicate joint identity in PhyCore joint tree")
    site_rows = tuple((body_ids[body], position, _wxyz(rotation)) for _, body, position, rotation in sites)
    initial_qpos = qpos.copy()
    for (_, q, _), row in zip(managed_indices, managed, strict=True):
        initial_qpos[q] = row.position
    for q, initial in authored_initial.items():
        initial_qpos[q:q + len(initial)] = initial
    coordinates_by_name = {binding[0]: (binding[2], binding[3], width)
                           for binding, width in zip(bindings, widths, strict=True)}
    for asset in assets:
        for name, (position, velocity) in initial_coordinates[asset.name].items():
            public = asset.name + "::" + name
            if public not in coordinates_by_name:
                raise ValueError(f"{public}: joint has no coordinate binding")
            q, v, (nq, nv) = coordinates_by_name[public]
            # Older URDF planar initial states contain just the two translations.
            if public in axis_controls:
                if position is not None and len(position) == 2:
                    position = (*position, 0.)
                if velocity is not None and len(velocity) == 2:
                    velocity = (*velocity, 0.)
            if position is not None:
                if len(position) != nq:
                    raise ValueError(f"{public}: expected {nq} position coordinates")
                if (nq, nv) in {(4, 3), (7, 6)}:
                    rotation = np.asarray(position[-4:])
                    norm = np.linalg.norm(rotation)
                    if not np.isclose(norm, 1., rtol=0., atol=1.e-5):
                        raise ValueError(f"{public}: initial rotation requires a unit XYZW quaternion")
                    position = (*position[:-4], *_wxyz(rotation / norm))
                initial_qpos[q:q+nq] = position
            if velocity is not None:
                if len(velocity) != nv:
                    raise ValueError(f"{public}: expected {nv} velocity coordinates")
                qvel[v:v+nv] = velocity
    compilation = StageJointCompilation(
        **vars(template.compilation), native_joints=tuple(native), qpos=tuple(qpos), initial_qpos=tuple(initial_qpos),
        qvel=tuple(qvel), free_rows=tuple(free), body_parents=tuple(parents), parent_filters=tuple(filters),
        no_self_groups=tuple(groups), imported_equalities=ImportedEqualities.combine(imported_equalities),
        sites=tuple(sites), site_rows=site_rows, spatial_actuators=tuple(actuators),
        mocap_ids=tuple(mocap_ids),
        actuator_rows=bind_target_actuators(actuators, joint_ids, body_ids, site_ids),
        tendons=tuple(tendons), tendon_actuators=tuple(tendon_actuators),
        joints=tuple(managed), joint_names=tuple(managed_names), managed_indices=tuple(managed_indices),
        mimic=tuple(mimic),
    )
    metadata = (replace(template.frame_metadata, joints=tuple(frames), urdf_roots=tuple(urdf_roots))
                if capture_frames else None)
    scalar_bindings = {name: (joint, dof)
                       for (name, joint, _, dof, _), width in zip(bindings, widths, strict=True)
                       if width == (1, 1)}
    visual = template.visual_scene
    if visuals:
        imported_bodies = frozenset().union(*(names for names, _ in visuals))
        removed = {item.mesh for item in visual.instances if item.body in imported_bodies and item.mesh is not None}
        visual = VisualScene(
            tuple(item for item in visual.instances if item.body not in imported_bodies)
            + tuple(item for _, scene in visuals for item in scene.instances),
            tuple(mesh for mesh in visual.meshes if mesh.name not in removed)
            + tuple(mesh for _, scene in visuals for mesh in scene.meshes),
        )
    if mjcf_visuals:
        visual = VisualScene(visual.instances + tuple(i for scene in mjcf_visuals for i in scene.instances),
                             visual.meshes + tuple(m for scene in mjcf_visuals for m in scene.meshes))
    return replace(
        template, compilation=prepare_tree_reference(
            compilation, welds, connects, joint_equalities=joint_equalities,
            scalar_joint_ids={name: binding[0] for name, binding in scalar_bindings.items()},
            fixed_joints=scalar_bindings,
        ),
        joint_bindings=tuple(bindings), joint_dimensions=tuple(widths), frame_metadata=metadata,
        joint_axis_controls=tuple(axis_controls.items()),
        explicit_free_joints=tuple(sorted(named_free)),
        scalar_controls=tuple(controls), target_bindings=tuple(targets), follower_drives=tuple(followers),
        joint_limits=tuple(limits), import_diagnostics=tuple(diagnostics), visual_scene=visual,
        qualification=(f"native asset joint tree PhyCore {integrator}" if assets
                       else f"native Stage joints PhyCore {integrator}"),
        asset_sources=tuple(asset_sources),
        asset_identities=tuple(identities),
    )
