"""Cold whole-world composition from one frozen sim.Model; no dynamics implementation.

Explicit MuJoCo native soft contacts/limits and affine capped PD are selected
by profile. This module never silently equates them with HOST material laws.
"""

from dataclasses import dataclass
from types import MappingProxyType
from xml.etree import ElementTree as ET

import numpy as np

from ..backends.mujoco_runtime import MuJoCoControl, MuJoCoInitialState
from ..builders._robot_asset import RobotAsset
from ..builders._urdf_frames import FoldedURDFAsset
from ..builders.floating_urdf import FloatingRobotAsset
from ..builders.mujoco_compiler import compile_mujoco_xml
from ..builders.mujoco_scene import MuJoCoWorldProfile, _quat, _text, compile_mujoco_world
from ..builders.scene_compiler import ArticulationWorld
from ..core.robot import RobotState
from ..dynamics.floating_robot import FloatingRobotState
from ..dynamics.rotation import matrix_quaternion, quaternion_matrix
from ._buffers import Control, ControlPacket
from ._host_common import _placed_asset
from ._model import AssetHandle, Model, _vector
from ._rigid import Box, Plane, RigidBody, Sphere
from .ground import GROUND_RGBA, GROUND_SIZE, _align_z


@dataclass(frozen=True)
class InteractionPoint:
    """Point in an exact instance's authored link frame; rigid link is 'body'."""

    handle: AssetHandle
    link: str
    position: tuple = (0.0, 0.0, 0.0)

    def __post_init__(self):
        object.__setattr__(self, "position", tuple(_vector(self.position, 3, "point")))


@dataclass(frozen=True)
class PointClosure:
    first: InteractionPoint
    second: InteractionPoint


@dataclass(frozen=True)
class InteractionBinding:
    model: Model
    world: int
    profile: MuJoCoWorldProfile
    compilation: object
    initial: MuJoCoInitialState
    drives: tuple
    bodies: object
    frames: object
    geometries: tuple
    closure_sites: tuple
    contacts: str

    def control(self, control):
        packet = control.freeze() if isinstance(control, Control) else control
        if not isinstance(packet, ControlPacket):
            raise TypeError("interaction control requires Control or ControlPacket")
        if (
            packet.model_id != self.model.model_id
            or packet.world_keys != self.model.world_keys
            or packet.world_drive_starts != self.model.world_drive_starts
        ):
            raise ValueError("interaction control belongs to another Model/layout")
        if packet.external_joint_efforts:
            raise ValueError("interaction solver does not support external joint effort")
        ctrl = np.zeros(self.compilation.mj_model.nu)
        for handle, actor_ids in self.drives:
            row = self.model.instance(handle)
            dest = self.model.drive_slice(handle)
            values = [
                _vector(getattr(packet, name)[dest], row.record.nd, name)
                for name in ("target_q", "target_qd", "feedforward", "effort_limit")
            ]
            q, v, effort, cap = values
            if not np.array_equal(cap, row.effort_limit):
                raise ValueError("interaction native model requires frozen effort caps")
            with np.errstate(over="ignore", invalid="ignore"):
                request = row.kp * q + row.kd * v + effort
            if not np.isfinite(request).all():
                raise ValueError("interaction native PD request must be finite")
            ctrl[list(actor_ids)] = request
        return MuJoCoControl(ctrl)


def _validate_rigid_material(body, profile):
    # The public material has no "unset" flag: even authored zero is a value.
    # Require exact sliding-friction preservation instead of guessing whether
    # the caller meant a default. Native torsional/rolling coefficients remain
    # the explicit profile's additional degrees of freedom.
    for shape in body.shapes:
        if not shape.collision:
            continue
        if shape.material.restitution != 0:
            raise ValueError("native soft-contact profile does not implement authored restitution")
        if shape.material.friction != profile.friction[0]:
            raise ValueError(
                "authored sliding friction differs from native profile; explicit material must be preserved"
            )


def _rigid_xml(row, parent, prefix, profile):
    asset = row.record.asset
    pose = np.r_[row.base_position, row.base_orientation] if asset.fixed else row.q
    if not asset.fixed and (
        not np.array_equal(row.base_position, [0, 0, 0])
        or not np.array_equal(row.base_orientation, [0, 0, 0, 1])
    ):
        raise ValueError("dynamic body placement is initial Q, not a second transform")
    body = ET.SubElement(
        parent, "body", name=prefix + "root", pos=_text(pose[:3]), quat=_quat(pose[3:7])
    )
    if not asset.fixed:
        ET.SubElement(body, "freejoint", name=prefix + "free_root")
        p = asset.properties
        tensor = np.asarray(p.inertia_com)
        ET.SubElement(
            body,
            "inertial",
            mass=_text([p.mass]),
            pos=_text(p.com),
            fullinertia=_text(tensor[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]),
        )
    geometries = []
    for index, shape in enumerate(asset.shapes):
        if not shape.collision:
            continue
        geom = shape.geometry
        attrs = dict(
            name=prefix + f"geom_{index}",
            pos=_text(shape.position),
            quat=_quat(shape.orientation),
            mass="0",
            friction=_text(profile.friction),
            condim=str(profile.contact_dim),
            contype="0",
            conaffinity="0",
        )
        if type(geom) is Box:
            attrs.update(type="box", size=_text(geom.half_extents))
        elif type(geom) is Sphere:
            attrs.update(type="sphere", size=_text([geom.radius]))
        elif type(geom) is Plane:
            attrs.update(type="plane", size="1 1 .1")
            if geom.normal != (0.0, 0.0, 1.0):
                shape_frame = quaternion_matrix(np.asarray(shape.orientation)[None])[0]
                attrs["quat"] = _quat(matrix_quaternion(shape_frame @ _align_z(geom.normal)))
            if row.record.options.get("default_ground"):
                attrs.update(size=GROUND_SIZE, rgba=GROUND_RGBA)
        else:
            raise ValueError("native rigid geometry supports box/sphere/plane")
        element = ET.SubElement(body, "geom", **attrs)
        geometries.append((element, row.handle, shape.name, 1, 0x7FFFFFFF))
    return body, geometries


def compile_interaction_model(model, *, profile, contacts, closures=(), world=None):
    """Select one explicit logical world, preserving every instance in that world.

    Multiworld Models require world=. Nothing merges or advances other worlds.
    Contact mode must be 'cross-instance' or explicit 'none'; self-contact is
    excluded. Native friction/soft stops are the selected profile, not a
    conversion of Phymeo penalty stiffness or restitution.
    """
    if type(model) is not Model or type(profile) is not MuJoCoWorldProfile:
        raise TypeError("requires frozen sim.Model and explicit MuJoCoWorldProfile")
    if model.actuators:
        raise ValueError("E_ACTUATION: native interaction requires its own drive model")
    if model.device != "cpu" or model.precision != "float64":
        raise ValueError("interaction source requires CPU FP64 authoring; mode selects execution")
    if contacts not in ("none", "cross-instance"):
        raise ValueError("select explicit none/cross-instance native contact mode")
    if model.rigid_pairs or model.coupled_pairs:
        raise ValueError("registered HOST interaction laws cannot be silently replaced")
    if world is None:
        if len(model.world_keys) != 1:
            raise ValueError("multiworld interaction Model requires explicit world=")
        world = model.world_keys[0]
    model.world_slot(world)
    if world >= 2**31:
        raise ValueError("native world must fit nonnegative i32")
    rows = tuple(row for row in model.instances if row.handle.world == world)
    if not rows:
        raise ValueError("interaction world must contain physical instances")
    # Validate the complete selected-world material declaration before any
    # cold native compilation, including robots that precede a rigid body.
    for row in rows:
        asset = row.record.asset
        if type(asset) is RigidBody and not (
            row.record.options.get("default_ground") and row.record.options.get("profile_material")
        ):
            _validate_rigid_material(asset, profile)
    closures = tuple(closures)
    for closure in closures:
        if type(closure) is not PointClosure:
            raise TypeError("closures require PointClosure records")
        for point in (closure.first, closure.second):
            if type(point) is not InteractionPoint:
                raise TypeError("closure endpoints require InteractionPoint")
            model.instance(point.handle)
            if point.handle.world != world:
                raise ValueError("closure endpoint belongs to another world")
    xml = ET.Element("mujoco", model="phymeo-frozen-interaction-world")
    ET.SubElement(xml, "compiler", angle="radian", fusestatic="false", inertiafromgeom="false")
    ET.SubElement(
        xml,
        "option",
        timestep=_text([profile.timestep]),
        gravity=_text(model.gravity),
        integrator="Euler",
        solver="Newton",
        jacobian="dense",
        cone="pyramidal",
        iterations="128",
        tolerance="1e-10",
    )
    sections = {
        name: ET.SubElement(xml, name) for name in ("asset", "worldbody", "actuator", "equality")
    }
    parts, body_names, frame_names, geoms = [], {}, {}, []
    for ordinal, row in enumerate(rows):
        prefix = f"instance_{ordinal}_"
        asset = row.record.asset
        if type(asset) is RigidBody:
            body, rigid_geoms = _rigid_xml(row, sections["worldbody"], prefix, profile)
            geoms.extend(rigid_geoms)
            body_names[row.handle, "body"] = body.get("name")
            frame_names[row.handle, "body"] = (
                body.get("name"),
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            )
            parts.append((row, prefix, None))
            continue
        floating = type(asset) is FloatingRobotAsset
        if type(asset) not in (RobotAsset, FoldedURDFAsset, FloatingRobotAsset):
            raise ValueError("interaction admits ordinary/folded fixed or ordinary floating assets")
        gravity = asset.model.root.gravity if floating else asset.model.gravity
        if not np.array_equal(gravity, model.gravity):
            raise ValueError("asset physical gravity differs from frozen Model")
        n = len(asset.joint_names)
        q0, v0 = (7, 6) if floating else (0, 0)
        if (row.record.nq, row.record.nv) != (q0 + n, v0 + n) or any(
            q - q0 != v - v0 or q < q0 or v < v0
            for q, v in zip(row.record.drive_q_indices, row.record.drive_v_indices, strict=True)
        ):
            raise ValueError("interaction requires scalar child Q/V drive maps")
        kp, kd, cap = np.zeros(n), np.zeros(n), np.zeros(n)
        indices = [index - v0 for index in row.record.drive_v_indices]
        kp[indices], kd[indices], cap[indices] = row.kp, row.kd, row.effort_limit
        if floating:
            if not np.array_equal(row.base_position, [0, 0, 0]) or not np.array_equal(
                row.base_orientation, [0, 0, 0, 1]
            ):
                raise ValueError("floating placement belongs in initial Q")
            state = FloatingRobotState(row.q, row.qd)
        else:
            asset, state = _placed_asset(row), RobotState(row.q, row.qd)
        declaration = ArticulationWorld(world, asset, state, kp=kp, kd=kd, effort_limit=cap)
        part = compile_mujoco_world(declaration, profile=profile, instance=row.handle.name)
        tree = ET.fromstring(part.compilation.source.primary_xml)
        for element in tree.iter():
            for key in ("name", "joint", "body", "mesh", "geom", "geom1", "geom2"):
                if key in element.attrib:
                    element.set(key, prefix + element.get(key))
            if element.tag == "geom":
                element.set("condim", str(profile.contact_dim))
        for section in ("asset", "worldbody", "actuator"):
            found = tree.find(section)
            if found is not None:
                sections[section].extend(list(found))
        for name, body_id in part.body_ids:
            body_names[row.handle, name] = prefix + part.compilation.mj_model.body(body_id).name
        for frame in part.frames:
            frame_names[row.handle, frame.name] = (
                prefix + part.compilation.mj_model.body(frame.body_id).name,
                frame.local_position,
                frame.local_orientation_xyzw,
            )
        for index, source in enumerate(asset.collisions):
            element = next(
                e
                for e in sections["worldbody"].iter("geom")
                if e.get("name") == prefix + f"robot_geom_{index}"
            )
            geoms.append(
                (
                    element,
                    row.handle,
                    row.record.names["collider"][index],
                    source.shape.group,
                    source.shape.mask,
                )
            )
        parts.append((row, prefix, part))
    # Per-geometry bits express exactly the cross-instance source mask graph;
    # no explicit pair table is needed (the native TYX domain excludes npair).
    if len(geoms) > 30:
        raise ValueError("interaction contact graph permits at most 30 collision shapes")
    for i, (element, owner, _, group, mask) in enumerate(geoms):
        affinity = sum(
            1 << j
            for j, (_, other, _, other_group, other_mask) in enumerate(geoms)
            if other != owner and group & other_mask and other_group & mask
        )
        element.set("contype", str(1 << i if contacts == "cross-instance" else 0))
        element.set("conaffinity", str(affinity if contacts == "cross-instance" else 0))
    site_names = []
    for index, closure in enumerate(closures):
        names = []
        for side, point in enumerate((closure.first, closure.second)):
            try:
                body_name, offset, quat = frame_names[point.handle, point.link]
            except KeyError:
                raise ValueError("closure references an unknown instance-qualified frame") from None
            rotation = quaternion_matrix(np.asarray(quat)[None])[0]
            local = np.asarray(offset) + rotation @ point.position
            body = next(e for e in sections["worldbody"].iter("body") if e.get("name") == body_name)
            name = f"closure_{index}_{side}"
            ET.SubElement(body, "site", name=name, pos=_text(local), size=".001")
            names.append(name)
        ET.SubElement(
            sections["equality"], "connect", name=f"closure_{index}", site1=names[0], site2=names[1]
        )
        site_names.append(tuple(names))
    compilation = compile_mujoco_xml(ET.tostring(xml, encoding="unicode"), require_asset=False)
    native = compilation.fresh_native_model()
    q, v, drives = native.qpos0.copy(), np.zeros(native.nv), []
    for row, prefix, part in parts:
        asset = row.record.asset
        if part is None:
            if not asset.fixed:
                joint = native.joint(prefix + "free_root")
                qa, va = int(joint.qposadr[0]), int(joint.dofadr[0])
                q[qa : qa + 7] = np.r_[row.q[:3], row.q[[6, 3, 4, 5]]]
                rotation = quaternion_matrix(row.q[None, 3:7])[0]
                v[va : va + 3] = row.qd[:3] - np.cross(row.qd[3:], rotation @ asset.properties.com)
                v[va + 3 : va + 6] = rotation.T @ row.qd[3:]
            continue
        local = part.compilation.mj_model
        for jid in range(local.njnt):
            old, new = local.joint(jid), native.joint(prefix + local.joint(jid).name)
            qo, vo, qn, vn = (
                int(old.qposadr[0]),
                int(old.dofadr[0]),
                int(new.qposadr[0]),
                int(new.dofadr[0]),
            )
            free = int(local.jnt_type[jid]) == 0
            nq, nv = (7, 6) if free else (1, 1)
            q[qn : qn + nq], v[vn : vn + nv] = (
                part.initial_qpos[qo : qo + nq],
                part.initial_qvel[vo : vo + nv],
            )
        offset = 6 if type(asset) is FloatingRobotAsset else 0
        drives.append(
            (
                row.handle,
                tuple(
                    native.actuator(prefix + f"drive_{index - offset}").id
                    for index in row.record.drive_v_indices
                ),
            )
        )
    return InteractionBinding(
        model,
        world,
        profile,
        compilation,
        MuJoCoInitialState(q, v),
        tuple(drives),
        MappingProxyType({key: native.body(name).id for key, name in body_names.items()}),
        MappingProxyType(frame_names),
        tuple((native.geom(e.get("name")).id, owner, name) for e, owner, name, _, _ in geoms),
        tuple(tuple(native.site(name).id for name in names) for names in site_names),
        contacts,
    )
