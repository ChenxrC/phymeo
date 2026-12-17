"""Read an unrestricted D6 world joint and its rigid tree from composed USD physics."""

from hashlib import sha256
from xml.etree import ElementTree as ET

import numpy as np

from ..dynamics.rotation import matrix_quaternion, quaternion_matrix
from .usd import _frame, _matrix, _quat, _rigid_axes, _stage_units
from .usd_multibody import _numbers
from .usd_multibody import _quat as _rotation_text


def _cylinder_mass_callback(cylinders):
    from pxr import Gf
    from pxr import UsdPhysics as P

    def cylinder_info(prim):
        """Local shape volume and tensor at unit density, for OpenUSD mass resolution."""
        row = cylinders[prim.GetPath()]
        radius, half = row.radius, row.halfHeight
        axis = "XYZ".index(str(row.axis))
        volume = 2 * np.pi * radius**2 * half
        diag = np.full(3, volume * (3 * radius**2 + 4 * half**2) / 12)
        diag[axis] = volume * radius**2 / 2
        info = P.RigidBodyAPI.MassInformation()
        info.volume = volume
        info.centerOfMass = Gf.Vec3f(0.)
        info.inertia = Gf.Matrix3f(*np.diag(diag).ravel().tolist())
        info.localPos, info.localRot = row.localPos, row.localRot
        return info

    return cylinder_info


def free_articulation_record(stage, path, source, gravity, dependencies):
    from pxr import Sdf, Usd, UsdGeom
    from pxr import UsdPhysics as P

    from ..sim._model import AssetRecord
    from ..sim._multibody_asset import MultibodyAsset

    # The scalar fixed-base importer also handles packages and older USD readers.
    if not any(p.GetTypeName() == "PhysicsJoint" for p in stage.Traverse()):
        return None
    parse = getattr(P, "UsdPhysicsLoadStageFromPrimRange", None) or P.LoadUsdPhysicsFromRange
    parsed = parse(stage, ["/"])
    objects = {str(key): dict(zip(*values, strict=True)) for key, values in parsed.items()}
    d6 = objects.get("D6Joint", {})
    mounts = [j for j in d6.values() if not j.body0 or not j.body1]
    if len(mounts) != 1 or len(d6) != 1:
        return None
    mount, = mounts
    if len(mount.jointLimits) or len(mount.jointDrives):
        raise NotImplementedError(f"{mount.primPath}: constrained D6 mount")
    extra = objects.keys() - {"D6Joint", "FixedJoint", "RevoluteJoint", "Articulation",
                              "Scene", "CylinderShape", "RigidBody"}
    if extra or len(objects.get("Articulation", {})) != 1:
        raise NotImplementedError(f"floating USD tree: unsupported physics objects {sorted(extra)}")
    if any(not row.isValid for section in objects.values() for row in section.values()):
        raise ValueError("invalid USD physics descriptor")
    art, = objects["Articulation"].values()
    root = mount.body0 or mount.body1
    length, mass_unit, _, basis = _stage_units(UsdGeom, P, stage)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    bodies = objects["RigidBody"]
    cylinders = objects.get("CylinderShape", {})
    cylinder_info = _cylinder_mass_callback(cylinders)
    joints = {**objects.get("RevoluteJoint", {}), **objects.get("FixedJoint", {})}
    if set(art.articulatedBodies) - {Sdf.Path.emptyPath} != set(bodies):
        raise ValueError("USD articulation contains disconnected rigid bodies")
    if art.filteredCollisions:
        raise NotImplementedError("USD articulation filtered collision relationships")
    if not mount.jointEnabled or any(not j.jointEnabled or j.collisionEnabled for j in joints.values()):
        raise NotImplementedError("USD tree requires enabled joints with adjacent collisions disabled")
    self_collision = stage.GetPrimAtPath(art.primPath).GetAttribute("physxArticulation:enabledSelfCollisions").Get()
    edges = {}
    for j in joints.values():
        if j.body0 not in bodies or j.body1 not in bodies:
            raise ValueError(f"{j.primPath}: both joint targets must be rigid bodies")
        edges.setdefault(j.body0, []).append(j)
    xml = ET.Element("mujoco", model=art.primPath.name)
    ET.SubElement(xml, "compiler", angle="radian", inertiafromgeom="false")
    world = ET.SubElement(xml, "worldbody")
    names, widths, positions, limits, drives = [], [], [], [], []
    links, joint_paths, shapes, visited = [], [], [], set()
    fixed_names = []

    def visit(key, parent, parent_pose, joint):
        if key in visited:
            raise ValueError(f"{key}: repeated body in USD joint tree")
        visited.add(key)
        prim, body = stage.GetPrimAtPath(key), bodies[key]
        if (not body.rigidBodyEnabled or body.kinematicBody or any(body.linearVelocity)
                or any(body.angularVelocity) or body.filteredCollisions):
            raise NotImplementedError(f"{key}: expected a dynamic body initially at rest")
        if any(prim.GetAttribute("physxRigidBody:" + key).Get()
               for key in ("lockedPosAxis", "lockedRotAxis", "disableGravity")):
            raise NotImplementedError(f"{key}: per-body locked axes or disabled gravity")
        pose = basis @ _matrix(prim, cache, length)
        _rigid_axes(pose, key)
        local = np.linalg.solve(parent_pose, pose)
        if joint is not mount:
            frame0 = _frame(joint.localPose0Position, joint.localPose0Orientation, length, str(key))
            frame1 = _frame(joint.localPose1Position, joint.localPose1Orientation, length, str(key))
            if not np.allclose(local @ frame1, frame0, rtol=0, atol=2e-6):
                raise ValueError(f"{key}: body poses disagree with the authored zero joint frame")
        node = ET.SubElement(parent, "body", name=key.name, pos=_numbers(local[:3, 3]),
                             quat=_rotation_text(local[:3, :3]))
        links.append(key)
        if joint is mount:
            ET.SubElement(node, "freejoint", name=joint.primPath.name)
            names.append(joint.primPath.name)
            joint_paths.append(str(joint.primPath))
            widths.append((7, 6))
            positions.extend((*local[:3, 3], *matrix_quaternion(local[:3, :3])))
        elif joint.primPath in objects.get("RevoluteJoint", {}):
            name = joint.primPath.name
            if not joint.limit.enabled:
                raise NotImplementedError(f"{name}: unbounded revolute joint in USD D6 tree")
            axis = np.eye(3)["XYZ".index(str(joint.axis))]
            rot = quaternion_matrix(_quat(joint.localPose1Orientation, name)[None])[0]
            lower, upper = np.deg2rad([joint.limit.lower, joint.limit.upper])
            ET.SubElement(node, "joint", name=name, type="hinge", axis=_numbers(rot @ axis),
                          pos=_numbers(np.asarray(joint.localPose1Position) * length),
                          limited="true", range=_numbers((lower, upper)))
            names.append(name)
            joint_paths.append(str(joint.primPath))
            widths.append((1, 1))
            positions.append(0.)
            drive = joint.drive
            cap = None
            if drive.enabled:
                if drive.targetPosition or drive.targetVelocity or not np.isfinite(drive.forceLimit):
                    raise NotImplementedError(f"{name}: expected a finite-rated zero-target drive")
                cap = float(drive.forceLimit) * mass_unit * length**2
                scale = 1. if drive.acceleration else mass_unit * length**2 * 180 / np.pi
                drives.append((name, len(positions)-1, len(positions)-2, drive.stiffness * scale,
                               drive.damping * scale, bool(drive.acceleration)))
            speed = stage.GetPrimAtPath(joint.primPath).GetAttribute("physxJoint:maxJointVelocity").Get()
            speed = np.deg2rad(speed) if speed is not None and np.isfinite(speed) else None
            limits.append((name, lower, upper, speed, cap))
        else:
            fixed_names.append(joint.primPath.name)
        for shape_path in body.collisions:
            row = cylinders[shape_path]
            if not row.collisionEnabled or row.materials or row.filteredCollisions or row.collisionGroups:
                raise NotImplementedError(f"{shape_path}: filtered or material-bound cylinder")
            axis = "XYZ".index(str(row.axis))
            local_rot = quaternion_matrix(_quat(row.localRot, str(shape_path))[None])[0]
            local_rot = local_rot @ np.roll(np.eye(3), axis - 2, axis=0)
            name = key.name + "::" + shape_path.name
            shapes.append((name, str(shape_path)))
            ET.SubElement(node, "geom", name=name, type="cylinder",
                          size=_numbers((row.radius * length, row.halfHeight * length)),
                          pos=_numbers(np.asarray(row.localPos) * length), quat=_rotation_text(local_rot))
        mass, diagonal, center, principal = P.RigidBodyAPI(prim).ComputeMassProperties(cylinder_info)
        # The orientation of an isotropic tensor is arbitrary (also for the SDK sphere fallback).
        rotation = (1., 0., 0., 0.) if len(set(diagonal)) == 1 else _quat(principal, str(key))[[3, 0, 1, 2]]
        ET.SubElement(node, "inertial", mass=str(mass * mass_unit), pos=_numbers(np.asarray(center)*length),
                      quat=_numbers(rotation), diaginertia=_numbers(np.asarray(diagonal)*mass_unit*length**2))
        for child in edges.get(key, ()):
            visit(child.body1, node, pose, child)

    visit(root, world, np.eye(4), mount)
    if visited != set(bodies):
        raise ValueError("USD rigid bodies must belong to a directed, connected tree")
    qcols = tuple(d[1] for d in drives)
    vcols = tuple(d[2] for d in drives)
    drive_names = tuple(d[0] for d in drives)
    nv = sum(v for _, v in widths)
    asset = MultibodyAsset(tuple(names), tuple(widths), tuple(positions), (0.,)*nv, drive_names,
                           qcols, vcols, tuple(limits), (), ())
    # Preserve vendor solver settings and break thresholds for inspection. The native
    # engines implement continuous articulation dynamics, without PhysX fracture events.
    metadata = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        for attr in prim.GetAuthoredAttributes():
            name = attr.GetName()
            if name.startswith(("physics:", "physx", "drive:", "xformOp:")) and attr.GetNumTimeSamples():
                raise NotImplementedError(f"{attr.GetPath()}: time-sampled USD physics")
            if name.startswith("physx") or name in {"physics:breakForce", "physics:breakTorque"}:
                metadata.append((str(attr.GetPath()), str(attr.Get())))
    record = AssetRecord(asset, str(path), sha256(source).hexdigest(), len(positions), nv, qcols, vcols,
                         gravity=gravity, dependencies=dependencies,
                         options={"enable_self_collisions": self_collision is not False,
                                  "usd_drives": tuple(drives), "usd_physics_metadata": tuple(metadata)},
                         names={"joint": names, "link": [p.name for p in links], "drive": drive_names,
                                "authored_joint": names + fixed_names, "prim_path": [str(p.GetPath()) for p in stage.Traverse()],
                                "joint_path": joint_paths, "link_path": tuple(map(str, links)),
                                "collider": tuple(s[0] for s in shapes), "collider_path": tuple(s[1] for s in shapes)})
    object.__setattr__(record, "_model_xml", ET.tostring(xml))
    return record
