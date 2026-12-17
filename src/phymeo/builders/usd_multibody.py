"""Lower the validated USD physics articulation to the multibody compiler's body tree."""

from collections import Counter
from xml.etree import ElementTree as ET

import numpy as np

from ..dynamics.robot_kinematics import forward_kinematics
from ..dynamics.rotation import matrix_quaternion, quaternion_matrix


def _numbers(values):
    return " ".join(format(float(x), ".17g") for x in values)


def _quat(rotation):
    return _numbers(matrix_quaternion(rotation)[[3, 0, 1, 2]])


def _inertia(body, mass, center, diagonal):
    ET.SubElement(body, "inertial", mass=str(float(mass)), pos=_numbers(center),
                  diaginertia=_numbers(diagonal))


def usd_multibody_input(asset):
    """Keep original body frames, joint anchors, SI limits, inertia and collision exclusions."""
    model = asset.model
    xml = ET.Element("mujoco", model=asset.name)
    ET.SubElement(xml, "compiler", angle="radian", inertiafromgeom="false")
    world = ET.SubElement(xml, "worldbody")
    links = (asset.root_link, *asset.link_names)
    q0 = np.zeros(len(asset.joint_names))
    geometry = forward_kinematics(model, q0)
    poses = [asset._authored_pose(i - 1, geometry) for i in range(len(links))]
    origin, basis = poses[0]
    bodies = [ET.SubElement(world, "body", name=links[0], pos=_numbers(origin), quat=_quat(basis))]
    if asset.root_inertia is not None:
        _inertia(bodies[0], *asset.root_inertia)
    for i, name in enumerate(asset.link_names):
        parent = 1 + int(model.parents[i])
        p, rotation = poses[i + 1]
        pp, pr = poses[parent]
        body = ET.SubElement(bodies[parent], "body", name=name,
                             pos=_numbers(pr.T @ (p - pp)), quat=_quat(pr.T @ rotation))
        bodies.append(body)
        anchor = np.asarray(asset.child_anchors_m[i])
        ET.SubElement(body, "joint", name=asset.joint_names[i], pos=_numbers(anchor),
                      axis=_numbers(model.joint_axis[i]),
                      type="hinge" if model.joint_types[i] == "revolute" else "slide",
                      limited="true", range=_numbers((asset.lower[i], asset.upper[i])))
        _inertia(body, model.mass[i], model.com[i] + anchor, model.inertia_diagonal[i])
    owners = {}
    counts = Counter(c.name for c in asset.collisions)
    for collider in asset.collisions:
        shape = collider.shape
        owners[shape.key] = collider.link_name
        quat = np.asarray(collider.origin_xyzw)
        if shape.kind == "sphere":
            kind, size = "sphere", (shape.radius,)
        elif shape.kind == "hull":
            axes = quaternion_matrix(quat[None])[0]
            size = np.ptp(np.asarray(collider.local_vertices) @ axes, axis=0) / 2
            kind = "box"
        else:
            raise ValueError(f"{collider.name}: unsupported USD collider {shape.kind}")
        label = collider.name if counts[collider.name] == 1 else f"{collider.link_name}::{collider.name}"
        ET.SubElement(bodies[collider.link_index + 1], "geom", name=label, type=kind,
                      size=_numbers(size), pos=_numbers(collider.origin_xyz), quat=_numbers(quat[[3, 0, 1, 2]]))
    excluded = tuple(sorted({(owners[a], owners[b]) for a, b in asset.collision_model.excluded
                             if owners[a] != owners[b]}))
    return ET.tostring(xml), excluded
