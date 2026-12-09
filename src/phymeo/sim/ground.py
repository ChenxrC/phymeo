"""Physical ground for newly assembled, Z-up MJCF scenes."""

from xml.etree import ElementTree as ET

import numpy as np

from ..builders.mjcf import _pose
from ..dynamics.rotation import quaternion_matrix

GROUND_RGBA = ".56 .58 .60 1"
GROUND_SIZE = "12 12 .1"
_ORIENTATION = {"quat", "euler", "axisangle", "xyaxes", "zaxis"}


def _inherit(parent, attrs):
    merged = dict(parent)
    if _ORIENTATION.intersection(attrs):
        for key in _ORIENTATION:
            merged.pop(key, None)
    merged.update(attrs)
    return merged


def _geom_defaults(root):
    classes = {"main": {}}

    def read(node, parent):
        geom = node.find("geom")
        values = _inherit(parent, {} if geom is None else geom.attrib)
        classes[node.get("class", "main")] = values
        for child in node.findall("default"):
            read(child, values)

    for node in root.findall("default"):
        read(node, classes["main"])
    return classes


def _unit(values):
    length = np.linalg.norm(values)
    if not np.isfinite(length) or length == 0:
        raise ValueError("ground requires a non-degenerate orientation")
    return values / length


def _align_z(direction):
    """Shortest rotation from the native plane normal +Z to a local direction."""
    z = _unit(np.asarray(direction))
    if z[2] == -1 and z[0] == z[1] == 0:
        return np.diag([1., -1., -1.])
    angle = np.arctan2(np.hypot(z[0], z[1]), z[2])
    if angle == 0:
        return np.eye(3)
    quat = np.r_[_unit([-z[1], z[0], 0]) * np.sin(angle / 2), np.cos(angle / 2)]
    return quaternion_matrix(quat[None])[0]


def _rotation(values, degrees, sequence):
    if not _ORIENTATION.intersection(values):
        return np.eye(3)
    if "axisangle" in values:
        x, y, z, angle = np.fromstring(values["axisangle"], sep=" ")
        angle = np.deg2rad(angle) if degrees else angle
        quat = np.r_[_unit([x, y, z]) * np.sin(angle / 2), np.cos(angle / 2)]
    elif "xyaxes" in values:
        x, y = np.fromstring(values["xyaxes"], sep=" ").reshape(2, 3)
        x = _unit(x)
        z = _unit(np.cross(x, y))
        return np.column_stack((x, np.cross(z, x), z))
    elif "zaxis" in values:
        return _align_z(np.fromstring(values["zaxis"], sep=" "))
    else:
        _, quat = _pose(ET.Element("orientation", values), "ground frame", degrees, sequence)
    return quaternion_matrix(quat[None])[0]


def _has_joint(node):
    return any(
        child.tag in ("joint", "freejoint") or (child.tag == "frame" and _has_joint(child))
        for child in node
    )


def ensure_mjcf_ground(root, *, enabled=True, terrain_geom=None, name="ground",
                       contype=1, conaffinity=1):
    """Return a fixed physical terrain geom, adding a Z=0 plane when needed.

    Pass an assembled MJCF root, before compilation. Existing physical upward
    planes and height fields take priority. Identify an authored finite terrain
    (such as a static mesh) with terrain_geom. A normal tabletop can coexist
    with a floor beneath it. Disabling insertion keeps the original tree intact.
    Pass collision bits appropriate to the scene's contact categories.
    """
    if root.tag != "mujoco":
        raise ValueError("expected a complete MJCF mujoco element")
    if type(enabled) is not bool:
        raise TypeError("enabled requires a boolean")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("ground name must be a nonempty string")
    if terrain_geom is not None and (not isinstance(terrain_geom, str) or not terrain_geom.strip()):
        raise ValueError("terrain_geom requires an authored geometry name")
    if any(type(bits) is not int or not 0 <= bits < 2**31 for bits in (contype, conaffinity)):
        raise ValueError("ground collision masks must be nonnegative signed 32-bit integers")
    body = root.find("worldbody")
    if body is None:
        raise ValueError("MJCF scene requires a worldbody")
    classes = _geom_defaults(root)
    compiler = root.find("compiler")
    degrees = compiler is None or compiler.get("angle", "degree") == "degree"
    sequence = "xyz" if compiler is None else compiler.get("eulerseq", "xyz")
    paired = {value for pair in root.findall("contact/pair") for key in ("geom1", "geom2")
              if (value := pair.get(key)) is not None}

    def surfaces(parent, orientation, inherited):
        for child in parent:
            if child.tag == "geom":
                cls = child.get("class", inherited)
                values = _inherit(classes[cls], child.attrib)
                geom_name = child.get("name")
                if not (int(values.get("contype", 1)) or int(values.get("conaffinity", 1))
                        or geom_name in paired):
                    continue
                if terrain_geom is not None:
                    if geom_name == terrain_geom:
                        yield child
                elif values.get("type") in ("plane", "hfield") or "hfield" in values:
                    normal_z = (orientation @ _rotation(values, degrees, sequence))[2, 2]
                    if normal_z > 1e-10:
                        yield child
            elif child.tag in ("body", "frame"):
                if child.tag == "body" and (_has_joint(child) or child.get("mocap") == "true"):
                    continue
                rotated = orientation @ _rotation(child.attrib, degrees, sequence)
                yield from surfaces(child, rotated, child.get("childclass", inherited))

    existing = next(surfaces(body, np.eye(3), "main"), None)
    if existing is not None:
        return existing
    if terrain_geom is not None:
        raise ValueError(f"no fixed collision geom named {terrain_geom!r} in the assembled scene")
    if not enabled:
        return None
    if not (contype or conaffinity):
        raise ValueError("a generated physical ground needs a nonzero collision mask")
    if root.find(".//include") is not None or body.find(".//attach") is not None:
        raise ValueError("expand MJCF includes/attachments before applying the ground policy")
    used = {geom.get("name") for geom in body.iter("geom")}
    unique = name
    suffix = 2
    while unique in used:
        unique = f"{name}_{suffix}"
        suffix += 1
    return ET.SubElement(body, "geom", name=unique, type="plane", pos="0 0 0", quat="1 0 0 0",
                         size=GROUND_SIZE, rgba=GROUND_RGBA, group="0",
                         contype=str(contype), conaffinity=str(conaffinity))
