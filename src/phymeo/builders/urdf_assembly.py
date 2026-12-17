"""Compose authored URDF bodies and mounted tools while retaining source identities."""

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ..dynamics.rotation import quaternion_matrix


@dataclass(frozen=True)
class UrdfAttachment:
    name: str
    source: str
    parent_link: str
    position: tuple
    orientation_xyzw: tuple


def _rpy(quat):
    matrix = quaternion_matrix(np.asarray([quat]))[0]
    horizontal = np.hypot(matrix[0, 0], matrix[1, 0])
    pitch = np.arctan2(-matrix[2, 0], horizontal)
    if horizontal < 1e-12:
        return np.arctan2(-matrix[1, 2], matrix[1, 1]), pitch, 0.
    return np.arctan2(matrix[2, 1], matrix[2, 2]), pitch, np.arctan2(matrix[1, 0], matrix[0, 0])


def _attach(root, tool):
    from .native_assembly import NativeAssetInstance
    from .native_resources import rename_urdf_joints, resolve_urdf_resources

    path = f"tool_attachments.{tool.name}"
    if not any(link.get("name") == tool.parent_link for link in root.findall("link")):
        raise ValueError(f"{path}: unknown mount link {tool.parent_link!r}")
    tool_root = ET.parse(tool.source).getroot()
    if tool_root.tag != "robot" or any(
        child.tag not in {"link", "joint", "material", "mujoco"} for child in tool_root
    ):
        raise ValueError(f"{path}: requires a URDF tool with links, joints and materials")
    if tool_root.findall(".//mesh"):
        compiler = root.find("mujoco/compiler")
        if compiler is not None and compiler.get("strippath") == "true":
            raise ValueError(f"{path}: tool mesh paths require strippath=false on the host robot")
        resolve_urdf_resources(tool_root, NativeAssetInstance(tool.name, tool.source))
    extension = tool_root.find("mujoco")
    if extension is not None:
        if extension.attrib or len(extension) != 1 or extension[0].tag != "compiler":
            raise ValueError(f"{path}: tool MJCF extensions only support resource location")
        if extension[0].attrib.keys() - {"meshdir", "assetdir", "strippath"}:
            raise ValueError(f"{path}: unsupported tool compiler options")
        tool_root.remove(extension)
    links = tool_root.findall("link")
    joints = tool_root.findall("joint")
    children = {row.attrib["link"] for joint in joints for row in joint.findall("child")}
    roots = [link.get("name") for link in links if link.get("name") not in children]
    if len(roots) != 1 or not roots[0]:
        raise ValueError(f"{path}: tool URDF requires one named root link")
    prefix = tool.name + "::"
    rename_urdf_joints(tool_root, {j.attrib["name"]: prefix + j.attrib["name"] for j in joints})
    for element in (*links, *tool_root.iter("material")):
        element.set("name", prefix + element.attrib["name"])
    for joint in joints:
        for tag in ("parent", "child"):
            end = joint.find(tag)
            end.set("link", prefix + end.attrib["link"])
    root.extend(tool_root)
    mount = ET.SubElement(root, "joint", name=prefix + "__tool_mount", type="fixed")
    ET.SubElement(mount, "parent", link=tool.parent_link)
    ET.SubElement(mount, "child", link=prefix + roots[0])
    rpy = _rpy(tool.orientation_xyzw)
    ET.SubElement(mount, "origin", xyz=" ".join(map(str, tool.position)),
                  rpy=" ".join(map(str, rpy)))


def compose_urdf(locator, *, source=None, dynamics=None, tools=()):
    """Return the composed source and public-to-local joint aliases for initial inputs."""
    path = str(locator)
    dynamics = dynamics or {}
    if not dynamics and not tools:
        return source, {}
    root = ET.fromstring(source if source is not None else Path(locator).read_bytes())
    for tool in tools:
        _attach(root, tool)
    joint_aliases = {}
    if tools:
        # PHYMEO requires asset-local joint inputs. Keep scoped tool links intact and
        # lower only joint identifiers to collision-free local names for compilation.
        joints = root.findall("joint")
        occupied = {joint.attrib["name"] for joint in joints}
        for index, joint in enumerate(joints):
            public = joint.attrib["name"]
            if "::" not in public:
                continue
            local = f"__attached_joint_{index}"
            while local in occupied:
                local += "_"
            occupied.add(local)
            joint_aliases[public] = local
        from .native_resources import rename_urdf_joints
        rename_urdf_joints(root, joint_aliases)
    links = {link.get("name"): link for link in root.findall("link")}
    for name, values in dynamics.items():
        field_path = f"{path}.body_overrides.{name}.dynamics"
        if name not in links:
            raise ValueError(f"{field_path}: body override references an unknown link")
        mass = links[name].find("inertial/mass")
        tensor = links[name].find("inertial/inertia")
        if mass is None or tensor is None:
            raise ValueError(f"{field_path}: body dynamics require authored inertial data")
        if "mass" in values:
            source_mass = float(mass.get("value", "nan"))
            if not np.isfinite(source_mass) or source_mass <= 0.0:
                raise ValueError(f"{field_path}: body mass override requires positive source mass")
            mass.set("value", str(values["mass"]))
            if "diag_inertia" not in values:
                ratio = values["mass"] / source_mass
                for key in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
                    tensor.set(key, str(float(tensor.get(key, "nan")) * ratio))
        if "diag_inertia" in values:
            # The public diagonal is expressed in link axes about the existing COM.
            origin = links[name].find("inertial/origin")
            if origin is not None:
                origin.attrib.pop("rpy", None)
            for key, value in zip(("ixx", "iyy", "izz"), values["diag_inertia"], strict=True):
                tensor.set(key, str(value))
            for key in ("ixy", "ixz", "iyz"):
                tensor.set(key, "0")
    return ET.tostring(root, encoding="unicode"), joint_aliases
