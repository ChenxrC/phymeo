"""MJCF mesh resources, contact geometry and display instances in authored frames."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ..dynamics.rotation import matrix_quaternion, quaternion_matrix
from ..geometry.visual import VisualInstance, VisualScene
from ._native_mesh import mesh_from_arrays, read_mesh
from ._phycore_stl import compile_convex_mesh
from ._robot_xml import _attributes, _child, _children, _numbers
from .mjcf import _pose
from .native_assembly import NativeStaticShape

_WIDTHS = {"sphere": 1, "box": 3, "capsule": 2, "cylinder": 2, "ellipsoid": 3, "plane": 3}


class MjcfGeometry:
    def __init__(self, root, asset):
        compiler = root.find("compiler")
        options = {} if compiler is None else compiler.attrib
        self.asset = asset
        self.degrees = options.get("angle", "degree") == "degree"
        self.sequence = options.get("eulerseq", "xyz")
        if len(self.sequence) != 3 or any(c not in "xyzXYZ" for c in self.sequence):
            raise ValueError("invalid MJCF compiler eulerseq")
        group_range = tuple(int(x) for x in options.get("inertiagrouprange", "0 5").split())
        if len(group_range) != 2 or group_range[0] > group_range[1]:
            raise ValueError("invalid MJCF inertia group range")
        self.group_range = group_range
        self.inertia_mode = options.get("inertiafromgeom", "auto")
        if self.inertia_mode not in {"auto", "true", "false"}:
            raise ValueError("invalid MJCF inertiafromgeom")
        self.heightfields = {}
        self.terrain_visuals = {}
        self.pair_geoms = {pair.get(k) for pair in root.findall('contact/pair') for k in ('geom1', 'geom2') if pair.get(k)}
        self.meshes = {}
        self.materials = {}
        self.convex = {}
        self.indices = {}
        self.instances = []
        self.names = set()
        self.defaults = {"main": {}}
        for element in root.findall("default"):
            self._defaults(element, {}, True)
        directory = Path(asset.path).parent / options.get("meshdir", options.get("assetdir", ""))
        strip = options.get("strippath", "false")
        if strip not in {"true", "false"}:
            raise ValueError("invalid MJCF strippath")
        for assets in root.findall("asset"):
            _attributes(assets, set(), "MJCF asset")
            _children(assets, {"mesh", "material", "hfield"}, "MJCF asset")
            for node in assets:
                node = self.effective(node, "main")
                if node.tag == "hfield":
                    from ._mjcf_heightfield import read_heightfield
                    name, terrain = read_heightfield(node, directory, strip, asset)
                    if name in self.heightfields:
                        raise ValueError(f"duplicate MJCF heightfield {name!r}")
                    self.heightfields[name] = terrain
                    continue
                if node.tag == "material":
                    _attributes(node, {"name", "rgba"}, "MJCF material")
                    _children(node, set(), "MJCF material")
                    name = node.get("name")
                    if not name or name in self.materials:
                        raise ValueError(f"invalid or duplicate MJCF material {name!r}")
                    self.materials[name] = tuple(_numbers(node, "rgba", 4, name, (1., 1., 1., 1.)))
                    continue
                _attributes(node, {"name", "file", "content_type", "scale", "vertex", "face",
                                   "texcoord", "refpos", "refquat"}, "MJCF mesh")
                _children(node, set(), "MJCF mesh")
                filename = node.get("file")
                name = node.get("name") or (Path(filename).stem if filename else "")
                if not name or name in self.meshes:
                    raise ValueError(f"invalid or duplicate MJCF mesh {name!r}")
                public = f"{asset.name}::mesh::{name}"
                scale = _numbers(node, "scale", 3, name, (1., 1., 1.))
                has_reference = "refpos" in node.attrib or "refquat" in node.attrib
                input_scale = (1., 1., 1.) if has_reference else scale
                if filename:
                    if {"vertex", "face", "texcoord"} & node.attrib.keys():
                        raise ValueError(f"{name}: mixed external and inline mesh data")
                    path = directory / (Path(filename.replace("\\", "/")).name if strip == "true" else filename)
                    mesh = read_mesh(public, path, input_scale, content_type=node.get("content_type"), content=asset.mesh_bytes(path))
                else:
                    if "vertex" not in node.attrib or "content_type" in node.attrib:
                        raise ValueError(f"{name}: inline MJCF mesh requires vertex data")
                    faces = [int(v) for v in node.get("face", "").split()] if "face" in node.attrib else None
                    uvs = np.asarray(node.get("texcoord").split(), float).reshape(-1, 2) if "texcoord" in node.attrib else None
                    mesh = mesh_from_arrays(public, np.asarray(node.attrib["vertex"].split(), float),
                                            faces, input_scale, uvs=uvs)
                if has_reference:
                    center = _numbers(node, "refpos", 3, name, (0., 0., 0.))
                    quat = _numbers(node, "refquat", 4, name, (1., 0., 0., 0.))[[1, 2, 3, 0]]
                    magnitude = np.linalg.norm(quat)
                    if not np.isfinite(magnitude) or magnitude == 0:
                        raise ValueError(f"{name}: invalid mesh reference quaternion")
                    rotation = quaternion_matrix((quat / magnitude)[None])[0]
                    mesh = mesh_from_arrays(public, (mesh.vertices - center) @ rotation,
                                            mesh.triangles, scale, uvs=mesh.uvs)
                self.meshes[name] = mesh

    def _defaults(self, node, parent, top):
        _attributes(node, {"class"}, "MJCF default")
        _children(node, {"geom", "mesh", "material", "default"}, "MJCF geometry defaults")
        name = node.get("class", "main" if top else "")
        if not name or name in self.defaults and not (top and name == "main"):
            raise ValueError(f"invalid or duplicate MJCF default class {name!r}")
        attrs = dict(parent)
        for tag in ("geom", "mesh", "material"):
            child = _child(node, tag, name, required=False)
            if child is not None:
                _children(child, set(), name)
                attrs[tag] = {**attrs.get(tag, {}), **child.attrib}
        self.defaults[name] = attrs
        for child in node.findall("default"):
            self._defaults(child, attrs, False)

    def effective(self, node, inherited):
        values = dict(node.attrib)
        name = values.pop("class", inherited)
        if name not in self.defaults:
            raise ValueError(f"unknown MJCF default class {name!r}")
        if len(node):
            raise ValueError(f"MJCF <{node.tag}> cannot have children")
        return ET.Element(node.tag, {**self.defaults[name].get(node.tag, {}), **values})

    def read(self, node, label, body, friction_override, inherited="main"):
        geom = self.effective(node, inherited)
        _attributes(geom, {"name", "type", "mesh", "hfield", "size", "pos", "quat", "euler", "friction", "condim",
                           "contype", "conaffinity", "rgba", "material", "group", "mass", "density"}, label)
        if label in self.names:
            raise ValueError(f"duplicate MJCF geometry {label!r}")
        self.names.add(label)
        kind = geom.get("type", "hfield" if "hfield" in geom.attrib else "mesh" if "mesh" in geom.attrib else "sphere")
        ref = geom.get("mesh")
        mesh = None
        terrain = {}
        if kind == "hfield":
            name = geom.get("hfield")
            if name not in self.heightfields or ref is not None:
                raise ValueError(f"{label}: invalid heightfield reference {name!r}")
            if body is not None:
                raise NotImplementedError(f"{label}: MJCF heightfield must be attached to world")
            sizes, grid = self.heightfields[name]
            kind, size = "heightfield", sizes[:3]
            terrain = {"heightfield": grid, "heightfield_base": sizes[3]}
        elif "hfield" in geom.attrib:
            raise ValueError(f"{label}: hfield asset requires heightfield geometry")
        elif kind == "mesh":
            if ref not in self.meshes:
                raise ValueError(f"{label}: unknown MJCF mesh {ref!r}")
            if ref not in self.convex:
                self.convex[ref] = compile_convex_mesh(self.meshes[ref], allow_planar=True)
            mesh = self.convex[ref]
            size = tuple(np.ptp(mesh.visual.vertices, axis=0) / 2.)
            if "size" in geom.attrib:
                # Mesh dimensions are owned by the mesh asset. MJCF ignores geom size.
                vals = np.asarray(geom.attrib["size"].split(), float)
                if not 1 <= len(vals) <= 3 or not np.isfinite(vals).all():
                    raise ValueError(f"{label}: invalid mesh geom size")
        else:
            if ref is not None or kind not in _WIDTHS:
                raise NotImplementedError(f"{label}: unsupported MJCF geom type {kind!r} with mesh {ref!r}")
            width = len(geom.get("size", "").split())
            if not _WIDTHS[kind] <= width <= 3:
                raise ValueError(f"{label}: invalid {kind} size")
            size = tuple(_numbers(geom, "size", width, label)[:_WIDTHS[kind]])
        pos, rot = _pose(geom, label, self.degrees, self.sequence)
        if body is None:
            base = quaternion_matrix(np.asarray([self.asset.orientation_xyzw]))[0]
            pos = self.asset.position + base @ pos
            rot = matrix_quaternion(base @ quaternion_matrix(rot[None])[0])
        friction = tuple(_numbers(geom, "friction", 3, label, (1., .005, .0001)))
        if friction_override is not None:
            friction = (friction_override, *friction[1:])
        contact = tuple(int(geom.get(k, "1")) for k in ("contype", "conaffinity"))
        if any(not -(1 << 31) <= mask < (1 << 31) for mask in contact):
            raise ValueError(f"{label}: collision masks must fit signed 32-bit integers")
        shape = NativeStaticShape(label, kind, size, tuple(pos), tuple(rot), friction,
                                  int(geom.get("condim", "3")), mesh=mesh, visible=False, **terrain)
        material = geom.get("material")
        if material is not None and material not in self.materials:
            raise ValueError(f"{label}: unknown MJCF material {material!r}")
        color = self.materials.get(material, (.5, .5, .5, 1.))
        rgba = tuple(_numbers(geom, "rgba", 4, label, color))
        display_mesh = mesh.visual.name if mesh else None
        if kind == "heightfield":
            display_mesh = f"{self.asset.name}::hfield::{name}"
            self.terrain_visuals[display_mesh] = name
        self.instances.append(VisualInstance(label, body, "mesh" if display_mesh else kind,
                                             () if display_mesh else size, tuple(pos), tuple(rot),
                                             rgba, mesh=display_mesh,
                                             visible=rgba[3] > 0))
        return geom, shape, contact != (0, 0) or geom.get("name") in self.pair_geoms

    def collision_row(self, shape, body):
        mesh_id = None
        if shape.mesh is not None:
            key = shape.mesh.visual.name
            mesh_id = self.indices.setdefault(key, len(self.indices))
        return (shape.name, body, shape.kind, shape.size, shape.position, shape.orientation_xyzw,
                shape.friction, shape.contact_dim, mesh_id)

    def collision_meshes(self):
        by_name = {mesh.visual.name: mesh for mesh in self.convex.values()}
        return tuple(by_name[name] for name in self.indices)

    def visual_scene(self):
        used = {inst.mesh for inst in self.instances}
        from ._mjcf_heightfield import terrain_surface
        meshes = [m for m in self.meshes.values() if m.name in used]
        for key, asset in self.terrain_visuals.items():
            meshes.append(terrain_surface(key, *self.heightfields[asset]))
        return VisualScene(tuple(self.instances), tuple(meshes))
