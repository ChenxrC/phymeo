"""Immutable format records and SI catalogs for PHYMEO scene authoring."""

import hashlib
from collections.abc import Mapping, MutableMapping
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET

import numpy as np

from ..builders._mjcf_include import expand_includes
from ..builders._robot_mesh import _obj_path
from ..builders._robot_xml import _name
from ..builders.floating_urdf import load_floating_urdf
from ..builders.mjcf import load_mjcf
from ..builders.usd import load_usd
from ..core.scene import fingerprint
from ._importers import (
    _bytes,
    _canonical,
    _Manifest,
    _manifest,
    _multibody_urdf_record,
    _names,
    _qualified,
)
from ._model import AssetRecord, _vector


def _options(options, format_name, *, floating=False):
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise TypeError(f"{format_name} options require a mapping")
    allowed = {"collapse_fixed_joints", "depth_first"} if floating else set()
    if set(options) - allowed:
        raise ValueError(f"unsupported {format_name} parser options: {sorted(set(options) - allowed)}")
    if not floating:
        return {}
    result = {}
    for name in ("collapse_fixed_joints", "depth_first"):
        value = options.get(name, False)
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"floating URDF {name} must be bool")
        result[name] = bool(value)
    return result


def _input(path, gravity, cache, format_name):
    if cache is not None and not isinstance(cache, MutableMapping):
        raise TypeError(f"the builder {format_name} cache requires a mutable mapping")
    try:
        resolved = _canonical(Path(path).resolve(strict=True))
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"cannot resolve {format_name} source: {path}") from exc
    source = _bytes(resolved, f"{format_name} source")
    gravity = tuple(float(v) for v in _vector(gravity, 3, "gravity"))
    return resolved, source, gravity, {} if cache is None else cache


def _resources(paths):
    resources = {path: _bytes(path, "collision OBJ") for path in sorted(set(paths))}
    dependencies = tuple(
        (path.as_posix(), hashlib.sha256(data).hexdigest()) for path, data in resources.items()
    )
    return resources, dependencies


def _key(format_name, path, source, dependencies, gravity, config):
    return (
        "sim-format-record-v1", format_name, path.as_posix(), hashlib.sha256(source).hexdigest(),
        dependencies, fingerprint((gravity, config)),
    )


def _cached(cache, key):
    result = cache.get(key)
    if result is not None and type(result) is not AssetRecord:
        raise TypeError("invalid builder format asset cache entry")
    return result


def _record(asset, path, source, gravity, config, dependencies, names, *, floating=False):
    n = len(asset.joint_names)
    q_offset, v_offset = (7, 6) if floating else (0, 0)
    return AssetRecord(
        asset=asset, source=path.as_posix(), source_sha256=hashlib.sha256(source).hexdigest(),
        nq=n + q_offset, nv=n + v_offset,
        drive_q_indices=tuple(range(q_offset, q_offset + n)),
        drive_v_indices=tuple(range(v_offset, v_offset + n)),
        gravity=gravity, options=config, dependencies=dependencies, names=names,
    )


def _mjcf_dependencies(root, path):
    compiler = root.find("compiler")
    meshdir = None if compiler is None else compiler.get("meshdir")
    declarations = {}
    for mesh in root.findall("asset/mesh"):
        if "name" in mesh.attrib:
            name = _name(mesh, "name", "MJCF mesh")
        else:
            file = _name(mesh, "file", "MJCF mesh")
            name = PurePosixPath(file.replace("\\", "/")).stem
        if name in declarations:
            raise ValueError(f"duplicate MJCF mesh asset name {name!r}")
        declarations[name] = mesh
    paths = []
    for geom in root.findall(".//geom"):
        try:
            masks = int(geom.get("contype", "1")), int(geom.get("conaffinity", "1"))
        except ValueError as exc:
            raise ValueError("MJCF geom has invalid collision masks") from exc
        if masks == (0, 0) or "mesh" not in geom.attrib:
            continue
        name = _name(geom, "mesh", "MJCF collision geom")
        if name not in declarations:
            raise ValueError(f"MJCF collision geom refers to unknown mesh {name!r}")
        paths.append(_canonical(_obj_path(
            path, _name(declarations[name], "file", f"MJCF mesh {name!r}"),
            meshdir=meshdir, where=f"MJCF mesh {name!r}"
        )))
    return paths


def read_mjcf(path, *, gravity, options=None, _cache=None) -> AssetRecord:
    """Snapshot fixed-root MJCF XML and used collision OBJs; options must be empty."""
    config = _options(options, "MJCF")
    path, source, gravity, cache = _input(path, gravity, _cache, "MJCF")
    try:
        root = ET.fromstring(source)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid MJCF XML in {path}: {exc}") from exc
    from ..builders._mjcf_declarations import assign_anonymous_names
    includes = expand_includes(root, path)
    expanded = ET.tostring(root, encoding="utf-8") if includes else source
    assign_anonymous_names(root)
    resources, dependencies = _resources(_mjcf_dependencies(root, path))
    dependencies = includes + dependencies
    key = _key("mjcf", path, source, dependencies, gravity, config)
    cached = _cached(cache, key)
    if cached is not None:
        return cached
    asset = load_mjcf(path, gravity=gravity, source=expanded, resource_bytes=resources)
    links = (asset.root_link, *asset.link_names)
    visuals = tuple(
        (body.get("name"), tuple(
            geom.get("name", f"geom_{ordinal}").strip()
            for ordinal, geom in enumerate(body.findall("geom"))
            if (int(geom.get("contype", "1")), int(geom.get("conaffinity", "1"))) == (0, 0)
        )) for body in root.findall(".//body")
    )
    names = _names(asset, _Manifest(links, asset.joint_names, (), visuals))
    record = _record(asset, path, source, gravity, config, dependencies, names)
    object.__setattr__(record, "_mesh_files", tuple((str(p), v) for p, v in resources.items()))
    object.__setattr__(record, "_model_xml", expanded)
    cache[key] = record
    return record


def _floating_manifest(path, source, depth_first):
    try:
        root = ET.fromstring(source)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid URDF XML in {path}: {exc}") from exc
    if root.findall("joint"):
        return _manifest(path, source, depth_first)
    links = root.findall("link")
    if root.tag != "robot" or len(links) != 1:
        raise ValueError("floating URDF requires exactly one connected root")
    link = links[0]
    name = _name(link, "name", "floating root link")
    meshes = tuple(
        (_name(mesh, "filename", f"root {name!r} collision"), f"root {name!r} collision")
        for mesh in link.findall("collision/geometry/mesh")
    )
    visuals = tuple(
        visual.get("name", f"visual_{i}").strip() for i, visual in enumerate(link.findall("visual"))
    )
    if any(not label for label in visuals) or len(set(visuals)) != len(visuals):
        raise ValueError(f"root link {name!r} requires nonempty unique visual names")
    return _Manifest((name,), (), meshes, ((name, visuals),))


def read_floating_urdf(path, *, gravity, options=None, _cache=None) -> AssetRecord:
    """Snapshot a massive free root and scalar children, with Q=7+n and V=6+n.

    Root translation/quaternion are unactuated. D maps explicitly to Q[7:] and
    V[6:]. Fixed-joint folding is opt-in, and root-only assets have D=0. The
    ModelBuilder.add_urdf(fixed_base=False) uses this floating layout.
    """
    config = _options(options, "floating URDF", floating=True)
    path, source, gravity, cache = _input(path, gravity, _cache, "floating URDF")
    manifest = _floating_manifest(path, source, config["depth_first"])
    resources, dependencies = _resources(
        _canonical(_obj_path(path, file, where=where)) for file, where in manifest.meshes
    )
    key = _key("floating-urdf", path, source, dependencies, gravity, config)
    cached = _cached(cache, key)
    if cached is not None:
        return cached
    if manifest.multibody:
        record = _multibody_urdf_record(path, source, gravity, config, manifest, resources, dependencies,
                                        floating=True)
        cache[key] = record
        return record
    asset = load_floating_urdf(path, gravity=gravity, source=source, resource_bytes=resources, **config)
    record = _record(
        asset, path, source, gravity, config, dependencies, _names(asset, manifest), floating=True,
    )
    object.__setattr__(record, "_urdf_source", source)
    object.__setattr__(record, "_mesh_files", tuple((str(p), v) for p, v in resources.items()))
    cache[key] = record
    return record


def _usd_stage(source):
    try:
        text = source.decode("utf-8-sig")
    except UnicodeError as exc:
        raise ValueError("E_FORMAT: frozen USD import requires UTF-8 USDA text") from exc
    if not text.lstrip().startswith("#usda"):
        raise ValueError("E_FORMAT: frozen USD import requires USDA text")
    if "@" in text:
        raise ValueError("E_DEPENDENCY: frozen USD subset excludes external asset-path tokens")
    try:
        from pxr import Sdf, Usd
    except ImportError as exc:
        raise ImportError("E_DEPENDENCY: read_usd requires optional usd-core (phymeo[usd])") from exc
    layer = Sdf.Layer.CreateAnonymous("phymeo-frozen.usda")
    if not layer.ImportFromString(text):
        raise ValueError("could not parse frozen USDA text")
    if layer.subLayerPaths or layer.GetExternalReferences():
        raise ValueError("E_DEPENDENCY: frozen USD subset excludes external composition")
    stage = Usd.Stage.Open(layer)
    if not stage or stage.GetCompositionErrors():
        raise ValueError("could not compose frozen USDA text")
    return stage


def _usd_names(stage, asset):
    from pxr import UsdPhysics

    links = (asset.root_link, *asset.link_names)
    bodies, joints, colliders = {}, {}, {}
    paths = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        paths.append(path)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies[prim.GetName()] = path
        if prim.IsA(UsdPhysics.Joint):
            joints[prim.GetName()] = path
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                continue
            owner = prim
            while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                owner = owner.GetParent()
            colliders[_qualified(owner.GetName(), prim.GetName())] = path
    names = _names(asset, _Manifest(links, tuple(joints), (), ()))
    names.update(
        prim_path=tuple(paths),
        link_path=tuple(bodies[name] for name in links),
        joint_path=tuple(joints[name] for name in asset.joint_names),
        collider_path=tuple(colliders[name] for name in names["collider"]),
    )
    return names


def read_usd(path, *, gravity, options=None, _cache=None) -> AssetRecord:
    """Resolve and freeze an OpenUSD articulation, including its composed physics."""
    config = _options(options, "USD")
    path, source, gravity, cache = _input(path, gravity, _cache, "USD")
    suffix = path.suffix.lower()
    if suffix not in {".usd", ".usda", ".usdc", ".usdz"}:
        raise ValueError("E_FORMAT: expected a USD layer or package")
    if ((suffix == ".usdc" and not source.startswith(b"PXR-USDC"))
            or (suffix == ".usdz" and not source.startswith(b"PK"))):
        raise ValueError("E_FORMAT: invalid USD crate or package header")
    stage = None
    dependencies = ()
    if suffix in {".usd", ".usda"} and source.lstrip().startswith(b"#usda") and b"@" not in source:
        key = _key("usd", path, source, (), gravity, config)
    else:
        try:
            from pxr import Usd
        except ImportError as exc:
            raise ImportError("E_DEPENDENCY: read_usd requires optional usd-core (phymeo[usd])") from exc
        try:
            stage = Usd.Stage.Open(str(path))
        except RuntimeError as exc:
            raise ValueError(f"E_FORMAT: cannot open USD {path}") from exc
        if not stage or stage.GetCompositionErrors():
            raise ValueError(f"E_DEPENDENCY: could not compose USD {path}")
        flattened = stage.Flatten(addSourceFileComment=False).ExportToString().encode()
        dependencies = (("composed-stage", hashlib.sha256(flattened).hexdigest()),)
        key = _key("usd", path, source, dependencies, gravity, config)
    cached = _cached(cache, key)
    if cached is not None:
        return cached
    if stage is None:
        stage = _usd_stage(source)
    from ..builders.usd_free_articulation import free_articulation_record
    record = free_articulation_record(stage, path, source, gravity, dependencies)
    if record is not None:
        cache[key] = record
        return record
    asset = load_usd(stage, gravity=gravity)
    record = _record(asset, path, source, gravity, config, dependencies, _usd_names(stage, asset))
    from ..builders.usd_multibody import usd_multibody_input
    xml, excluded = usd_multibody_input(asset)
    object.__setattr__(record, "_model_xml", xml)
    object.__setattr__(record, "_excluded_links", excluded)
    cache[key] = record
    return record
