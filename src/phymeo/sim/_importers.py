"""Content-checked fixed-base URDF authoring records, without a runtime or solver.

``joint`` names follow active scalar Q/V order. ``link`` names enumerate authored
frames in root-first loader traversal order, including fixed/folded frames;
their catalog ordinal is not a DOF or a physical body index. ``authored_joint``
includes fixed joints in XML order. The parsed asset's sites/LinkCollision owners
remain the authority for mapping authored frames to physical owners.

``collider`` enumerates asset.collisions using qualified names formed as
quote(link, safe="") + "/" + quote(local_name, safe=""). ``collider:<link>``
retains exact local names and per-link ordinals. ``visual``/``visual:<link>``
are separate catalogs in authored order; unnamed entries use visual_<ordinal>.
Visual resources and OBJ material files remain ignored, as in the physics loader.
Only collision OBJ bytes are physical dependencies. Ambiguous duplicate visual
names on one link are rejected by this authoring API.
"""

import hashlib
import os
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import quote

import numpy as np

from ..builders._robot_mesh import _obj_path
from ..builders._robot_xml import _name, _number
from ..builders.urdf import _read_tree, load_urdf
from ..core.scene import fingerprint
from ._model import AssetRecord, _vector


@dataclass(frozen=True)
class _Manifest:
    links: tuple[str, ...]
    joints: tuple[str, ...]
    meshes: tuple[tuple[str, str], ...]
    visuals: tuple[tuple[str, tuple[str, ...]], ...]
    multibody: bool = False
    friction: tuple = ()


def _options(options):
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise TypeError("URDF options require a mapping")
    if set(options) - {"collapse_fixed_joints", "depth_first", "enable_self_collisions"}:
        raise ValueError("URDF options support collapse_fixed_joints, depth_first and enable_self_collisions")
    collapse = options.get("collapse_fixed_joints")
    depth_first = options.get("depth_first", False)
    if collapse is not None and not isinstance(collapse, (bool, np.bool_)):
        raise ValueError("collapse_fixed_joints must be bool or None")
    if not isinstance(depth_first, (bool, np.bool_)):
        raise ValueError("depth_first must be bool")
    collision = options.get("enable_self_collisions", True)
    if type(collision) is not bool:
        raise TypeError("enable_self_collisions must be bool")
    return {
        **({"enable_self_collisions": False} if not collision else {}),
        "collapse_fixed_joints": None if collapse is None else bool(collapse),
        "depth_first": bool(depth_first),
    }


def _canonical(resolved):
    # Path.resolve unifies relative/dot/symlink aliases; Windows case aliases also
    # share one identity. Distinct resolved paths (including hard links) stay distinct.
    return Path(os.path.normcase(str(resolved)))


def _bytes(path, label):
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read {label}: {path}") from exc


def _needs_multibody_joint(joint):
    # Point constraints can start outside the interval. Use the same physical
    # catalog as explicit articulation imports, even without a dynamics tag.
    kind = joint.get("type")
    if kind in {"planar", "floating", "continuous"} or any(
        joint.find(tag) is not None for tag in ("mimic", "calibration", "safety_controller", "dynamics")
    ):
        return True
    limit = joint.find("limit")
    if kind not in {"revolute", "prismatic"} or limit is None:
        return False
    where = f"joint {joint.get('name')!r} limit"
    return _number(limit, "lower", where) == _number(limit, "upper", where)


def _manifest(path, source, depth_first):
    _, root, links, order, incoming = _read_tree(path, source, depth_first=depth_first)
    link_names = (root, *order)
    meshes, visuals = [], []
    for link_name in link_names:
        link = links[link_name]
        for ordinal, collision in enumerate(link.findall("collision")):
            name = collision.get("name", f"collision_{ordinal}").strip()
            where = f"link {link_name!r} collision {name!r}"
            for mesh in collision.findall("geometry/mesh"):
                meshes.append((_name(mesh, "filename", where), where))
        local_visuals = tuple(
            visual.get("name", f"visual_{i}").strip()
            for i, visual in enumerate(link.findall("visual"))
        )
        if any(not name for name in local_visuals) or len(set(local_visuals)) != len(local_visuals):
            raise ValueError(f"link {link_name!r} requires nonempty unique visual names")
        visuals.append((link_name, local_visuals))
    joints = [row[2] for row in incoming.values()]
    multibody = any(_needs_multibody_joint(j) for j in joints)
    friction = tuple((j.get("name"), float(d.get("friction"))) for j in joints
                     if (d := j.find("dynamics")) is not None and d.get("friction") is not None)
    return _Manifest(
        link_names, tuple(row[1] for row in incoming.values()), tuple(meshes), tuple(visuals), multibody, friction
    )


def _qualified(link, name):
    return f"{quote(link, safe='')}/{quote(name, safe='')}"


def _names(asset, manifest):
    collisions = {link: [] for link in manifest.links}
    for collider in asset.collisions:
        collisions[collider.link_name].append(collider.name)
    result = {
        "joint": asset.joint_names,
        "link": manifest.links,
        "authored_joint": manifest.joints,
        "collider": tuple(_qualified(c.link_name, c.name) for c in asset.collisions),
        "visual": tuple(
            _qualified(link, name) for link, names in manifest.visuals for name in names
        ),
    }
    result.update({f"collider:{link}": tuple(names) for link, names in collisions.items()})
    result.update({f"visual:{link}": names for link, names in manifest.visuals})
    return result


def _multibody_urdf_record(path, source, gravity, config, manifest, resources, dependencies, *, floating=False):
    from ..builders.native_assembly import NativeAssetInstance
    from ..builders.primitive_phycore import compile_phymeo_native
    from ._multibody_asset import describe_assets

    # This catalog comes from the same compiler that binds product scenes.
    meshes = tuple((str(p), v) for p, v in resources.items())
    instance = NativeAssetInstance("asset", path, drive_mode="scalar_pd",
                                   urdf_xml=source.decode(), prepare_follower_drives=True,
                                   floating=floating, mesh_files=meshes)
    template = compile_phymeo_native(timestep=.001, gravity=gravity, integrator="euler",
                                     static_shapes=(), rigid_shapes=(), assets=(instance,))
    asset = dict(describe_assets(template))["asset"]
    if floating:
        asset = replace(asset, floating_base=True)
    record = AssetRecord(asset, path.as_posix(), hashlib.sha256(source).hexdigest(),
                         len(asset.initial_q), len(asset.initial_qd),
                         asset.drive_q, asset.drive_v, gravity=gravity, options=config,
                         dependencies=dependencies, names={
                             "joint": asset.joint_names, "drive": asset.drive_names, "link": manifest.links,
                             "authored_joint": manifest.joints,
                             "collider": tuple(name.removeprefix("asset::") for name, _ in template.shape_bindings),
                         })
    object.__setattr__(record, "_mesh_files", meshes)
    object.__setattr__(record, "_urdf_friction", manifest.friction)
    object.__setattr__(record, "_urdf_source", source)
    return record


def read_urdf(path, *, gravity, options=None, _cache=None) -> AssetRecord:
    """Read one physical byte snapshot and return an owned immutable AssetRecord.

    Options are collapse_fixed_joints (None/bool, default None) and depth_first
    (bool, default False), using the existing loader's semantics. All active scalar
    joints initially appear in D order; a builder can explicitly select fewer.

    Pass the builder's private dict as _cache. Each call rereads XML and every
    collision OBJ, so edits, removed files and redirected aliases cannot reuse a
    stale record. Identical content/configuration at one canonical source path
    returns the same record without repeating XML or physical parsing. Different
    canonical source paths stay distinct even when their bytes match: relative
    dependency resolution and provenance are part of the cache identity.

    The parser receives exactly the bytes hashed here. It never reopens an OBJ
    or silently falls back to disk when a dependency is absent from that snapshot.
    This is an explicit collection of input bytes, not a filesystem transaction.
    Failed imports do not add entries to the caller's cache.
    """
    config = _options(options)
    gravity = tuple(float(v) for v in _vector(gravity, 3, "gravity"))
    if _cache is not None and not isinstance(_cache, MutableMapping):
        raise TypeError("the builder URDF cache requires a mutable mapping")
    cache = {} if _cache is None else _cache
    try:
        path = _canonical(Path(path).resolve(strict=True))
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"cannot resolve URDF source: {path}") from exc
    source = _bytes(path, "URDF source")
    source_sha = hashlib.sha256(source).hexdigest()
    manifest_key = ("sim-urdf-manifest-v1", path.as_posix(), source_sha, config["depth_first"])
    manifest = cache.get(manifest_key)
    if manifest is None:
        manifest = _manifest(path, source, config["depth_first"])
    elif type(manifest) is not _Manifest:
        raise TypeError("invalid builder URDF manifest cache entry")

    resources = {}
    for file, where in manifest.meshes:
        resolved = _canonical(_obj_path(path, file, where=where))
        if resolved not in resources:
            resources[resolved] = _bytes(resolved, "collision OBJ")
    dependencies = tuple(
        sorted(
            (resource.as_posix(), hashlib.sha256(data).hexdigest())
            for resource, data in resources.items()
        )
    )
    key = (
        "sim-urdf-record-v1",
        path.as_posix(),
        source_sha,
        dependencies,
        fingerprint((gravity, config)),
    )
    cached = cache.get(key)
    if cached is not None:
        if type(cached) is not AssetRecord:
            raise TypeError("invalid builder URDF asset cache entry")
        return cached

    if manifest.multibody:
        record = _multibody_urdf_record(path, source, gravity, config, manifest, resources, dependencies)
        cache[manifest_key] = manifest
        cache[key] = record
        return record
    asset = load_urdf(path, gravity=gravity, source=source, resource_bytes=resources,
                      collapse_fixed_joints=config["collapse_fixed_joints"], depth_first=config["depth_first"])
    n = asset.model.dof_count
    record = AssetRecord(
        asset=asset,
        source=path.as_posix(),
        source_sha256=source_sha,
        nq=n,
        nv=n,
        drive_q_indices=tuple(range(n)),
        drive_v_indices=tuple(range(n)),
        gravity=gravity,
        options=config,
        dependencies=dependencies,
        names=_names(asset, manifest),
    )
    object.__setattr__(record, "_mesh_files", tuple((str(p), v) for p, v in resources.items()))
    # Keep the verified XML for compilers that need authored link and inertia frames.
    object.__setattr__(record, "_urdf_source", source)
    cache[manifest_key] = manifest
    cache[key] = record
    return record
