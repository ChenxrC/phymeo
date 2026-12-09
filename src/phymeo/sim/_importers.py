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
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np

from ..builders._robot_mesh import _obj_path
from ..builders._robot_xml import _name
from ..builders.urdf import _read_tree, load_urdf
from ..core.scene import fingerprint
from ._model import AssetRecord, _vector


@dataclass(frozen=True)
class _Manifest:
    links: tuple[str, ...]
    joints: tuple[str, ...]
    meshes: tuple[tuple[str, str], ...]
    visuals: tuple[tuple[str, tuple[str, ...]], ...]


def _options(options):
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise TypeError("URDF options require a mapping")
    if set(options) - {"collapse_fixed_joints", "depth_first"}:
        raise ValueError("URDF options support only collapse_fixed_joints and depth_first")
    collapse = options.get("collapse_fixed_joints")
    depth_first = options.get("depth_first", False)
    if collapse is not None and not isinstance(collapse, (bool, np.bool_)):
        raise ValueError("collapse_fixed_joints must be bool or None")
    if not isinstance(depth_first, (bool, np.bool_)):
        raise ValueError("depth_first must be bool")
    return {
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
    return _Manifest(
        link_names, tuple(row[1] for row in incoming.values()), tuple(meshes), tuple(visuals)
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

    asset = load_urdf(path, gravity=gravity, source=source, resource_bytes=resources, **config)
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
    # Keep the verified XML for compilers that need authored link and inertia frames.
    object.__setattr__(record, "_urdf_source", source)
    cache[manifest_key] = manifest
    cache[key] = record
    return record
