"""Physics input overrides shared by file importers and command-driven scene editors."""

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from ..builders._mjcf_include import expand_includes
from ..builders.native_assembly import NativeAssetInstance, NativeJointInput
from ._format_importers import read_usd


@dataclass(frozen=True)
class ArticulationOptions:
    """Instance physics in source joint/body names. Quaternions are XYZW, values are SI."""
    joint_inputs: tuple = ()
    joint_coordinates: tuple = ()
    joint_defaults: tuple = ()
    self_collision: bool = True
    snapshot_urdf: str | None = None
    resource_roots: tuple = ()
    body_friction: tuple = ()
    attachments: tuple = ()
    body_dynamics: tuple = ()
    joint_motors: tuple = ()

    def _instance(self, kind, handle, path, gravity, position, orientation, cache, record=None, *, floating=False):
        if self.joint_motors and kind != "urdf":
            raise ValueError("joint_motors requires a URDF articulation")
        snapshot = self.snapshot_urdf
        if snapshot is not None and kind != "urdf":
            raise ValueError("snapshot_urdf requires a URDF asset")
        aliases = {}
        if self.attachments or self.body_dynamics:
            from ..builders.urdf_assembly import compose_urdf
            if kind != "urdf":
                raise ValueError("body dynamics overrides and fixed tool attachments require URDF")
            snapshot, aliases = compose_urdf(path, source=snapshot, dynamics=dict(self.body_dynamics),
                                             tools=self.attachments)
        excluded = ()
        includes = ()
        if kind == "usd":
            if floating or self.resource_roots:
                raise ValueError("USD articulations use their authored mount and USD asset resolver")
            if record is None:
                record = read_usd(path, gravity=gravity, _cache=cache)
        if record is not None:
            xml = record._urdf_source if kind == "urdf" else record._model_xml
            digest, excluded = record.source_sha256, record._excluded_links
        else:
            xml = Path(path).read_bytes() if snapshot is None else snapshot.encode()
            try:
                root = ET.fromstring(xml)
            except ET.ParseError as exc:
                raise ValueError(f"{path}: invalid {kind.upper()} XML: {exc}") from exc
            if root.tag != {"urdf": "robot", "mjcf": "mujoco"}[kind]:
                raise ValueError(f"{path}: expected {kind.upper()} document")
            digest = sha256(xml).hexdigest()
            if kind == "mjcf":
                includes = expand_includes(root, path)
                if includes:
                    xml = ET.tostring(root, encoding="utf-8")
        joints = []
        for row in self.joint_inputs:
            if not isinstance(row, NativeJointInput):
                row = NativeJointInput(**{**row, "name": aliases.get(row["name"], row["name"])})
            joints.append(row)
        if kind == "usd" and record.options.get("usd_drives"):
            # Keep the published catalog and the native joint rows on the same source limits.
            limits = {name: (speed, cap) for name, _, _, speed, cap in record.asset.limits}
            by_name = {row.name: row for row in joints}
            for name, (speed, cap) in limits.items():
                row = by_name.get(name, NativeJointInput(name))
                by_name[name] = replace(row,
                    velocity_limit=speed if row.velocity_limit is None else row.velocity_limit,
                    effort_limit=cap if row.effort_limit is None else row.effort_limit)
            joints = list(by_name.values())
        coordinates = tuple((aliases.get(name, name), q, v) for name, q, v in self.joint_coordinates)
        asset = NativeAssetInstance(
            handle.name, path, position, orientation, drive_mode="scalar_pd",
            joints=tuple(joints),
            self_collision=self.self_collision, joint_defaults=self.joint_defaults,
            floating=floating, urdf_xml=snapshot, resource_roots=self.resource_roots,
            body_friction=self.body_friction, prepare_follower_drives=kind == "urdf",
            joint_coordinates=coordinates, model_xml=xml, source_digest=digest,
            joint_aliases=tuple(aliases.items()), include_dependencies=includes,
            source_format=kind, excluded_links=excluded, joint_motors=tuple(self.joint_motors),
            keyframe_fields=() if record is None else record.options.get("_mjcf_key_fields", ()),
            source_paths=tuple((k, v) for k, v in record.names.items() if k.endswith("_path"))
                         if kind == "usd" else (),
        )

        return replace(asset, mesh_files=record._mesh_files if record is not None else _mesh_files(kind, asset, xml))


def _mesh_files(kind, asset, xml):
    if kind == "usd":
        return ()
    root = ET.fromstring(xml)
    if kind == "urdf":
        from ..builders.urdf_import_options import resolve_mesh, take_compiler_options
        config = take_compiler_options(root)
        meshes = root.findall("link/collision/geometry/mesh")
        if not config.discard_visual:
            meshes.extend(root.findall("link/visual/geometry/mesh"))
        paths = {resolve_mesh(asset, config, node.attrib["filename"]) for node in meshes}
    else:
        compiler = root.find("compiler")
        config = {} if compiler is None else compiler.attrib
        directory = Path(asset.path).parent / config.get("meshdir", config.get("assetdir", ""))
        paths = set()
        for mesh in (*root.findall("asset/mesh[@file]"), *root.findall("asset/hfield[@file]")):
            name = Path(mesh.attrib["file"])
            paths.add((directory / (name.name if config.get("strippath") == "true" else name)).resolve())
    return tuple((str(path), path.read_bytes()) for path in sorted(paths))


def native_articulation_record(kind, path, gravity, options):
    """Publish a catalog for multibody declarations outside the portable scalar tree."""
    from ..builders.primitive_phycore import compile_phymeo_native
    from ._model import AssetHandle, AssetRecord, BuilderIdentity
    from ._multibody_asset import describe_assets

    handle = AssetHandle(BuilderIdentity(), 0, 0, "asset")
    authoring = ArticulationOptions(self_collision=options.get("enable_self_collisions", True))
    asset = authoring._instance(kind, handle, path, gravity, (0., 0., 0.), (0., 0., 0., 1.), {})
    template = compile_phymeo_native(timestep=.001, gravity=gravity, integrator="euler",
                                     static_shapes=(), rigid_shapes=(), assets=(asset,), capture_frames=True, cpu=True)
    physical = dict(describe_assets(template))["asset"]
    identity, = template.asset_identities
    dependencies = asset.include_dependencies + tuple((p, sha256(content).hexdigest()) for p, content in asset.mesh_files)
    record = AssetRecord(physical, asset.path, asset.source_digest, len(physical.initial_q), len(physical.initial_qd),
                         physical.drive_q, physical.drive_v, gravity=gravity, dependencies=dependencies, options=options,
                         names={"joint": physical.joint_names, "drive": physical.drive_names,
                                "link": tuple(row[0] for row in identity.bodies),
                                "authored_joint": tuple(dict.fromkeys(f.source_name for f in template.frame_metadata.joints)),
                                "collider": tuple(name.removeprefix("asset::") for name, _ in template.shape_bindings)})
    if kind == "urdf":
        object.__setattr__(record, "_urdf_source", asset.model_xml)
    else:
        object.__setattr__(record, "_model_xml", asset.model_xml)
    object.__setattr__(record, "_mesh_files", asset.mesh_files)
    return record


def articulation_joint_catalog(kind, path, *, snapshot_urdf=None):
    """Read source joint types and bounds before commit, using the PHYMEO importers."""
    from ..builders.native_resources import read_native_joint_catalog
    if kind == "usd":
        from ._multibody_asset import MultibodyAsset
        record = read_usd(path, gravity=(0., 0., 0.))
        asset = record.asset
        if isinstance(asset, MultibodyAsset):
            from ..builders.mjcf_tree_phycore import read_mjcf_tree_catalog
            return read_mjcf_tree_catalog(ET.fromstring(record._model_xml))
        return tuple(zip(asset.joint_names, asset.model.joint_types, asset.lower, asset.upper, strict=True))
    if kind not in ("urdf", "mjcf"):
        raise ValueError(f"unknown articulation format {kind!r}")
    return read_native_joint_catalog(NativeAssetInstance("asset", path, urdf_xml=snapshot_urdf), autonomous=True)
