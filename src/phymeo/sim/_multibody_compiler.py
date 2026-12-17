"""Freeze multibody scenes and bind solvers to their published joint coordinates."""

from dataclasses import dataclass, replace

import numpy as np

from ..builders.native_assembly import NativeJointInput, NativeStaticShape
from ._articulation_import import ArticulationOptions
from ._model import Model
from ._rigid import Plane, RigidBody


def _planes(row, body):
    if not body.fixed:
        raise NotImplementedError("multibody binding requires fixed plane carriers")
    if not np.array_equal(row.base_orientation, [0, 0, 0, 1]):
        raise NotImplementedError("rotated plane carriers are unsupported")
    for shape in body.shapes:
        if not shape.collision:
            continue
        if (not isinstance(shape.geometry, Plane) or shape.geometry.normal != (0., 0., 1.)
                or shape.material.restitution):
            raise NotImplementedError("multibody binding supports local Z planes with zero restitution")
        yield NativeStaticShape(
            f"{row.handle.name}::{shape.name}", "plane", (0., 0., 1.),
            tuple(row.base_position + shape.position), shape.orientation,
            (shape.material.friction, 0.005, 0.0001), contact_dim=3,
        )


def compile_scene_template(*, excluded_body_pairs=(), visual_only=(), public_joint_names=None,
                           materials=None, body_materials=None, shape_materials=None, contact_pairs=(),
                           **scene):
    """Compile and resolve physical identities in PHYMEO, before public model publication."""
    from .. import compile_phymeo_native

    assets = scene.get("assets", ())
    excluded_body_pairs = (*excluded_body_pairs, *(
        (f"{asset.name}::{left}", f"{asset.name}::{right}")
        for asset in assets for left, right in asset.excluded_links
    ))
    template = compile_phymeo_native(**scene)
    if any(a.joint_motors for a in assets):
        names = [a.name for a in template.compilation.imported_actuators]
        if len(names) != len(set(names)):
            raise ValueError("duplicate actuator names across the multibody scene")
    if excluded_body_pairs:
        try:
            template = template.with_source_body_exclusions(excluded_body_pairs)
        except ValueError as error:
            raise ValueError(f"collision_pair_policies: {error}") from error
    if visual_only:
        template = template.without_shape_collisions(visual_only)
    public_joint_names = dict(public_joint_names or {})
    for asset in assets:
        public_joint_names.update({f"{asset.name}::{local}": f"{asset.name}::{public}"
                                   for public, local in asset.joint_aliases})
    if public_joint_names:
        from ..builders.native_resources import publish_joint_names
        template = publish_joint_names(template, public_joint_names)
    if materials or body_materials or shape_materials or contact_pairs:
        resolved = template.resolve_contact_overrides(materials or {}, body_materials or {}, shape_materials or {})
        template = template.bind(1).with_geom_contacts(resolved, contact_pairs).template
    from ..builders._mjcf_keyframe_reset import bind_keyframe_reset
    return bind_keyframe_reset(template, assets)


@dataclass(frozen=True)
class MultibodyModelCompiler:
    template: object
    q_index: np.ndarray
    v_index: np.ndarray
    drive_q: np.ndarray
    drive_v: np.ndarray
    kp: np.ndarray
    kd: np.ndarray

    @classmethod
    def compile(cls, model, timestep, *, capture_frames=False):
        layout = getattr(model, "_multibody_layout", None)
        if layout is None:
            raise NotImplementedError(getattr(model, "_multibody_error", "model has no multibody binding"))
        template = layout.template
        if capture_frames and template.frame_metadata is None:
            raise ValueError("the compiled model did not retain joint frames")
        if template.compilation.timestep != timestep:
            template = replace(template, compilation=replace(template.compilation, timestep=timestep))
            return replace(layout, template=template)
        return layout

    @classmethod
    def declarations(cls, model):
        if not isinstance(model, Model):
            raise TypeError("multibody compilation requires sim.Model")
        if model.particles is not None or model.rigid_pairs or model.coupled_pairs:
            raise NotImplementedError("multibody binding requires articulation assets without particle or pair overrides")
        groups = [[row for row in model.instances if row.handle.world == key] for key in model.world_keys]
        def signature(rows):
            return [(r.handle.name, r.record.identity, tuple(r.q), tuple(r.qd),
                     tuple(r.kp), tuple(r.kd), tuple(r.base_position), tuple(r.base_orientation),
                     tuple(r.record.drive_q_indices), tuple(r.record.drive_v_indices)) for r in rows]
        common = signature(groups[0])
        if any(signature(rows) != common for rows in groups[1:]):
            raise NotImplementedError("batched multibody worlds require matching assets, layout and initial states")
        robots, planes, joint_keys = [], [], []
        dq, dv, kp, kd = [], [], [], []
        for row in groups[0]:
            record = row.record
            if isinstance(record.asset, RigidBody):
                planes.extend(_planes(row, record.asset))
                continue
            source = record._urdf_source
            if source is None and record._model_xml is None:
                raise NotImplementedError("articulation has no multibody representation")
            names = record.names["joint"]
            from ._multibody_asset import MultibodyAsset
            imported = record.asset
            from ..builders.floating_urdf import FloatingRobotAsset
            floating = isinstance(imported, FloatingRobotAsset)
            if isinstance(imported, MultibodyAsset) and imported.floating_base:
                # The imported multibody catalog includes the implicit free root.
                # It is bound separately below, exactly once.
                floating = True
                names = names[1:]
            q_start, v_start = (7, 6) if floating else (0, 0)
            slices = imported.slices if isinstance(imported, MultibodyAsset) else {
                name: (slice(q_start+i, q_start+i+1), slice(v_start+i, v_start+i+1)) for i, name in enumerate(names)
            }
            q0, v0 = model.q_slice(row.handle).start, model.v_slice(row.handle).start
            dq.extend(q0 + i for i in record.drive_q_indices)
            dv.extend(v0 + i for i in record.drive_v_indices)
            kp.extend(row.kp)
            kd.extend(row.kd)
            # The public controller computes PD plus feedforward once, in drive order.
            joints = []
            friction_by_name = dict(record._urdf_friction)
            native_tree = (source is None and isinstance(imported, MultibodyAsset)
                           and set(imported.drive_names) <= dict(imported.motor_joints).keys())
            coordinates = []
            if floating:
                joint_keys.append(f"{row.handle.name}::free")
                coordinates.append(("free", tuple(row.q[:7]), tuple(row.qd[:6])))
            for name in names:
                qs, vs = slices[name]
                joint_keys.append(f"{row.handle.name}::{name}")
                if qs.stop - qs.start != 1 or vs.stop - vs.start != 1:
                    coordinates.append((name, row.q[qs], row.qd[vs]))
                    continue
                joint = NativeJointInput(name, position=row.q[qs.start], velocity=row.qd[vs.start])
                if not native_tree:
                    joint = replace(joint, kp=0., kd=0.)
                if source is not None:
                    joint = replace(joint, armature=0., frictionloss=friction_by_name.get(name, 0.))
                joints.append(joint)
            kind = "urdf" if source is not None else ("usd" if "prim_path" in record.names else "mjcf")
            settings = ArticulationOptions(
                joint_inputs=tuple(joints), joint_coordinates=tuple(coordinates),
                joint_defaults=(("armature", 0.), ("kp", 0.), ("kd", 0.)) if source is not None else (),
                self_collision=record.options.get("enable_self_collisions", True),
            )
            robots.append(settings._instance(kind, row.handle, record.source, model.gravity, tuple(row.base_position),
                                            tuple(row.base_orientation), None, record, floating=floating))
        return robots, planes, (joint_keys, dq, dv, kp, kd)

    @classmethod
    def from_template(cls, template, joint_keys, dq, dv, kp, kd):
        from ..builders.native_assembly import JointEffortLayout
        from ._multibody_asset import model_coordinates
        by_name = {r[0]: r for r in model_coordinates(template).joints}
        if set(by_name) != set(joint_keys):
            raise ValueError("compiled joints differ from the frozen public model")
        layout = JointEffortLayout(tuple(by_name[key] for key in joint_keys))
        return cls(template, np.asarray(layout.position_indices, dtype=int), np.asarray(layout.dof_indices, dtype=int),
                   np.asarray(dq, dtype=int), np.asarray(dv, dtype=int), np.asarray(kp), np.asarray(kd))


def prepare_model(model, imports, settings):
    """Compile one shared layout. Other solvers may admit a wider geometry subset."""
    required = bool(imports) or settings is not None
    if not required and (model.particles is not None or not model.instances):
        return model
    try:
        return finalize_multibody(model, imports, settings)
    except (NotImplementedError, ValueError) as error:
        from ._multibody_asset import MultibodyAsset
        if required or any(isinstance(r.record.asset, MultibodyAsset) for r in model.instances):
            raise
        object.__setattr__(model, "_multibody_error", str(error))
        return model


def model_from_template(template, source_model, scene_identity, handles, assets):
    """Freeze one shared prototype for the product's homogeneous execution worlds."""
    from ._model import AssetHandle, AssetRecord, ModelInstance
    from ._multibody_asset import describe_assets

    paths = {a.name: dict(a.source_paths) for a in assets}
    includes = {a.name: a.include_dependencies for a in assets}
    sources = {name: (path, digest) for name, path, digest in template.asset_sources}
    link_names = {item.instance: tuple(body[0] for body in item.bodies) for item in template.asset_identities}
    frames = template.frame_metadata.joints if template.frame_metadata else ()
    authority, worlds = source_model.builder_id, source_model.world_keys
    local_handles = handles[worlds[0]]
    stage_name = "stage"
    while stage_name in local_handles:
        stage_name = "_" + stage_name
    first_free = max((h.index for h in local_handles.values()), default=-1) + 1
    rows, keys, dq, dv, kp, kd = [], [], [], [], [], []
    q0 = v0 = 0
    groups = sorted(describe_assets(template), key=lambda row: (
        local_handles[row[0]].index if row[0] in local_handles else first_free))
    for group, asset in groups:
        path, digest = sources.get(group, ("stage", template.compilation.collision_source.identity))
        handle = local_handles.get(group) or AssetHandle(authority, worlds[0], first_free, group or stage_name)
        authored = tuple(dict.fromkeys(f.source_name for f in frames if f.instance == group))
        prefix = group + "::" if group else ""
        colliders = tuple(name.removeprefix(prefix) for name, _ in template.shape_bindings
                          if prefix and name.startswith(prefix))
        original = next((r for r in source_model.instances if r.handle == handle), None)
        deps = original.record.dependencies if original is not None else includes.get(group, ())
        record = AssetRecord(asset, path, digest, len(asset.initial_q), len(asset.initial_qd),
                             asset.drive_q, asset.drive_v, gravity=template.compilation.gravity,
                             dependencies=deps,
                             names={"joint": asset.joint_names, "drive": asset.drive_names, "link": link_names.get(group, ()),
                                    "authored_joint": authored or asset.joint_names, "collider": colliders, **paths.get(group, {})})
        n = len(asset.drive_names)
        if (original is not None and original.record.names["joint"] == asset.joint_names
                and (original.record.nq, original.record.nv) == (record.nq, record.nv)):
            # Preserve the public drive selection, controller and portable solver representation.
            row = original
        else:
            bounds = asset.drive_bounds
            row = ModelInstance(handle, record, asset.initial_q, asset.initial_qd, (0.,)*n, (0.,)*n,
                                tuple(bounds[name][3] or 0. for name in asset.drive_names))
        rows.append(row)
        keys.extend(f"{group}::{name}" if group else name for name in asset.joint_names)
        dq.extend(q0+i for i in row.record.drive_q_indices)
        dv.extend(v0+i for i in row.record.drive_v_indices)
        kp.extend(row.kp)
        kd.extend(row.kd)
        q0 += record.nq
        v0 += record.nv
    prototype = tuple(rows)
    for world in worlds[1:]:
        for row in prototype:
            handle = handles[world].get(row.handle.name) or AssetHandle(authority, world, row.handle.index, row.handle.name)
            rows.append(replace(row, handle=handle))
    # Static planes have no joint rows in the compiled template. Keep their
    # authored handles and placements in the published model.
    rows.extend(row for row in source_model.instances if isinstance(row.record.asset, RigidBody))
    model = Model(authority, worlds, tuple(rows), device=source_model.device, gravity=template.compilation.gravity,
                  terrain_colliders=source_model.terrain_colliders, actuators=source_model.actuators,
                  _scene_identity=scene_identity)
    layout = MultibodyModelCompiler.from_template(template, keys, dq, dv, kp, kd)
    object.__setattr__(model, "_multibody_layout", layout)
    return model


def finalize_multibody(model, imports, settings):
    """Publish a homogeneous prototype from builder-owned asset and scene declarations."""
    from hashlib import sha256

    from ..core.scene import fingerprint

    projected = bool(imports) or settings is not None
    robots, planes, layout = MultibodyModelCompiler.declarations(model)
    if not projected and not robots:
        raise ValueError("multibody binding needs an articulation")
    handles = {world: {} for world in model.world_keys}
    for handle in (*(r.handle for r in model.instances), *imports):
        handles[handle.world][handle.name] = handle
    first = model.world_keys[0]
    added = tuple(value for h, value in imports.items() if h.world == first)
    for world in model.world_keys[1:]:
        other = tuple(value for h, value in imports.items() if h.world == world)
        if added != other or [(h.name, h.index) for h in handles[world].values()] != [
                (h.name, h.index) for h in handles[first].values()]:
            raise NotImplementedError("multibody batch worlds require matching declarations and coordinate order")
    assets = tuple(sorted((*robots, *added), key=lambda a: handles[first][a.name].index))
    scene = dict(timestep=.001, integrator="euler", capture_frames=True, rigid_shapes=())
    scene.update(settings or {})
    scene["static_shapes"] = (*planes, *scene.get("static_shapes", ()))
    template = compile_scene_template(gravity=model.gravity, assets=assets, cpu=model.device == "cpu", **scene)
    if not projected:
        layout = MultibodyModelCompiler.from_template(template, *layout)
        object.__setattr__(model, "_multibody_layout", layout)
        return model
    physical = {k: v for k, v in scene.items() if k not in ("capture_frames", "capture_visuals")}
    content = tuple((replace(a, model_xml=None, mesh_files=()), sha256(a.model_xml).hexdigest()) for a in assets)
    identity = fingerprint((physical, content, template.asset_sources, template.compilation.collision_source.identity))
    return model_from_template(template, model, identity, handles, assets)
