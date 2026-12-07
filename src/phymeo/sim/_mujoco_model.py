"""Lower a frozen scalar RobotModel, never reopen its source file.

This is a physical-model conversion, not a general URDF/MJCF interchange layer.
One fixed-base RobotAsset with at most eight hinge/slide joints is admitted.
The explicit CPU-source no-contact route omits collision response. A CUDA
target instead preserves zero or one sphere in native geometry. With no second
physical object, internal collision has no potential pair; active contact and
general collision filtering equivalence are not claimed by this binding.
Native soft limits are deliberately absent: the adapter applies the original
HOST position/velocity acceptance domain to the uncommitted TYX candidate.
"""

from dataclasses import dataclass
from urllib.parse import quote
from xml.etree import ElementTree as ET

import numpy as np

from ..builders._robot_asset import RobotAsset
from ..builders.mujoco_compiler import _mujoco, compile_mujoco_xml
from ..core.validation import finite_real
from ..dynamics.rotation import quaternion_matrix
from ._host_common import _compose_orientation, prepare_host
from ._model import Model


def source_timestep(value):
    requested = finite_real(value, "MuJoCo source timestep")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        effective = float(np.float32(requested))
    if requested <= 0 or not np.isfinite(effective) or effective < np.finfo(np.float32).tiny:
        raise ValueError("E_TIMESTEP: timestep must remain positive, normal and finite in FP32")
    return requested, effective


def _numbers(values):
    return " ".join(format(float(value), ".17g") for value in values)


@dataclass(frozen=True)
class NativeSphere:
    source_name: str
    link_name: str
    link_index: int
    position: tuple[float, ...]
    orientation: tuple[float, ...]
    radius: float
    group: int
    mask: int


def _internal_geometry(spec):
    """Conservative whole-declaration proof: no possible physical object pair.

    A visual is not a collider. Even two currently disjoint, same-body, or
    filtered colliders are rejected here rather than inferring contact support.
    """
    asset = spec.asset
    collisions = asset.collisions
    if len(collisions) > 1:
        raise ValueError("E_CONTACT_CAPABILITY: CUDA target admits at most one physical sphere; active pairs are unsupported")
    if tuple(c.shape for c in collisions) != asset.collision_model.shapes:
        raise ValueError("E_GEOMETRY: collision declarations and physical shape table differ")
    names = tuple(f"{quote(c.link_name, safe='')}/{quote(c.name, safe='')}" for c in collisions)
    if tuple(spec.row.record.names.get("collider", ())) != names:
        raise ValueError("E_GEOMETRY: collider catalog must identify every physical shape")
    result = []
    for name, c in zip(names, collisions):
        if c.shape.kind != "sphere":
            raise ValueError("E_GEOMETRY: CUDA internal target currently preserves spheres only")
        i = c.link_index
        if (not -1 <= i < asset.model.dof_count
                or c.link_name != (asset.root_link if i == -1 else asset.link_names[i])
                or c.shape.key.body != i + 1):
            raise ValueError("E_GEOMETRY: collider owner does not match the physical link")
        _same(c.local_vertices, [c.origin_xyz], "sphere local center")
        position, orientation = np.asarray(c.origin_xyz), np.asarray(c.origin_xyzw)
        if i == -1:
            # Generated fixed root is identity; authored/instance root placement
            # is already applied to moving anchors and must be applied once here.
            rotation = quaternion_matrix(np.asarray(asset.root_xyzw)[None])[0]
            position = np.asarray(asset.root_xyz) + rotation @ position
            orientation = _compose_orientation(np.asarray(asset.root_xyzw), orientation)
        if not np.isfinite(position).all():
            raise ValueError("E_GEOMETRY: placed sphere center is not finite")
        result.append(NativeSphere(name, c.link_name, i, tuple(position), tuple(orientation),
                                   c.shape.radius, c.shape.group, c.shape.mask))
    return tuple(result)


def _xml(spec, timestep, geometries=()):
    asset, model = spec.asset, spec.asset.model
    root = ET.Element("mujoco", model="phymeo-frozen-scalar-model")
    ET.SubElement(root, "compiler", angle="radian", inertiafromgeom="false")
    ET.SubElement(
        root,
        "option",
        timestep=_numbers((timestep,)),
        gravity=_numbers(model.gravity),
        integrator="Euler",
    )
    world = ET.SubElement(root, "worldbody")
    # Top-level RobotModel anchors are already in world coordinates, including
    # the instance placement. An identity fixed root avoids applying it twice.
    fixed_name = "__phymeo_fixed_root"
    while fixed_name in asset.link_names:
        fixed_name += "_"
    fixed = ET.SubElement(world, "body", name=fixed_name)
    bodies = []
    for i, name in enumerate(asset.link_names):
        parent = int(model.parents[i])
        xyzw = model.joint_orientation[i]
        body = ET.SubElement(
            fixed if parent == -1 else bodies[parent],
            "body",
            name=name,
            pos=_numbers(model.joint_position[i]),
            quat=_numbers(xyzw[[3, 0, 1, 2]]),
        )
        bodies.append(body)
        ET.SubElement(
            body,
            "joint",
            name=asset.joint_names[i],
            type="hinge" if model.joint_types[i] == "revolute" else "slide",
            pos="0 0 0",
            axis=_numbers(model.joint_axis[i]),
            limited="false",
            damping="0",
            armature="0",
            frictionloss="0",
            stiffness="0",
        )
        ET.SubElement(
            body,
            "inertial",
            pos=_numbers(model.com[i]),
            quat="1 0 0 0",
            mass=_numbers((model.mass[i],)),
            diaginertia=_numbers(model.inertia_diagonal[i]),
        )
    for geometry in geometries:
        xyzw = np.asarray(geometry.orientation)
        ET.SubElement(
            fixed if geometry.link_index == -1 else bodies[geometry.link_index],
            "geom", name=geometry.source_name, type="sphere",
            pos=_numbers(geometry.position), quat=_numbers(xyzw[[3, 0, 1, 2]]),
            size=_numbers((geometry.radius,)), contype=str(geometry.group),
            conaffinity=str(geometry.mask), margin="0", gap="0",
        )
    actors = ET.SubElement(root, "actuator")
    driven = {asset.joint_names[i] for i in spec.row.record.drive_v_indices}
    # Deliberately use name order, not D or Q order. Every subsequent mapping is
    # verified by name; an accidental identity-index assumption is observable.
    actor_names = {}
    for ordinal, name in enumerate(sorted(driven)):
        actor_name = f"__phymeo_motor_{ordinal}"
        actor_names[name] = actor_name
        ET.SubElement(
            actors,
            "motor",
            name=actor_name,
            joint=name,
            gear="1",
            ctrllimited="false",
            forcelimited="false",
        )
    return ET.tostring(root, encoding="unicode"), fixed_name, actor_names


def _same(actual, expected, label):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if (
        actual.shape != expected.shape
        or not np.isfinite(actual).all()
        or not np.allclose(
            actual,
            expected,
            rtol=2e-13,
            atol=2e-13,
        )
    ):
        raise ValueError(f"E_MUJOCO_MAPPING: compiled {label} differs from the frozen model")


@dataclass(frozen=True)
class MuJoCoModelBinding:
    spec: object
    compilation: object
    timestep: float
    effective_timestep: float
    qpos_indices: tuple[int, ...]
    dof_indices: tuple[int, ...]
    drive_actuator_indices: tuple[int, ...]
    actor_names: tuple[str, ...]
    contact_mode: str
    geometry_evidence: tuple[dict, ...]


def _prepare_model(model):
    if type(model) is not Model:
        raise TypeError("SolverMuJoCo requires a frozen sim.Model")
    if model.device not in ("cpu", "cuda") or model.precision != "float64":
        raise ValueError("E_MODEL: SolverMuJoCo requires FP64 authoring data with a cpu/cuda target")
    if model.rigid_pairs or model.coupled_pairs:
        raise ValueError("E_CONTACT_MODE: the Model binding supports no registered contact pairs")
    spec = prepare_host(model, target=model.device)
    if type(spec.asset) is not RobotAsset:
        raise ValueError("E_ASSET: Model MuJoCo binding requires an ordinary fixed-base RobotAsset")
    n = spec.asset.model.dof_count
    if not 1 <= n <= 8:
        raise ValueError("E_CAPACITY: Model MuJoCo binding supports 1..8 scalar joints")
    asset = spec.asset
    if (
        len(asset.joint_names) != n
        or len(set(asset.joint_names)) != n
        or len(asset.link_names) != n
        or len(set(asset.link_names)) != n
    ):
        raise ValueError("E_NAMES: scalar joints and moving links need unique complete names")
    for name, values in (("q", spec.row.q), ("qd", spec.row.qd)):
        with np.errstate(over="ignore", invalid="ignore"):
            native = values.astype(np.float32).astype(np.float64)
        if not np.array_equal(values, native) or np.any(
            (native != 0) & (np.abs(native) < np.finfo(np.float32).tiny)
        ):
            raise ValueError(
                f"E_INITIAL_PRECISION: initial {name} requires exact normal FP32 values or zero"
            )
    speed = np.array([np.inf if value is None else value for value in asset.velocity_limit])
    if (
        np.any(spec.row.q < np.asarray(asset.lower))
        or np.any(spec.row.q > np.asarray(asset.upper))
        or np.any(np.abs(spec.row.qd) > speed)
    ):
        raise ValueError(
            "E_INITIAL_DOMAIN: initial state is outside the HOST position/velocity domain"
        )
    return spec


def validate_cuda_target(model):
    """Pure structural admission, used by Model.freeze before optional toolchains."""
    if len(model.world_keys) != 1 or len(model.instances) != 1:
        raise ValueError("E_DEVICE: CUDA target requires one world and one fixed scalar robot")
    return _internal_geometry(_prepare_model(model))


def bind_model(model, *, timestep, contact_mode="none"):
    """Verify the frozen-to-native map, including admitted physical geometry.

    Initial q/v must be exactly normal FP32 or zero for the initial-frame contract.
    Physical constants use the TYX compiler's FP32 conversion. The internal route
    has native geometry but no possible pair; it does not add a contact law.
    """
    if contact_mode not in ("none", "internal"):
        raise ValueError("E_CONTACT_MODE: this binding supports none or admitted internal geometry")
    spec = _prepare_model(model)
    if model.device == "cuda" and contact_mode != "internal":
        raise ValueError("E_CONTACT_MODE: CUDA target must retain its internal physical geometry")
    asset, n = spec.asset, spec.asset.model.dof_count
    geometries = _internal_geometry(spec) if contact_mode == "internal" else ()
    requested, effective = source_timestep(timestep)
    xml, fixed_name, actors = _xml(spec, requested, geometries)
    compilation = compile_mujoco_xml(xml, require_asset=False)
    # Read a fresh source-bound binary, not the mutable compiler object's arrays.
    native, mj = compilation.fresh_native_model(), _mujoco()
    if (native.nq, native.nv, native.njnt, native.nu, native.na) != (n, n, n, len(actors), 0):
        raise ValueError("E_MUJOCO_MAPPING: native scalar or actuator dimensions changed")
    if (native.ngeom != len(geometries) or native.npair or native.neq
            or native.ntendon or np.any(native.jnt_limited)):
        raise ValueError(
            "E_MUJOCO_MAPPING: unexpected native contact, equality, tendon or soft stop"
        )
    _same(native.opt.gravity, asset.model.gravity, "gravity")
    if float(native.opt.timestep) != requested:
        raise ValueError("E_MUJOCO_MAPPING: compiled timestep changed")
    qpos, dofs = [], []
    for i, name in enumerate(asset.joint_names):
        joint = mj.mj_name2id(native, mj.mjtObj.mjOBJ_JOINT, name)
        body = mj.mj_name2id(native, mj.mjtObj.mjOBJ_BODY, asset.link_names[i])
        parent = int(asset.model.parents[i])
        parent_name = fixed_name if parent == -1 else asset.link_names[parent]
        parent_id = mj.mj_name2id(native, mj.mjtObj.mjOBJ_BODY, parent_name)
        kind = (
            mj.mjtJoint.mjJNT_HINGE
            if asset.model.joint_types[i] == "revolute"
            else mj.mjtJoint.mjJNT_SLIDE
        )
        if (
            joint < 0
            or body < 0
            or parent_id < 0
            or native.jnt_bodyid[joint] != body
            or native.body_parentid[body] != parent_id
            or native.jnt_type[joint] != kind
        ):
            raise ValueError(f"E_MUJOCO_MAPPING: joint/body topology differs for {name!r}")
        qa, va = int(native.jnt_qposadr[joint]), int(native.jnt_dofadr[joint])
        qpos.append(qa)
        dofs.append(va)
        _same(native.jnt_pos[joint], np.zeros(3), f"{name} joint anchor")
        _same(native.jnt_axis[joint], asset.model.joint_axis[i], f"{name} joint axis")
        _same(native.body_pos[body], asset.model.joint_position[i], f"{name} position")
        actual_rotation = quaternion_matrix(native.body_quat[body][None, [1, 2, 3, 0]])[0]
        expected_rotation = quaternion_matrix(asset.model.joint_orientation[i][None])[0]
        _same(actual_rotation, expected_rotation, f"{name} orientation")
        _same(native.body_mass[body], asset.model.mass[i], f"{name} mass")
        _same(native.body_ipos[body], asset.model.com[i], f"{name} COM")
        principal = quaternion_matrix(native.body_iquat[body][None, [1, 2, 3, 0]])[0]
        _same(
            principal @ np.diag(native.body_inertia[body]) @ principal.T,
            np.diag(asset.model.inertia_diagonal[i]),
            f"{name} inertia",
        )
        _same(
            [
                native.qpos0[qa],
                native.dof_damping[va],
                native.dof_armature[va],
                native.dof_frictionloss[va],
                native.jnt_stiffness[joint],
            ],
            np.zeros(5),
            f"{name} reference/passive fields",
        )
    geometry_evidence = []
    for geometry in geometries:
        gid = mj.mj_name2id(native, mj.mjtObj.mjOBJ_GEOM, geometry.source_name)
        body_name = fixed_name if geometry.link_index == -1 else geometry.link_name
        body = mj.mj_name2id(native, mj.mjtObj.mjOBJ_BODY, body_name)
        if (gid < 0 or body < 0 or native.geom_bodyid[gid] != body
                or native.geom_type[gid] != mj.mjtGeom.mjGEOM_SPHERE
                or native.geom_contype[gid] != geometry.group
                or native.geom_conaffinity[gid] != geometry.mask):
            raise ValueError("E_MUJOCO_MAPPING: sphere geometry owner/type/filter changed")
        _same(native.geom_pos[gid], geometry.position, "sphere position")
        _same(native.geom_size[gid], [geometry.radius, 0, 0], "sphere radius")
        _same(native.geom_margin[gid], 0, "sphere margin")
        _same(native.geom_gap[gid], 0, "sphere gap")
        _same(quaternion_matrix(native.geom_quat[gid][None, [1, 2, 3, 0]])[0],
              quaternion_matrix(np.asarray(geometry.orientation)[None])[0], "sphere orientation")
        geometry_evidence.append({
            "source_name": geometry.source_name, "source_link": geometry.link_name,
            "source_link_index": geometry.link_index, "native_geom_id": int(gid),
            "native_body_id": int(body), "native_body_name": body_name,
            "native_local_position_m": geometry.position, "radius_m": geometry.radius,
            "contype": geometry.group, "conaffinity": geometry.mask,
            "moving_body_mass_kg": None if geometry.link_index == -1 else float(native.body_mass[body]),
        })
    if len(set(qpos)) != n or len(set(dofs)) != n:
        raise ValueError("E_MUJOCO_MAPPING: scalar addresses are not bijective")
    actor_indices = []
    for index in spec.row.record.drive_v_indices:
        name = asset.joint_names[index]
        actor = mj.mj_name2id(native, mj.mjtObj.mjOBJ_ACTUATOR, actors[name])
        joint = mj.mj_name2id(native, mj.mjtObj.mjOBJ_JOINT, name)
        if (
            actor < 0
            or native.actuator_trnid[actor, 0] != joint
            or native.actuator_trntype[actor] != mj.mjtTrn.mjTRN_JOINT
            or native.actuator_dyntype[actor] != mj.mjtDyn.mjDYN_NONE
            or native.actuator_gaintype[actor] != mj.mjtGain.mjGAIN_FIXED
            or native.actuator_biastype[actor] != mj.mjtBias.mjBIAS_NONE
            or native.actuator_ctrllimited[actor]
            or native.actuator_forcelimited[actor]
        ):
            raise ValueError(f"E_MUJOCO_MAPPING: {name!r} is not an unclamped direct motor")
        _same(native.actuator_gear[actor], [1, 0, 0, 0, 0, 0], f"{name} gear")
        _same(native.actuator_gainprm[actor], [1, *([0] * 9)], f"{name} gain")
        _same(native.actuator_biasprm[actor], np.zeros(10), f"{name} bias")
        actor_indices.append(actor)
    names = tuple(mj.mj_id2name(native, mj.mjtObj.mjOBJ_ACTUATOR, i) for i in range(native.nu))
    return MuJoCoModelBinding(
        spec,
        compilation,
        requested,
        effective,
        tuple(qpos),
        tuple(dofs),
        tuple(actor_indices),
        names,
        contact_mode,
        tuple(geometry_evidence),
    )
