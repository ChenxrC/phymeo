"""Lower the frozen no-contact scalar RobotModel, never reopen its source file.

This is a physical-model conversion, not a general URDF/MJCF interchange layer.
One fixed-base RobotAsset with at most eight hinge/slide joints is admitted.
Collision geometry remains in the public model but has no response in this
binding, exactly as in the HOST articulation binding's contact_mode='none'.
Native soft limits are deliberately absent: the adapter applies the original
HOST position/velocity acceptance domain to the uncommitted TYX candidate.
"""

from dataclasses import dataclass
from xml.etree import ElementTree as ET

import numpy as np

from ..builders._robot_asset import RobotAsset
from ..builders.mujoco_compiler import _mujoco, compile_mujoco_xml
from ..core.validation import finite_real
from ..dynamics.rotation import quaternion_matrix
from ._host_common import prepare_host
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


def _xml(spec, timestep):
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


def bind_model(model, *, timestep):
    """Validate source data before optional compilation; verify the compiled map.

    Initial q/v must be exactly FP32-representable because State's initial-frame
    contract is exact. Physical constants use the existing TYX compiler's FP32
    conversion. No source path, native actuator, damping or contact is inferred.
    """
    if type(model) is not Model:
        raise TypeError("SolverMuJoCo requires a frozen sim.Model")
    if model.device != "cpu" or model.precision != "float64":
        raise ValueError("E_MODEL: SolverMuJoCo requires the CPU FP64 authoring model")
    if model.rigid_pairs or model.coupled_pairs:
        raise ValueError("E_CONTACT_MODE: the Model binding supports no registered contact pairs")
    spec = prepare_host(model)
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
    requested, effective = source_timestep(timestep)
    xml, fixed_name, actors = _xml(spec, requested)
    compilation = compile_mujoco_xml(xml, require_asset=False)
    # Read a fresh source-bound binary, not the mutable compiler object's arrays.
    native, mj = compilation.fresh_native_model(), _mujoco()
    if (native.nq, native.nv, native.njnt, native.nu, native.na) != (n, n, n, len(actors), 0):
        raise ValueError("E_MUJOCO_MAPPING: native scalar or actuator dimensions changed")
    if native.ngeom or native.neq or native.ntendon or np.any(native.jnt_limited):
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
    )
