"""Shared, explicit lowering of one frozen scalar robot into the existing HOST APIs."""

from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from ..builders._robot_asset import RobotAsset
from ..builders._urdf_frames import FoldedURDFAsset
from ..builders.usd import USDAsset
from ..core.robot import RobotState
from ..core.validation import finite_real
from ..dynamics.rotation import quaternion_matrix
from ..runtime.robot_scene import RobotCommand
from ._buffers import ControlPacket
from ._model import Model, ModelInstance, _orientation, _vector
from ._publication import HostFrame


def _compose_orientation(left, right):
    result = np.r_[
        left[3] * right[:3] + right[3] * left[:3] + np.cross(left[:3], right[:3]),
        left[3] * right[3] - np.dot(left[:3], right[:3]),
    ]
    return _orientation(result, "placed orientation")


def _placed_asset(row):
    # AssetRecord returns an independent dataclass/header tree over immutable bytes.
    asset = row.record.asset
    position, orientation = row.base_position, row.base_orientation
    if np.array_equal(position, np.zeros(3)) and np.array_equal(orientation, [0, 0, 0, 1]):
        return asset
    rotation = quaternion_matrix(orientation[None, :])[0]
    root_position, root_orientation = row.root_pose()
    joint_position = asset.model.joint_position.copy()
    joint_orientation = asset.model.joint_orientation.copy()
    # Source top-level joint frames already include their authored world anchoring.
    # Apply only the instance placement here, not the composed asset root pose.
    with np.errstate(over="ignore", invalid="ignore"):
        for i in np.flatnonzero(asset.model.parents == -1):
            joint_position[i] = position + rotation @ joint_position[i]
            joint_orientation[i] = _compose_orientation(orientation, joint_orientation[i])
    model = replace(asset.model, joint_position=joint_position, joint_orientation=joint_orientation)
    object.__setattr__(asset, "model", model)
    object.__setattr__(asset, "root_xyz", root_position)
    object.__setattr__(asset, "root_xyzw", root_orientation)
    if type(asset) is FoldedURDFAsset:
        sites = {}
        for name, site in asset.sites.items():
            if site.link_index is None:
                with np.errstate(over="ignore", invalid="ignore"):
                    world_position = position + rotation @ np.asarray(site.local_position_m)
                site = replace(
                    site,
                    local_position_m=world_position,
                    local_orientation_xyzw=_compose_orientation(
                        orientation, np.asarray(site.local_orientation_xyzw)
                    ),
                )
            sites[name] = site
        object.__setattr__(asset, "sites", MappingProxyType(sites))
    return asset


@dataclass(frozen=True, eq=False)
class HostSpec:
    """Setup data in full scalar joint order; D commands are expanded explicitly."""

    model: Model
    row: ModelInstance
    world: int
    body: int
    asset: RobotAsset
    initial_state: RobotState
    kp: np.ndarray
    kd: np.ndarray
    effort_limit: np.ndarray

    def command(self, packet):
        if not isinstance(packet, ControlPacket):
            raise TypeError("HOST adapters require a frozen ControlPacket")
        if (
            packet.model_id != self.model.model_id
            or packet.world_keys != self.model.world_keys
            or packet.world_drive_starts != self.model.world_drive_starts
        ):
            raise ValueError("control packet belongs to a different model or drive layout")
        if packet.external_joint_efforts:
            raise ValueError("this adapter does not support external joint effort")
        count = self.row.record.nd
        selected = self.model.drive_slice(self.row.handle)
        # ControlPacket already owns layout-checked FP64 bytes. Slice its views
        # before numeric validation/copying: an unselected world's channels are
        # not consumed here; numeric validation/copying uses only local D.
        target = _vector(packet.target_q[selected], count, "control target_q")
        rate = _vector(packet.target_qd[selected], count, "control target_qd")
        feedforward = _vector(packet.feedforward[selected], count, "control feedforward")
        limits = _vector(packet.effort_limit[selected], count, "control effort_limit")
        if np.any(limits < 0) or np.any(limits > self.row.effort_limit):
            raise ValueError("control effort_limit exceeds configured drive rating")
        n = self.row.record.nv
        q, qd, effort, cap = self.row.q.copy(), np.zeros(n), np.zeros(n), np.zeros(n)
        q_indices = list(self.row.record.drive_q_indices)
        v_indices = list(self.row.record.drive_v_indices)
        q[q_indices], qd[v_indices] = target, rate
        effort[v_indices], cap[v_indices] = feedforward, limits
        # Explicit zeros are essential: legacy feedforward=None enables bias compensation.
        return RobotCommand(q, target_velocity=qd, effort_limit=cap, feedforward=effort)


def prepare_host(model, *, target="cpu"):
    """Validate before backend allocation, place a copy, and expand D gains/caps.

    This route supports one world and one bounded fixed-base RobotAsset or
    FoldedURDFAsset, with identical Q/V drive indices for its scalar joints.
    Subsets, reordered drives and no drives are supported; floating, affine,
    arbitrary asset subclasses, units conversion and cross-joint Q/V mappings
    require other adapters and are rejected here.
    """
    if type(model) is not Model:
        raise TypeError("HOST adapters require a frozen Model")
    if model.device != target or model.precision != "float64":
        raise ValueError(f"E_DEVICE: this adapter requires a {target} target with FP64 authoring data")
    if len(model.world_keys) != 1 or len(model.instances) != 1:
        raise ValueError("HOST robot adapters require one world and one robot instance")
    return prepare_host_world(model, model.world_keys[0], target=target)


def prepare_host_world(model, world, *, target="cpu"):
    """Lower one explicit world of the same frozen Model, without making another Model."""
    if type(model) is not Model:
        raise TypeError("HOST adapters require a frozen Model")
    if model.device != target or model.precision != "float64":
        raise ValueError(f"E_DEVICE: this adapter requires a {target} target with FP64 authoring data")
    model.world_slot(world)
    if world >= 2**31:
        raise ValueError("HOST world keys must fit the existing nonnegative i32 contract")
    rows = tuple(row for row in model.instances if row.handle.world == world)
    if len(rows) != 1:
        raise ValueError("HOST scalar world requires exactly one robot instance")
    row = rows[0]
    record = row.record
    source = object.__getattribute__(record, "asset")
    if type(source) not in (RobotAsset, FoldedURDFAsset, USDAsset):
        raise ValueError("HOST robot adapters require a supported fixed-base URDF, MJCF or USD asset")
    n = source.model.dof_count
    if (record.nq, record.nv) != (n, n) or record.drive_q_indices != record.drive_v_indices:
        raise ValueError("HOST scalar joints require matching physical Q/V drive maps")
    if (record.units, record.coordinates) != ("SI", "right-handed-z-up"):
        raise ValueError("HOST robot adapters require explicit SI, right-handed Z-up data")
    if not np.array_equal(source.model.gravity, np.asarray(model.gravity)):
        raise ValueError("HOST asset gravity must match the frozen world gravity")
    if any(v is None for v in (*source.lower, *source.upper)):
        raise ValueError("HOST scalar joints require declared finite position intervals")
    indices = list(record.drive_v_indices)
    kp, kd, cap = np.zeros(n), np.zeros(n), np.zeros(n)
    kp[indices], kd[indices], cap[indices] = row.kp, row.kd, row.effort_limit
    return HostSpec(
        model=model, row=row, world=world, body=1, asset=_placed_asset(row),
        initial_state=RobotState(row.q, row.qd),
        kp=_vector(kp, n, "host kp"), kd=_vector(kd, n, "host kd"),
        effort_limit=_vector(cap, n, "host effort_limit"),
    )


def frame_from_observation(observation, world, body):
    """Read joint state and both efforts from one actual legacy publication."""
    joint = observation.robots[(world, body)]
    return HostFrame(
        q=np.array(joint.q, copy=True), qd=np.array(joint.v, copy=True),
        time_s=observation.time_s, tick=observation.step_number,
        drive_effort=np.array(joint.drive_effort, copy=True),
        contact_effort=np.array(joint.contact_effort, copy=True),
    )


def same_frame(before, after):
    """Conservative evidence of an unchanged complete, finite FP64 publication."""
    if not isinstance(before, HostFrame) or not isinstance(after, HostFrame):
        return False
    for frame in (before, after):
        try:
            finite_real(frame.time_s, "HOST frame time")
        except ValueError:
            return False
        if (isinstance(frame.tick, (bool, np.bool_))
                or not isinstance(frame.tick, (int, np.integer)) or frame.tick < 0):
            return False
        q = np.asarray(frame.q)
        if q.ndim != 1 or not len(q):
            return False
        for name in ("q", "qd", "drive_effort", "contact_effort"):
            value = np.asarray(getattr(frame, name))
            if (value.dtype != np.float64 or value.ndim != 1 or value.shape != q.shape
                    or not np.isfinite(value).all()):
                return False
    return (
        before.time_s == after.time_s and before.tick == after.tick
        and all(np.array_equal(getattr(before, name), getattr(after, name))
                for name in ("q", "qd", "drive_effort", "contact_effort"))
    )
