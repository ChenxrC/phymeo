"""Pull each confirmed physical frame once per consumer, including reset generations."""

from threading import Lock

import numpy as np

from ..builders._robot_asset import RobotAsset
from ..builders.floating_urdf import FloatingRobotAsset
from ..dynamics.floating_robot import FloatingRobotState, floating_kinematics
from ..dynamics.robot_kinematics import forward_kinematics
from ..dynamics.rotation import matrix_quaternion, quaternion_matrix
from ._rigid import RigidBody


class FrameReader:
    """Give each training, sensor or viewer consumer its own cursor and array copies."""

    def __init__(self, model, solver):
        self._model = model
        self._observe = solver.observe
        self._last = None
        self._lock = Lock()

    def read(self):
        with self._lock:
            frame = self._observe()
            # Coupled solvers also expose the native participants at the same stamp.
            frame = getattr(frame, "frame", frame)
            if frame.model_id != self._model.model_id or not frame.stamps:
                raise ValueError("observation must be a confirmed frame of this model")
            if self._last == frame.stamps:
                return None
            self._last = frame.stamps
            return frame


def link_pose(model, frame, source):
    """Read an authored link's world xyz/xyzw at the supplied confirmed joint coordinates."""
    if frame.model_id != model.model_id or not frame.stamps or source.kind != "link":
        raise ValueError("link_pose requires a confirmed model frame and a link source")
    if model.lookup(source.asset, source.kind, source.source_name) != source:
        raise ValueError("link source does not match its model")
    row = model.instance(source.asset)
    asset = row.record.asset
    q = frame.joint_q[model.q_slice(source.asset)]
    name = source.source_name
    from ._multibody_asset import MultibodyAsset
    if isinstance(asset, MultibodyAsset):
        poses = model.kinematics(row.handle.name).published_transforms(frame, row.handle.world)
        matrix = poses[name]
        return tuple(matrix[:3, 3]), tuple(matrix_quaternion(matrix[:3, :3]))
    if isinstance(asset, RigidBody):
        if asset.fixed:
            return row.root_pose()
        return tuple(q[:3]), tuple(q[3:7])
    if isinstance(asset, FloatingRobotAsset):
        if hasattr(asset, "authored_link_pose"):
            position, rotation = asset.authored_link_pose(name, q)
            return tuple(position), tuple(matrix_quaternion(rotation))
        v = frame.joint_qd[model.v_slice(source.asset)]
        fk = floating_kinematics(asset.model, FloatingRobotState(q, v))
        i = 0 if name == asset.root_link else asset.link_names.index(name) + 1
        return tuple(fk.position[i]), tuple(matrix_quaternion(fk.rotation[i]))
    if not isinstance(asset, RobotAsset):
        raise ValueError("no authored link pose provider for this asset type")
    if hasattr(asset, "authored_link_pose"):
        p, r = asset.authored_link_pose(name, q)
    elif name == asset.root_link:
        return row.root_pose()
    else:
        i = asset.link_names.index(name)
        fk = forward_kinematics(asset.model, q)
        p, r = fk.position[i], fk.rotation[i]
    rotation = quaternion_matrix(row.base_orientation[None, :])[0]
    return tuple(row.base_position + rotation @ np.asarray(p)), tuple(matrix_quaternion(rotation @ r))
