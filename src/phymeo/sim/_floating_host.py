"""One frozen free-root model on the existing compiled FP64 HOST solver.

Q is root origin xyz, body-to-world xyzw and scalar joints. V is world root COM
velocity, world angular velocity and scalar rates. Only child joints are driven.
The six leading drive efforts are physically zero; gravity/inertial acceleration
must not be reported as motor force. Contact effort comes from the original full
V-order observation, even when this contact-free binding reports all zeros.
"""

from threading import RLock

import numpy as np

from ..builders._floating_fixed_asset import FoldedFloatingRobotAsset
from ..builders.floating_urdf import FloatingRobotAsset
from ..builders.scene_compiler import ArticulationWorld, SceneDeclaration, compile_scene
from ..core.validation import finite_real
from ..dynamics.floating_robot import FloatingRobotState
from ..runtime._floating_robot_participant import FloatingRobotCommand
from ..runtime.robot_scene import RobotCommand
from ..training.resident_stepper import PhysicsStepFailure
from ._buffers import ControlPacket
from ._model import Model, _vector
from ._publication import HostFrame, KnownRejection


class FloatingHost:
    """Own one compiled HOST world; reset is reconstruction by SolverArticulation.

    Supports ordinary/folded floating URDF, including root-only, and ordered D
    subsets. No affine coordinates, additional bodies, explicit contact pairs,
    external root wrench control or per-step effort-cap changes are admitted.
    Root pose is the initial Q[:7]; nonidentity ModelInstance base placement is
    rejected because those independent placement fields are not part of Q.
    """

    def __init__(self, model):
        if type(model) is not Model:
            raise TypeError("floating HOST requires a frozen Model")
        if model.device != "cpu" or model.precision != "float64":
            raise ValueError("E_PRECISION: floating HOST requires CPU float64")
        if len(model.world_keys) != 1 or len(model.instances) != 1:
            raise ValueError("E_SCENE: floating HOST requires one world and one floating robot")
        if model.rigid_pairs:
            raise ValueError("E_CONTACT_MODE: floating HOST does not bind explicit contact pairs")
        row = model.instances[0]
        record, asset = row.record, row.record.asset
        if type(asset) not in (FloatingRobotAsset, FoldedFloatingRobotAsset):
            raise ValueError("E_ASSET: floating HOST requires ordinary or folded floating URDF")
        n = len(asset.joint_names)
        if (record.nq, record.nv) != (7 + n, 6 + n) or any(
            q < 7 or v < 6 or q - 7 != v - 6
            for q, v in zip(record.drive_q_indices, record.drive_v_indices, strict=True)
        ):
            raise ValueError("E_LAYOUT: floating HOST requires matching child Q/V drive maps")
        if (record.units, record.coordinates) != ("SI", "right-handed-z-up"):
            raise ValueError("E_COORDINATES: floating HOST requires SI right-handed Z-up data")
        if not np.array_equal(row.base_position, [0, 0, 0]) or not np.array_equal(
            row.base_orientation, [0, 0, 0, 1]
        ):
            raise ValueError("E_PLACEMENT: floating root pose must be supplied in initial_q[:7]")
        if not np.array_equal(asset.model.root.gravity, model.gravity) or (
            asset.model.children is not None
            and not np.array_equal(asset.model.children.gravity, model.gravity)
        ):
            raise ValueError("E_GRAVITY: floating asset and frozen world gravity differ")
        if any(value is None for value in (*asset.lower, *asset.upper)):
            raise ValueError("E_LIMITS: floating HOST requires finite scalar joint intervals")
        world = model.world_keys[0]
        if world >= 2**31:
            raise ValueError("E_WORLD: floating HOST world must fit the nonnegative i32 contract")
        self._model, self._row, self._asset = model, row, asset
        self._world, self._body, self._n = world, 1, n
        self._lock = RLock()
        indices = [i - 6 for i in record.drive_v_indices]
        kp, kd, cap = np.zeros(n), np.zeros(n), np.zeros(n)
        kp[indices], kd[indices], cap[indices] = row.kp, row.kd, row.effort_limit
        declaration = ArticulationWorld(
            world, asset, FloatingRobotState(row.q, row.qd), robot_body=self._body,
            kp=kp, kd=kd, effort_limit=cap,
            initial_control=self._command(model.control().freeze()),
        )
        self._scene = compile_scene(SceneDeclaration((declaration,)), backend="host")

    def _command(self, packet):
        if not isinstance(packet, ControlPacket):
            raise TypeError("floating HOST requires a frozen ControlPacket")
        if (
            packet.model_id != self._model.model_id
            or packet.world_keys != self._model.world_keys
            or packet.world_drive_starts != self._model.world_drive_starts
        ):
            raise ValueError("control packet belongs to another model or drive layout")
        d = self._row.record.nd
        target = _vector(packet.target_q, d, "control target_q")
        rate = _vector(packet.target_qd, d, "control target_qd")
        feedforward = _vector(packet.feedforward, d, "control feedforward")
        limits = _vector(packet.effort_limit, d, "control effort_limit")
        if np.any(limits < 0) or np.any(limits > self._row.effort_limit):
            raise ValueError("control effort_limit exceeds configured drive rating")
        if not np.array_equal(limits, self._row.effort_limit):
            raise KnownRejection("E_EFFORT_CAP: compiled floating HOST requires frozen effort caps")
        if not self._n:
            return FloatingRobotCommand(None)
        q = self._row.q[7:].copy()
        qd, effort, cap = np.zeros(self._n), np.zeros(self._n), np.zeros(self._n)
        q_indices = [i - 7 for i in self._row.record.drive_q_indices]
        v_indices = [i - 6 for i in self._row.record.drive_v_indices]
        q[q_indices], qd[v_indices] = target, rate
        effort[v_indices], cap[v_indices] = feedforward, limits
        # Explicit zeros keep passive motors off and avoid implicit bias compensation.
        return FloatingRobotCommand(RobotCommand(
            q, target_velocity=qd, effort_limit=cap, feedforward=effort,
        ))

    @property
    def needs_reset(self):
        return self._scene.needs_reset

    def read_frame(self):
        with self._lock:
            snapshot = self._scene.snapshot((self._world,))[self._world]
            observation = snapshot.raw
            row = observation.robots[self._world, self._body]
            fields = {}
            for name, value, size in (
                ("q", row.q, self._model.nq),
                ("qd", row.v, self._model.nv),
                ("drive_effort", row.drive_effort, self._n),
                ("contact_effort", row.contact_effort_full, self._model.nv),
            ):
                array = np.asarray(value)
                if array.dtype != np.float64 or array.shape != (size,) or not np.isfinite(array).all():
                    raise ValueError(f"floating HOST {name} readback must be complete finite FP64")
                fields[name] = array.copy()
            time = finite_real(observation.time_s, "floating HOST time")
            tick = observation.step_number
            if time < 0 or isinstance(tick, (bool, np.bool_)) or not isinstance(
                tick, (int, np.integer)
            ) or tick < 0:
                raise ValueError("floating HOST readback requires a valid time and tick")
            return HostFrame(
                fields["q"], fields["qd"], time, int(tick),
                drive_effort=np.r_[np.zeros(6), fields["drive_effort"]],
                contact_effort=fields["contact_effort"],
            )

    @staticmethod
    def _unchanged(before, after):
        # Both frames were validated with their independent Q/V dimensions.
        return before.tick == after.tick and before.time_s == after.time_s and all(
            np.array_equal(getattr(before, name), getattr(after, name))
            for name in ("q", "qd", "drive_effort", "contact_effort")
        )

    def advance(self, control_packet, dt):
        with self._lock:
            command = self._command(control_packet)
            dt = finite_real(dt, "dt")
            before = self.read_frame()
            end = before.time_s + dt
            if dt <= 0 or not np.isfinite(end) or end <= before.time_s:
                raise ValueError("dt must produce a finite positive time increment")
            self._scene.set_controls({self._world: command})
            try:
                accepted = self._scene.step(dt)
            except PhysicsStepFailure as error:
                if (
                    error.acceptance_known
                    and dict(error.accepted_worlds) == {self._world: False}
                    and not self._scene.needs_reset
                ):
                    try:
                        unchanged = self._unchanged(before, self.read_frame())
                    except Exception:
                        unchanged = False
                    if unchanged:
                        reason = str(error.__cause__ if error.__cause__ is not None else error)
                        raise KnownRejection(reason) from error
                raise
            if dict(accepted) != {self._world: True}:
                raise RuntimeError("floating HOST did not confirm a complete frame")
            return self.read_frame()

    def close(self):
        with self._lock:
            self._scene.close()
