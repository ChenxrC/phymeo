"""Lower a frozen multi-robot model into one existing HOST contact transaction.

Every contact is sampled on the common entry state. This is not a composition
of independent RobotScene or RigidHostSolver steps. The first binding admits
fixed-base scalar URDF trees and single, COM-centred sphere/box colliders with
diagonal body-frame inertia. Other configurations are rejected before opening.
"""

from dataclasses import dataclass
from itertools import combinations
from threading import RLock

import numpy as np

from ..builders._robot_asset import RobotAsset
from ..builders._urdf_frames import FoldedURDFAsset
from ..core.robot import RobotState
from ..runtime.contact_scene import ContactSceneBuilder
from ..runtime.robot_scene import RobotCommand
from ._coupled_data import observation_fingerprint, own_observation
from ._coupled_specs import validate_coupled_pairs
from ._host_common import _placed_asset
from ._model import Model
from ._publication import FramePublisher, HostFrame, KnownRejection
from ._receipt import StepReceipt
from ._rigid import Box, RigidBody, Sphere, mass_properties


@dataclass(frozen=True, slots=True)
class CoupledObservation:
    """Joint/rigid layout and the matching complete legacy physical publication.

    Native forces belong to native.load_time_s, configurations to frame.time.
    Each observe call returns fresh owned data; no rejected native candidate is exposed.
    """

    frame: object
    native: object
    diagnostics: object = None


class CoupledRobotSolver:
    def __init__(self, model):
        if type(model) is not Model or len(model.world_keys) != 1:
            raise ValueError("coupled HOST requires one frozen world")
        if model.device != "cpu" or model.precision != "float64":
            raise ValueError("coupled HOST requires CPU FP64")
        if model.rigid_pairs:
            raise ValueError("coupled and rigid pair routes cannot share this owner")
        self.model = model
        self._world = model.world_keys[0]
        self._pairs = validate_coupled_pairs(model.instances, model.coupled_pairs)
        expected = {frozenset((a.handle, b.handle)) for a, b in combinations(model.instances, 2)}
        if {frozenset((p.first, p.second)) for p in self._pairs} != expected:
            raise ValueError("every entity pair requires complete material/exclusion declaration")
        self._robots, self._rigid = {}, {}
        if self._world >= 2**31 or not 2 <= len(model.instances) <= 64:
            raise ValueError("coupled HOST requires 2..64 entities and a nonnegative i32 world")
        for row in model.instances:
            asset = row.record.asset
            if type(asset) in (RobotAsset, FoldedURDFAsset):
                n = asset.model.dof_count
                if (row.record.nq, row.record.nv) != (n, n) or (
                    row.record.drive_q_indices != row.record.drive_v_indices
                ):
                    raise ValueError("coupled HOST robot requires matching scalar Q/V drive indices")
                if not np.array_equal(asset.model.gravity, model.gravity):
                    raise ValueError("coupled robot gravity must match the frozen world")
                if any(v is None for v in (*asset.lower, *asset.upper)):
                    raise ValueError("coupled HOST scalar joints require finite position intervals")
                self._robots[row.handle] = (row, _placed_asset(row))
            elif type(asset) is RigidBody:
                shapes = tuple(s for s in asset.shapes if s.collision)
                if len(shapes) != 1 or type(shapes[0].geometry) not in (Box, Sphere):
                    raise ValueError("coupled HOST rigid requires exactly one finite sphere/box collider")
                shape = shapes[0]
                mass = mass_properties(asset)
                if shape.position != (0., 0., 0.) or shape.orientation != (0., 0., 0., 1.):
                    raise ValueError("coupled collider must be aligned with the body frame")
                if mass.com != (0., 0., 0.) or not np.array_equal(
                    mass.inertia_com, np.diag(np.diag(mass.inertia_com))
                ):
                    raise ValueError("coupled HOST rigid currently requires COM-origin diagonal inertia")
                if not asset.fixed and type(shape.geometry) is Sphere:
                    expected_inertia = np.full(3, .4 * mass.mass * shape.geometry.radius**2)
                    if not np.array_equal(np.diag(mass.inertia_com), expected_inertia):
                        raise ValueError("coupled sphere requires its actual uniform-sphere inertia")
                self._rigid[row.handle] = (row, shape, mass)
            else:
                raise ValueError("coupled HOST does not support this source/domain family")
        if len(self._robots) < 2:
            raise ValueError("this coupled binding requires at least two actual robot trees")
        self._lock, self._closed = RLock(), False
        self._publisher = FramePublisher(model)
        self._backend = self._create_backend()
        try:
            self._confirmed = self._backend.observe()
            self._publisher.bind_initial(self._frame(self._confirmed))
        except BaseException:
            self._backend.close()
            raise

    def _create_backend(self):
        b = ContactSceneBuilder(gravity=self.model.gravity)
        for handle, (row, asset) in self._robots.items():
            n = row.record.nv
            indices = list(row.record.drive_v_indices)
            kp, kd, cap = np.zeros(n), np.zeros(n), np.zeros(n)
            kp[indices], kd[indices], cap[indices] = row.kp, row.kd, row.effort_limit
            def loader(path, *, gravity, value=asset):
                if not np.array_equal(gravity, value.model.gravity):
                    raise ValueError("legacy loader changed frozen gravity")
                return value
            b.add_urdf(handle.index, row.record.source, world=self._world, loader=loader,
                       robot_state=RobotState(row.q, row.qd), kp=kp, kd=kd, effort_limit=cap)
        for handle, (row, shape, mass) in self._rigid.items():
            fixed = row.record.asset.fixed
            q, v = row.q, row.qd
            kwargs = dict(world=self._world, mass=None if fixed else mass.mass,
                          position=row.base_position if fixed else q[:3],
                          orientation_xyzw=row.base_orientation if fixed else q[3:],
                          velocity=np.zeros(3) if fixed else v[:3],
                          angular_velocity=np.zeros(3) if fixed else v[3:])
            if type(shape.geometry) is Box:
                b.add_box(handle.index, np.asarray(shape.geometry.size) / 2,
                          inertia_diagonal=None if fixed else np.diag(mass.inertia_com), **kwargs)
            else:
                b.add_sphere(handle.index, shape.geometry.radius, **kwargs)
        for pair in self._pairs:
            b.pair(pair.first.index, pair.second.index,
                   None if pair.excluded else pair.material, world=self._world)
        return b.build(backend="host")

    def _open(self):
        if self._closed:
            raise RuntimeError("coupled solver is closed")

    def _frame(self, native):
        q, v = self.model.initial_q.copy(), self.model.initial_qd.copy()
        drive, contact = np.zeros(self.model.nv), np.zeros(self.model.nv)
        for handle in self._robots:
            row = native.robots[self._world, handle.index]
            qs, vs = self.model.q_slice(handle), self.model.v_slice(handle)
            q[qs], v[vs] = row.q, row.v
            drive[vs], contact[vs] = row.drive_effort, row.contact_effort
        for handle, (row, _, _) in self._rigid.items():
            if row.record.asset.fixed:
                continue
            i = self._backend.rigid_rows[self._world, handle.index]
            q[self.model.q_slice(handle)] = np.r_[native.rigid.position[i], native.rigid.orientation[i]]
            v[self.model.v_slice(handle)] = np.r_[native.rigid.velocity[i], native.rigid.angular_velocity[i]]
            contact[self.model.v_slice(handle)] = np.r_[native.loads.inputs.rigid.force[i],
                                                       native.loads.inputs.rigid.torque[i]]
        return HostFrame(q, v, native.time_s, native.step_number, drive, contact)

    def _actions(self, packet):
        actions = {}
        for handle, (row, _) in self._robots.items():
            n, ds = row.record.nv, self.model.drive_slice(handle)
            qi, vi = list(row.record.drive_q_indices), list(row.record.drive_v_indices)
            q, rate, effort, cap = row.q.copy(), np.zeros(n), np.zeros(n), np.zeros(n)
            q[qi], rate[vi] = packet.target_q[ds], packet.target_qd[ds]
            effort[vi], cap[vi] = packet.feedforward[ds], packet.effort_limit[ds]
            actions[handle.index] = RobotCommand(q, target_velocity=rate, feedforward=effort,
                                                effort_limit=cap)
        return actions

    def step(self, state_in, state_out, control, dt):
        with self._lock:
            self._open()
            candidate = None
            def advance(packet, h):
                nonlocal candidate
                before = observation_fingerprint(self._backend.observe())
                try:
                    candidate = self._backend.step(h, actions=self._actions(packet))
                except ValueError as exc:
                    try:
                        unchanged = observation_fingerprint(self._backend.observe()) == before
                    except Exception:
                        unchanged = False
                    if unchanged:
                        raise KnownRejection(str(exc)) from exc
                    raise
                return self._frame(candidate)
            receipt = self._publisher.apply(state_in, state_out, control, dt, advance)
            if receipt.accepted == (True,):
                self._confirmed = candidate
            diagnostics = {**(receipt.diagnostics or {}), "backend": "host_multi_robot",
                           "one_native_step": receipt.accepted == (True,),
                           "force_phase": "common-entry", "world_key": self._world}
            return StepReceipt(receipt.progress, receipt.reason, diagnostics)

    def observe(self):
        with self._lock:
            self._open()
            return CoupledObservation(self._publisher.snapshot(), own_observation(self._confirmed))

    def reset(self):
        with self._lock:
            self._open()
            candidate = None
            def rebuild():
                nonlocal candidate
                self._backend.close()
                self._backend = self._create_backend()
                candidate = self._backend.observe()
                return self._frame(candidate)
            state = self._publisher.reset(rebuild)
            self._confirmed = candidate
            return state

    def close(self):
        with self._lock:
            if not self._closed:
                self._backend.close()
                self._closed = True

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *_):
        self.close()
