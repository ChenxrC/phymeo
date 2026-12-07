"""PR05 model/packet/publication lifecycle with real bounded TYX FP32 dynamics.

The selected CollisionWorkspace executes broad phase on its TYX backend; the
existing discrete sphere-plane witness/narrow phase stays on HOST. Prediction
and zero-restitution normal impulse/velocity response execute in TYX kernels.
There is no CPU fallback, device-residency claim, spin, friction or general rigid
contact support. Public FP64 arrays carry rounded native values. Packet binding,
receipt advanced_dt and publication clock retain requested FP64 dt; physical
prediction and impulse/dt use the separately reported effective FP32 dt.
"""

from dataclasses import replace

import numpy as np

from ..backends.tyx import TyxSemiImplicitSolver
from ..backends.tyx_math import TyxMath, as_compute
from ..core.model import ParticleModel
from ..core.rigid import RigidBodyState
from ..core.state import ParticleState, StepInputs
from ..dynamics.rotation import matrix_quaternion, quaternion_matrix
from ..geometry.collision_pipeline import CollisionWorkspace
from ._model import Model
from ._publication import HostFrame, KnownRejection
from ._rigid import Plane, RigidBody, Sphere, mass_properties
from ._rigid_runtime import RigidHostSolver


class RigidTyxSolver(RigidHostSolver):
    """One PR05 world of nonspinning COM spheres and fixed +Z planes.

    All packet issuance, identity/capacity checking, external consumption, state
    authority, atomic publication, reset and exclude/none policies are inherited.
    FP64 authoring fields are rounded explicitly for FP32 execution. Initial
    public state is unchanged; physical candidates use rounded native COM data.
    """

    def __init__(self, model, *, mode, contact_capacity=128, cache_root=None):
        if mode not in ("interpret", "cuda"):
            raise ValueError("E_RIGID_TYX_MODE: choose interpret or cuda explicitly")
        self._mode, self._cache_root = mode, cache_root
        self._predictor = self._response = None
        self._prediction_calls = 0
        self._requested_dt = self._effective_dt_s = None
        self._validate_subset(model)
        super().__init__(model, contact_capacity=contact_capacity)
        try:
            self._predictor = TyxSemiImplicitSolver(mode, cache_root=cache_root)
            self._response = TyxMath(mode, cache_root=cache_root)
            from ..backends._tyx_rigid_contact_kernels import respond_com_spheres

            self._response_kernel = respond_com_spheres
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup:
                error.add_note(f"rigid TYX initialization cleanup failed: {cleanup!r}")
            raise

    @staticmethod
    def _validate_subset(model):
        if type(model) is not Model:
            raise TypeError("rigid TYX requires a frozen Model")
        as_compute(model.gravity, "gravity")
        for row in model.instances:
            body = row.record.asset
            if type(body) is not RigidBody:
                raise ValueError("E_RIGID_TYX_ASSET: only declared rigid bodies are supported")
            shapes = tuple(shape for shape in body.shapes if shape.collision)
            if body.fixed:
                if not shapes or any(type(shape.geometry) is not Plane for shape in shapes):
                    raise ValueError("E_RIGID_TYX_ASSET: fixed bodies require +Z plane colliders")
                rotation = quaternion_matrix(row.base_orientation[None])[0]
                for shape in shapes:
                    local = quaternion_matrix(np.asarray(shape.orientation)[None])[0]
                    if not np.array_equal(rotation @ local @ shape.geometry.normal, [0, 0, 1]):
                        raise ValueError("E_RIGID_TYX_PLANE: only world +Z planes are supported")
                continue
            if len(shapes) != 1 or type(shapes[0].geometry) is not Sphere:
                raise ValueError("E_RIGID_TYX_ASSET: each moving body requires one COM sphere")
            mass = mass_properties(body)
            if tuple(shapes[0].position) != tuple(mass.com):
                raise ValueError("E_RIGID_TYX_COM: collision sphere must be centered at COM")
            if np.any(row.qd[3:]):
                raise ValueError("E_RIGID_TYX_SPIN: angular velocity must be exactly zero")
            as_compute([1 / mass.mass], "inverse mass")
            as_compute(row.q[:3], "initial position")
            as_compute(row.qd[:3], "initial velocity")

    def _make_workspace(self, collision):
        return CollisionWorkspace(collision, backend=self._mode, cache_root=self._cache_root)

    def _physical_dt(self, requested):
        try:
            effective = float(as_compute(requested, "dt"))
        except ValueError as error:
            raise KnownRejection(str(error)) from error
        if effective <= 0:
            raise KnownRejection("physical dt must be positive normal FP32")
        self._requested_dt, self._effective_dt_s = float(requested), effective
        return effective

    def _predict(self, state, h):
        effective = self._physical_dt(h)
        handles = tuple(self._bodies)
        if not handles:
            return {}
        positions, velocities, weights, frames = [], [], [], []
        for handle in handles:
            _, mass, axes, native = self._bodies[handle]
            q = state.joint_q[self.model.q_slice(handle)]
            v = state.joint_qd[self.model.v_slice(handle)]
            if np.any(v[3:]) or abs(np.linalg.norm(q[3:]) - 1) > 1e-12:
                raise KnownRejection("rigid TYX state violates its nonspinning unit-frame scope")
            rotation = quaternion_matrix(q[None, 3:])[0]
            positions.append(q[:3] + rotation @ mass.com)
            velocities.append(v[:3])
            weights.append(native.inverse_mass[0])
            frames.append(matrix_quaternion(rotation @ axes))
        try:
            initial = ParticleState(as_compute(positions, "COM position"), as_compute(velocities, "velocity"))
            particles = ParticleModel(as_compute(weights, "inverse mass"), as_compute(self.model.gravity, "gravity"))
        except ValueError as error:
            raise KnownRejection(str(error)) from error
        result = self._predictor.step(
            particles, initial, StepInputs(np.zeros((len(handles), 3), dtype=np.float32)), effective,
        )
        self._prediction_calls += 1
        if not result.report.accepted:
            raise KnownRejection(result.report.reason)
        return {handle: RigidBodyState(
            result.state.position[i:i + 1].astype(np.float64), frames[i][None],
            result.state.velocity[i:i + 1].astype(np.float64), np.zeros((1, 3)),
        ) for i, handle in enumerate(handles)}

    def _query(self, predicted, mode):
        rows = super()._query(predicted, mode)
        rounded = []
        for row in rows:
            # This is witness encoding, before issuing the immutable packet.
            # Round the HOST narrow-phase support height upward to a representable
            # FP32 plane support, so copying that value cannot introduce penetration.
            try:
                point = as_compute(row.stabilized_com, "contact stabilization")
            except ValueError as error:
                raise KnownRejection(str(error)) from error
            if float(point[2]) < row.stabilized_com[2]:
                point[2] = np.nextafter(point[2], np.float32(np.inf))
            if not np.isfinite(point).all():
                raise KnownRejection("contact support is not representable in FP32")
            rounded.append(replace(row, stabilized_com=tuple(float(x) for x in point)))
        return tuple(rounded)

    def _respond(self, predicted, contacts, h):
        effort = np.zeros(self.model.nv)
        if not contacts:
            return dict(predicted), effort, ()
        effective = self._physical_dt(h)
        handles = [self._plans[row.pair_index][0] for row in contacts]
        try:
            position = as_compute([predicted[key].position[0] for key in handles], "predicted COM")
            velocity = as_compute([predicted[key].velocity[0] for key in handles], "predicted velocity")
            weight = as_compute([self._bodies[key][3].inverse_mass[0] for key in handles], "inverse mass")
            normal = as_compute([row.normal for row in contacts], "packet normal")
            point = as_compute([row.point_world for row in contacts], "packet point")
            stabilized = as_compute([row.stabilized_com for row in contacts], "packet stabilization")
        except ValueError as error:
            raise KnownRejection(str(error)) from error
        n = len(contacts)
        p, v, impulse, force, correction, failed = self._response.call(
            self._response_kernel, n, effective, position, velocity, weight, normal, point, stabilized,
            np.zeros((n, 3), np.float32), np.zeros((n, 3), np.float32),
            np.zeros((n, 6), np.float32), np.zeros((n, 6), np.float32),
            np.zeros((n, 3), np.float32), np.zeros(n, np.int32), outputs=(8, 9, 10, 11, 12, 13),
        )
        if np.any(failed):
            raise KnownRejection("TYX contact kernel rejected a nonfinite or eccentric response")
        output, evidence = dict(predicted), []
        for i, (contact, handle) in enumerate(zip(contacts, handles, strict=True)):
            body = predicted[handle]
            output[handle] = RigidBodyState(p[i:i + 1].astype(np.float64), body.orientation,
                                           v[i:i + 1].astype(np.float64), np.zeros((1, 3)))
            effort[self.model.v_slice(handle)] = force[i].astype(np.float64)
            pair = self.pairs[contact.pair_index]
            first = force[i, :3].astype(np.float64) * (1 if pair.first.asset is handle else -1)
            evidence.append({
                "pair_index": contact.pair_index, "mode": pair.mode, "gap_m": contact.gap_m,
                "detection_owner": "external-packet" if pair.mode == "external" else "CollisionWorkspace",
                "response_owner": "TYX respond_com_spheres", "response_mode": self._mode,
                "position_correction_world": tuple(float(x) for x in correction[i]),
                "force_on_first": tuple(first), "force_on_second": tuple(-first),
                "impulse_on_sphere": tuple(float(x) for x in impulse[i, :3]), "iterations": 1,
                "effective_dt_s": effective,
            })
        self._response_calls += n
        return output, effort, tuple(evidence)

    def _frame(self, state_in, final, effort, h):
        q, v = state_in.joint_q.copy(), state_in.joint_qd.copy()
        for handle, body in final.items():
            qs, vs = self.model.q_slice(handle), self.model.v_slice(handle)
            rotation = quaternion_matrix(q[qs][None, 3:])[0]
            # Fixed body frame is a coordinate conversion, not HOST integration.
            q[qs.start:qs.start + 3] = body.position[0] - rotation @ self._bodies[handle][1].com
            v[vs] = np.r_[body.velocity[0], np.zeros(3)]
        return HostFrame(q, v, state_in.time[0] + h, self._publisher._stamp.tick + 1,
                         drive_effort=np.zeros(self.model.nv), contact_effort=effort)

    @property
    def diagnostics(self):
        return {**super().diagnostics, "backend": f"tyx_rigid:{self._mode}",
                "capabilities": "FP32-no-spin-COM-sphere/fixed-+Z-plane;mu0;e0;FP64-carrier",
                "prediction_owner": "TyxSemiImplicitSolver", "prediction_mode": self._mode,
                "prediction_calls": self._prediction_calls,
                "broad_phase": self._mode, "narrow_phase": "host discrete sphere-plane witness",
                "collision_stats": tuple(plan[-1].stats() for plan in self._plans.values()),
                "requested_dt_s": self._requested_dt, "effective_dt_s": self._effective_dt_s,
                "dt_diagnostics_scope": "last physical prediction/response; unchanged on admission rejection",
                "clock_semantics": "FP64 sum of requested dt; dynamics and force use effective FP32 dt",
                "response_stats": None if self._response is None else self._response.stats()}

    def close(self):
        errors = []
        try:
            super().close()
        except Exception as error:
            errors.append(error)
        for owner in (self._predictor, self._response):
            if owner is not None:
                try:
                    owner.close()
                except Exception as error:
                    errors.append(error)
        if errors:
            for other in errors[1:]:
                errors[0].add_note(f"additional rigid TYX cleanup failure: {other!r}")
            raise errors[0]
