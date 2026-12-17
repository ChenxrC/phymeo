"""Bounded Z-up HOST rigid owner using existing free, collision and impulse engines.

Dynamic COM-centred spheres may contact fixed horizontal planes. Other admitted
rigid solids can evolve freely. Articulated mixing, friction, restitution, CCD,
GPU execution and multiple supports of one moving body are rejected explicitly.
"""

from hashlib import sha256
from math import fsum
from threading import RLock

import numpy as np

from ..constraints.collision_shapes import (
    CollisionKey,
    CollisionModel,
    CollisionMotion,
    CollisionPolicy,
    CollisionShape,
)
from ..constraints.contact_impulse import solve_contact_impulses
from ..core.model import ParticleModel
from ..core.rigid import RigidBodyInputs, RigidBodyModel, RigidBodyState
from ..core.scene import fingerprint
from ..core.state import ParticleState
from ..core.validation import finite_real
from ..coupling.domain_graph import MultiDomainPointOperator
from ..coupling.ports import ParticlePointPort, RigidPointPort
from ..dynamics.rotation import matrix_quaternion, quaternion_matrix
from ..geometry.collision_pipeline import CollisionWorkspace, detect
from ..solvers.rigid_semi_implicit import RigidSemiImplicitSolver
from ._buffers import Control, State
from ._model import Model, _integer
from ._publication import FramePublisher, HostFrame, KnownRejection
from ._receipt import StepReceipt
from ._rigid import Plane, RigidBody, Sphere, mass_properties
from ._rigid_contact import (
    ContactCapacityError,
    RigidContact,
    RigidContactPacket,
    resolve_rigid_source,
    rigid_solver_pairs,
)


class RigidHostSolver:
    """One world, FP64, one publication authority; public external packets are single-use.

    V stores world COM linear/angular velocity. ``contact_effort`` is the actual
    impulse divided by dt, in that same V order; position stabilization is
    separately reported and is not disguised as an impulse or launch velocity.
    """

    def __init__(self, model, *, contact_capacity=128):
        if type(model) is not Model or len(model.world_keys) != 1:
            raise ValueError("E_RIGID_WORLD: RigidHostSolver requires one frozen world")
        if model.device != "cpu" or model.precision != "float64" or model.nd:
            raise ValueError("E_RIGID_BACKEND: only CPU FP64 undriven rigid bodies are supported")
        if not 1 <= len(model.instances) <= 64:
            raise ValueError("E_RIGID_CAPACITY: require 1..64 rigid instances")
        if any(type(r.record.asset) is not RigidBody for r in model.instances):
            raise ValueError("E_RIGID_MIXED: robot/rigid coupled execution is not supported")
        self.model = model
        self._capacity = _integer(contact_capacity, "contact capacity")
        if self._capacity > 128:
            raise ValueError("E_RIGID_CAPACITY: maximum contact capacity is 128")
        self.pairs = rigid_solver_pairs(model)
        if model.actuation.has_site_loads and any(p.mode == "external" for p in self.pairs):
            raise ValueError("E_SITE_LOAD: external contact queries cannot predict site forces")
        self._publisher = FramePublisher(model, supports_site_loads=type(self) is RigidHostSolver)
        self._lock = RLock()
        self._closed = False
        self._issued = None
        self._issued_digest = None
        self._response_calls = 0
        self._query_calls = 0
        self._bodies = {}
        self._plans = {}
        self._last_contacts = ()
        for row in model.instances:
            body = row.record.asset
            expected = (0, 0) if body.fixed else (7, 6)
            if (row.record.nq, row.record.nv) != expected:
                raise ValueError("rigid Q/V layout does not match fixed/free declaration")
            if body.fixed:
                continue
            if tuple(row.base_position) != (0., 0., 0.) or tuple(row.base_orientation) != (0., 0., 0., 1.):
                raise ValueError("dynamic rigid world pose belongs in Q; base placement must be identity")
            if abs(np.linalg.norm(row.q[3:]) - 1) > 1e-12:
                raise ValueError("dynamic rigid initial Q requires a unit xyzw quaternion")
            mass = mass_properties(body)
            moments, axes = np.linalg.eigh(np.asarray(mass.inertia_com))
            if np.linalg.det(axes) < 0:
                axes[:, 0] *= -1
            native = RigidBodyModel(np.array([1. / mass.mass]), moments[None], np.array(model.gravity))
            self._bodies[row.handle] = (row, mass, axes, native)
        active_bodies = set()
        pending = []
        for index, pair in enumerate(self.pairs):
            if pair.excluded or pair.mode == "none":
                continue
            if pair.material.friction != 0 or pair.material.restitution != 0:
                raise ValueError("E_RIGID_MATERIAL: only friction=0 and restitution=0 are supported")
            a, sa = resolve_rigid_source(model.instances, pair.first)
            b, sb = resolve_rigid_source(model.instances, pair.second)
            if type(sa.geometry) is Plane:
                a, b, sa, sb = b, a, sb, sa
            if type(sa.geometry) is not Sphere or type(sb.geometry) is not Plane:
                raise ValueError("E_RIGID_CONTACT: only sphere-plane response is supported")
            if a.record.asset.fixed or not b.record.asset.fixed:
                raise ValueError("sphere-plane requires a dynamic sphere and fixed plane")
            if a.handle in active_bodies:
                raise ValueError("E_RIGID_CONTACT: one active plane pair per dynamic body")
            active_bodies.add(a.handle)
            mass = self._bodies[a.handle][1]
            if tuple(sa.position) != tuple(mass.com):
                raise ValueError("E_RIGID_CONTACT: collision sphere must be centred at body COM")
            rotation = quaternion_matrix(np.array([b.base_orientation]))[0]
            local = quaternion_matrix(np.array([sb.orientation]))[0]
            normal = rotation @ local @ np.asarray(sb.geometry.normal)
            if not np.array_equal(normal, [0., 0., 1.]):
                raise ValueError("E_RIGID_PLANE: only a world +Z horizontal half-space is supported")
            anchor = b.base_position + rotation @ np.asarray(sb.position)
            sphere_source = pair.first if a.handle is pair.first.asset else pair.second
            plane_source = pair.second if a.handle is pair.first.asset else pair.first
            sk = CollisionKey(a.handle.world, a.handle.index, sphere_source.local_index)
            pk = CollisionKey(b.handle.world, b.handle.index, plane_source.local_index)
            collision = CollisionModel((CollisionShape(sk, "sphere", (0,), radius=sa.geometry.radius),
                                        CollisionShape(pk, "plane", (0,), normal=(0., 0., 1.))))
            pending.append((index, a.handle, sa.geometry.radius, anchor, sk, pk, collision))
        try:
            for index, handle, radius, anchor, sk, pk, collision in pending:
                self._plans[index] = (handle, radius, anchor, sk, pk, collision,
                                      self._make_workspace(collision))
            self._publisher.bind_initial(HostFrame(
                model.initial_q.copy(), model.initial_qd.copy(), 0., 0,
                np.zeros(model.nv), np.zeros(model.nv)))
        except BaseException:
            self.close()
            raise

    def _open(self):
        if self._closed:
            raise RuntimeError("rigid HOST solver is closed")

    def _make_workspace(self, collision):
        """Collision execution hook; packet admission and publication stay shared."""
        return CollisionWorkspace(collision, backend="host")

    @property
    def diagnostics(self):
        return {"backend": "host_rigid", "world_key": self.model.world_keys[0],
                "response_calls": self._response_calls, "query_calls": self._query_calls,
                "contact_capacity": self._capacity,
                "capabilities": "free-rigid;discrete-COM-sphere/fixed-+Z-plane;mu0;e0;FP64",
                "external_source": "this-owner-issued-prediction-packet-only",
                "rigid_contacts": self._last_contacts}

    def _input(self, state, control, dt):
        if not isinstance(state, State) or not isinstance(control, Control):
            raise TypeError("rigid query requires State and Control")
        if state._model is not self.model or control._model is not self.model:
            raise ValueError("query state/control belongs to another model")
        h = finite_real(dt, "dt")
        if h <= 0 or not np.isfinite(state.time[0] + h) or state.time[0] + h <= state.time[0]:
            raise ValueError("dt must advance finite time")
        packet = control.freeze()
        if packet.external_joint_efforts:
            raise ValueError("rigid solver does not support external joint effort")
        return packet, h

    def _binding(self, state, packet, h):
        digest = sha256()
        for value in (state.joint_q, state.joint_qd, packet.target_q, packet.target_qd,
                      packet.feedforward, packet.effort_limit, np.array([state.time[0], h])):
            digest.update(np.asarray(value, dtype=np.float64).tobytes())
        digest.update(self.model.model_id.encode("ascii"))
        stamp = self._publisher._stamp
        return dict(model_id=self.model.model_id, runtime_id=stamp.runtime_id,
                    world_key=self.model.world_keys[0], generation=stamp.generation,
                    epoch=stamp.epoch, tick=stamp.tick, time_s=state.time[0], dt=h,
                    input_sha256=digest.hexdigest(), capacity=self._capacity)

    def _predict(self, state, h, site_effort=None):
        result = {}
        for handle, (_, mass, axes, model) in self._bodies.items():
            q, v = state.joint_q[self.model.q_slice(handle)], state.joint_qd[self.model.v_slice(handle)]
            if abs(np.linalg.norm(q[3:]) - 1) > 1e-12:
                raise KnownRejection("rigid Q no longer contains a unit quaternion")
            rotation = quaternion_matrix(q[None, 3:])[0]
            native = RigidBodyState((q[:3] + rotation @ mass.com)[None],
                                    matrix_quaternion(rotation @ axes)[None], v[None, :3], v[None, 3:])
            inputs = RigidBodyInputs.zeros(1)
            if site_effort is not None:
                wrench = site_effort[self.model.v_slice(handle)]
                inputs = RigidBodyInputs(wrench[None, :3], wrench[None, 3:])
            predicted = RigidSemiImplicitSolver().step(model, native, inputs, h)
            if not predicted.report.accepted:
                raise KnownRejection(predicted.report.reason)
            result[handle] = predicted.state
        return result

    def _query(self, predicted, mode):
        contacts = []
        for index, (handle, radius, anchor, sk, pk, model, workspace) in self._plans.items():
            if self.pairs[index].mode != mode:
                continue
            center = predicted[handle].position[0]
            query = detect(model, {sk: CollisionMotion(center[None]), pk: CollisionMotion(anchor[None])},
                           CollisionPolicy(candidate_capacity=1), workspace)
            self._query_calls += 1
            if query.status != "ok" or len(query.pairs) != 1:
                raise KnownRejection("legacy collision query did not return a complete pair")
            row = query.pairs[0]
            if row.status == "separated":
                continue
            witness = row.witness
            if row.status not in ("touching", "overlap", "hit") or witness is None or witness.normal is None:
                raise KnownRejection("legacy collision query returned unresolved contact geometry")
            if witness.gap_m > 0:
                continue
            normal = np.asarray(witness.normal) * (-1 if row.first == sk else 1)
            if not np.array_equal(normal, [0., 0., 1.]):
                raise KnownRejection("collision witness normal violates admitted plane frame")
            floor = float(anchor[2]) + radius
            if not np.isfinite(floor):
                raise KnownRejection("sphere support height is not representable")
            if fsum([floor, -float(anchor[2]), -radius]) < 0:
                floor = float(np.nextafter(floor, np.inf))
            stabilized = (float(center[0]), float(center[1]), floor)
            point = (float(center[0]), float(center[1]), float(anchor[2]))
            contacts.append(RigidContact(index, float(witness.gap_m), tuple(normal), point, stabilized))
        if len(contacts) > self._capacity:
            raise ContactCapacityError(len(contacts))
        return tuple(contacts)

    def detect_contacts(self, state, control, dt, *, contact_limit=None):
        """Issue the complete external-pair witness set for this input and timestep.

        Queries calculate a pure free candidate; they never publish or apply force.
        The same witness normals/points/stabilization values drive subsequent response.
        A new query supersedes this owner's previous unconsumed packet.
        """
        if not isinstance(state, State):
            raise TypeError("rigid query requires State and Control")
        with self._lock, self._publisher._lock, state._lock:
            self._open()
            self._issued = self._issued_digest = None
            limit = self._capacity if contact_limit is None else _integer(contact_limit, "contact limit")
            packet, h = self._input(state, control, dt)
            if not any(self.pairs[i].mode == "external" for i in self._plans):
                raise ValueError("no admitted external contact pair is registered")
            if self._publisher._needs_reset:
                raise RuntimeError("external contact query requires runtime recovery")
            if state._lease or self._publisher._busy:
                raise RuntimeError("external contact query cannot race an in-flight step")
            if self._publisher._current is None:
                if not state._pristine or state.stamps:
                    raise ValueError("query input must be a fresh model initial state")
            elif state is not self._publisher._current or state._ticket is not self._publisher._stamp:
                raise ValueError("query input must be this runtime's current authorized frame")
            result = RigidContactPacket(**self._binding(state, packet, h),
                                        contacts=self._query(self._predict(state, h), "external"))
            if len(result.contacts) > limit:
                raise ContactCapacityError(len(result.contacts))
            self._issued, self._issued_digest = result, fingerprint(result)
            return result

    def _external(self, state, packet, h, contacts):
        from .collision import Contacts

        if isinstance(contacts, Contacts):
            if not contacts.valid or contacts._packet is None:
                raise KnownRejection("external response requires a valid solver prediction")
            contacts = contacts._packet
        active = any(self.pairs[i].mode == "external" for i in self._plans)
        if not active:
            if contacts is not None:
                raise KnownRejection("a contact packet is only accepted for external pairs")
            return ()
        if contacts is not self._issued or contacts is None or fingerprint(contacts) != self._issued_digest:
            raise KnownRejection("external contact packet is foreign, changed, consumed or missing")
        expected = self._binding(state, packet, h)
        if any(getattr(contacts, key) != value for key, value in expected.items()):
            raise KnownRejection("external contact packet has stale model/world/frame/input binding")
        if len(contacts.contacts) > self._capacity:
            raise KnownRejection("external contact capacity exceeded")
        return contacts.contacts

    def _respond(self, predicted, contacts, h):
        effort = np.zeros(self.model.nv)
        output, evidence = dict(predicted), []
        for contact in contacts:
            index = contact.pair_index
            handle = self._plans[index][0]
            state = output[handle].copy()
            state.position[0] = contact.stabilized_com
            point = np.asarray(contact.point_world)
            rotation = quaternion_matrix(state.orientation)[0]
            local = rotation.T @ (point - state.position[0])
            native = self._bodies[handle][3]
            body_port = RigidPointPort(native, state, [0], local[None], domain="body")
            support = ParticlePointPort(ParticleModel(np.zeros(1), np.zeros(3)),
                                        ParticleState(point[None], np.zeros((1, 3))), [0], domain="plane")
            graph = MultiDomainPointOperator({"body": body_port, "plane": support},
                                             [("body", 0)], [("plane", 0)])
            solved = solve_contact_impulses(graph, np.array([contact.normal]), np.zeros(1), np.zeros(1))
            self._response_calls += 1
            output[handle] = solved.states["body"]
            impulse = solved.world_impulses[0]
            torque = np.cross(point - state.position[0], impulse)
            effort[self.model.v_slice(handle)] += np.r_[impulse / h, torque / h]
            pair = self.pairs[index]
            first = impulse / h if pair.first.asset is handle else -impulse / h
            evidence.append({"pair_index": index, "mode": pair.mode,
                             "detection_owner": "external-packet" if pair.mode == "external" else "CollisionWorkspace",
                             "response_owner": "solve_contact_impulses", "gap_m": contact.gap_m,
                             "position_correction_world": tuple(state.position[0] - predicted[handle].position[0]),
                             "force_on_first": tuple(first), "force_on_second": tuple(-first),
                             "impulse_on_sphere": tuple(impulse), "iterations": solved.iterations})
        return output, effort, tuple(evidence)

    def step(self, state_in, state_out, control, dt, *, contacts=None):
        with self._lock:
            self._open()
            committed_evidence = None

            def advance(packet, h):
                nonlocal committed_evidence
                external = self._external(state_in, packet, h, contacts)
                loads = packet.site_effort
                predicted = self._predict(state_in, h) if loads is None else self._predict(state_in, h, loads)
                try:
                    internal = self._query(predicted, "internal")
                except ValueError as exc:
                    raise KnownRejection(str(exc)) from exc
                rows = (*internal, *external)
                if len(rows) > self._capacity:
                    raise KnownRejection("combined contact capacity exceeded")
                final, effort, evidence = self._respond(predicted, rows, h)
                committed_evidence = evidence
                return self._frame(state_in, final, effort, h)

            receipt = self._publisher.apply(state_in, state_out, control, dt, advance)
            if receipt.accepted == (True,):
                self._last_contacts = committed_evidence
                self._issued = self._issued_digest = None
            diagnostics = {**(receipt.diagnostics or {}), **self.diagnostics}
            diagnostics["rigid_contacts"] = committed_evidence if receipt.accepted == (True,) else ()
            diagnostics["contact_publication_accepted"] = receipt.accepted == (True,)
            return StepReceipt(receipt.progress, receipt.reason, diagnostics=diagnostics)

    def _frame(self, state_in, final, effort, h):
        """Map native COM state to public Q/V after a complete pure candidate."""
        q, v = state_in.joint_q.copy(), state_in.joint_qd.copy()
        for handle, body_state in final.items():
            _, mass, axes, _ = self._bodies[handle]
            rotation = quaternion_matrix(body_state.orientation)[0] @ axes.T
            q[self.model.q_slice(handle)] = np.r_[body_state.position[0] - rotation @ mass.com,
                                                  matrix_quaternion(rotation)]
            v[self.model.v_slice(handle)] = np.r_[body_state.velocity[0], body_state.angular_velocity[0]]
        return HostFrame(q, v, state_in.time[0] + h, self._publisher._stamp.tick + 1,
                         drive_effort=np.zeros(self.model.nv), contact_effort=effort)

    def snapshot(self):
        """Owned last confirmed publication, never a partially evaluated candidate."""
        with self._lock:
            self._open()
            return self._publisher.snapshot()

    def observe(self):
        return self.snapshot()

    def reset(self):
        with self._lock:
            self._open()
            self._issued = self._issued_digest = None
            state = self._publisher.reset(lambda: HostFrame(
                self.model.initial_q.copy(), self.model.initial_qd.copy(), 0., 0,
                np.zeros(self.model.nv), np.zeros(self.model.nv)))
            self._last_contacts = ()
            return state

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._issued = self._issued_digest = None
            for plan in self._plans.values():
                plan[-1].close()

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *args):
        self.close()
