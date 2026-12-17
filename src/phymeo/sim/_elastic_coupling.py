"""One accepted frame for a flexible domain and an articulated rigid domain."""

import numpy as np

from ..core.capabilities import SolverFailure
from ._deformable import contact_parameter
from ._elastic_rigid import RigidInterface
from ._phycore import SolverPhyCore
from ._publication import KnownRejection
from ._receipt import StepReceipt, StepStatus


class _ContactExchange:
    """Shared geometry, motion predictor and generalized impulse solve."""

    def __init__(self, soft, rigid, shapes, clearance, friction, iterations):
        if not isinstance(rigid, SolverPhyCore) or not soft._has_meshes:
            raise TypeError("requires a mesh solver and SolverPhyCore")
        gap = contact_parameter(clearance, "clearance")
        mu = contact_parameter(friction, "friction")
        if not gap:
            raise ValueError("clearance must be positive")
        if type(iterations) is not int or iterations < 1:
            raise ValueError("expected positive integer iterations")
        model = soft._scene

        rigid._check_coupling_world(model.device, allow_cpu=True, allow_graph=True)
        if model.world_keys != rigid._model.world_keys:
            raise ValueError("expected one matching world and device")
        meshes = model.particles.meshes
        if sum(len(m.rest) for m in meshes) != model.particles.model.particle_count:
            raise ValueError("declare all rigid shapes on the PhyCore model and only meshes on the elastic model")
        from ..backends._mesh_contacts import SurfaceQuery
        self._interface = RigidInterface(rigid._model, meshes, gap, mu, shapes)
        self._query = SurfaceQuery(self._interface.groups)
        self.soft, self.rigid = soft, rigid
        self._iterations = iterations
        self._closed = False

    def _predict_mesh(self, state, control, dt):
        result = self.soft._backend.step(self.soft._model, state, control, dt)
        if not result.report.accepted:
            raise SolverFailure(result.report.reason)
        return result

    def _trial(self, a, state, rigid_state, load, dt):
        body = self._interface
        p, q = body.predict(rigid_state, dt, load)
        domain = self.soft._backend
        hits = domain.query_rigid(self._query, a.position, state.position, p, q)
        response = np.zeros_like(load), ()
        if hits:
            response = body.solve(hits, state, self.soft._model.inverse_mass, dt,
                                  self._iterations, self.soft._world_keys[0], domain.project_rigid)
        # Symmetric projections may leave an increment below the checked
        # FP32 predictor's displacement range. Only undo solver roundoff
        # when both reconstructed displacement and motion are subnormal.
        tiny = float(np.finfo(np.float32).tiny)
        noise = ((state.velocity != a.velocity) & (np.abs(state.velocity.astype(float)) * dt < tiny)
                 & (np.abs(state.position.astype(float) - a.position) < tiny))
        if getattr(self, "_frames", None) is not None:
            nodes = [i for contact in response[1] for i in contact.nodes]
            self._changed = np.union1d(np.flatnonzero(noise.any(axis=1)), np.asarray(nodes, np.int32))
        state.position[noise] = a.position[noise]
        state.velocity[noise] = 0.
        if hits:
            domain.check_response(a.position, state.position)
        return response


class ElasticCoupling(_ContactExchange):
    """Synchronous partitioned contact. Caller owns both state pairs and controls."""

    def __init__(self, soft, rigid, shapes, clearance, friction, iterations):
        if not isinstance(rigid, SolverPhyCore):
            raise TypeError("requires SolverPhyCore")
        with soft._lock, rigid._lock:
            if (soft._closed or soft._linked or soft._current is not None or soft._batch is not None
                    or rigid._elastic_link or rigid._interface is not None or rigid._owner is None):
                raise RuntimeError("bind fresh solvers before stepping")
            super().__init__(soft, rigid, shapes, clearance, friction, iterations)
            rigid._prepare_sync()
            from ..backends._coupled_graph import supported
            self._whole = None
            self._use_whole = supported(self)
            soft._linked = rigid._elastic_link = True

    def step(self, a, out, control, *, dt):
        sa, ra = a
        so, ro = out
        sc, rc = control
        soft, rigid = self.soft, self.rigid
        with soft._lock, rigid._lock:
            if self._closed:
                raise RuntimeError("coupling closed")
            soft._validate_particles(sa, so, sc)
            candidate = None
            records = ()

            def reaction(load):
                nonlocal candidate, records
                try:
                    candidate = self._predict_mesh(sa, sc, dt)
                    effort, records = self._trial(sa, candidate.state, ra, load, dt)
                    return effort
                except (SolverFailure, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    raise KnownRejection(str(exc)) from exc

            def advance(packet, h):
                nonlocal candidate, records
                if self._use_whole and h == rigid._dt:
                    from ..backends._coupled_graph import CoupledGraph, RetrySegmented
                    try:
                        if self._whole is None:
                            self._whole = CoupledGraph(self, h)
                        try:
                            self._whole.stage(sa, sc)
                        except (FloatingPointError, ValueError) as exc:
                            raise KnownRejection(str(exc)) from exc
                        frame = rigid._advance(packet, h, coupled=self._whole)
                        candidate, records = self._whole.candidate, self._whole.contacts
                        return frame
                    except RetrySegmented:
                        if self._whole is None:
                            self._use_whole = False
                return rigid._advance(packet, h, reaction)

            receipt = rigid._publish_step(ra, ro, rc, dt, advance)
            if receipt.status != StepStatus.ACCEPTED:
                return receipt
            soft._publish_particles(so, candidate.state)
            return StepReceipt(receipt.progress, diagnostics={
                "report": candidate.report, "contacts": candidate.contacts,
                "mesh_contacts": candidate.mesh_contacts, "rigid_mesh_contacts": records,
            })

    def reset(self):
        """Restore both domains. Use a fresh output pair after a generation change."""
        with self.soft._lock, self.rigid._lock:
            if self._closed:
                raise RuntimeError("coupling closed")
            initial = self.soft._scene.state()
            if self._whole is not None:
                self._whole.close()
                self._whole = None
            rigid = self.rigid._reset_sync()
            self.soft._current, self.soft._tick = initial, 0
            return initial, rigid

    def close(self):
        with self.soft._lock, self.rigid._lock:
            if not self._closed:
                if self._whole is not None:
                    self._whole.close()
                    self._whole = None
                self.soft._linked = self.rigid._elastic_link = False
                self._interface.query._close_motion()
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
