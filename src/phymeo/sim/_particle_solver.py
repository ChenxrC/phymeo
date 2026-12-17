"""Particle buffer validation and transactional publication."""

from threading import RLock
from uuid import uuid4

import numpy as np

from ..core.particle_contact import ParticleStepResult
from ..core.state import ParticleState, StepInputs
from ..core.validation import validate_dt
from ._buffers import Control, State
from ._model import Model
from ._receipt import CommitStamp, StepReceipt, WorldProgress, WorldStatus


class _ParticleBinding:
    """Common state, publication and batch rules for TYX particle solvers."""

    def _initialize(self, model):
        self._runtime_id = uuid4().hex
        self._world_keys = model.world_keys if isinstance(model, Model) else (0,)
        self._tick = 0
        self._current = None
        self._lock = RLock()
        self._closed = False
        self._linked = False
        self._batch = None
        self._scene = None
        self._has_meshes = isinstance(model, Model) and bool(getattr(model.particles, "meshes", ()))
        self._joints = None

    def couple_phycore(self, rigid, *, shapes=None, clearance=1.e-4, friction=0., iterations=100):
        """Pair this mesh solver with SolverPhyCore. Buffers are (elastic, rigid) pairs."""
        from ._elastic_coupling import ElasticCoupling
        return ElasticCoupling(self, rigid, shapes, clearance, friction, iterations)

    def couple_phycore_batch(self, rigid, *, shapes=None, clearance=1.e-4, friction=0., iterations=100,
                             up_axis="z"):
        """Use the rigid batch's command bank. The returned owner advances and resets both domains."""
        from ._elastic_batch import ElasticBatchCoupling
        return ElasticBatchCoupling(self, rigid, shapes, clearance, friction, iterations, up_axis)

    def batch_execution(self, *, timestep=None, contract_version=1):
        """Claim particle publication. Specify timestep on first bind and keep it fixed."""
        with self._lock:
            if self._closed or self._linked or self._current is not None:
                raise RuntimeError("batch execution requires an open solver without accepted sync states")
            if self._scene is None:
                raise ValueError("particle batch execution requires a finalized particle model")
            if contract_version != self._batch_type.contract_version:
                raise ValueError("unsupported batch execution contract version")
            if self._batch is None:
                self._batch = self._batch_type(self, self._scene, timestep)
            elif timestep is not None and validate_dt(timestep, np.float32) != self._batch.timestep:
                raise ValueError("batch timestep is fixed")
            return self._batch

    @property
    def capabilities(self):
        return self._backend.capabilities

    def problem_signature(self):
        return self._backend.problem_signature()

    def step(
        self, a: ParticleState | State, out: ParticleState | State,
        control: StepInputs | Control, contacts=None, *, dt: float,
    ) -> StepReceipt:
        with self._lock:
            if self._closed:
                raise RuntimeError("solver is closed")
            if self._linked:
                raise RuntimeError("step through the elastic coupling")
            if self._batch is not None:
                raise RuntimeError("batch execution owns state publication")
            if contacts is not None:
                raise ValueError("particle solver does not accept external contacts")
            if self._joints is not None:
                return self._joints.step(a, out, control, dt)
            self._validate_particles(a, out, control)
            result = self._backend.step(self._model, a, control, dt)
            accepted = result.report.accepted
            start = self._tick
            end = start + int(accepted)
            progress = tuple(
                WorldProgress(CommitStamp(self._runtime_id, key, 0, end, end), start,
                              int(accepted), WorldStatus.FULL_FRAME if accepted else WorldStatus.REJECTED,
                              float(dt) if accepted else 0.0)
                for key in self._world_keys
            )
            records = result.contacts if accepted and isinstance(result, ParticleStepResult) else ()
            diagnostics = {"report": result.report, "contacts": records}
            if self._has_meshes and accepted and result.mesh_contacts:
                receipt = StepReceipt._from_mesh_step(progress, result.report.reason, diagnostics,
                                                      result.mesh_contacts)
            else:
                if self._has_meshes:
                    diagnostics["mesh_contacts"] = ()
                receipt = StepReceipt(progress, result.report.reason, diagnostics)
            if accepted:
                self._publish_particles(out, result.state)
            return receipt

    def _publish_particles(self, out, state):
        np.copyto(out.position, state.position)
        np.copyto(out.velocity, state.velocity)
        self._tick += 1
        self._current = out

    def close(self):
        with self._lock:
            if self._linked:
                raise RuntimeError("close the elastic coupling first")
            if not self._closed:
                if self._batch is not None:
                    self._batch.discard_pending()
                    if self._batch._frames:
                        self._batch._frames.close()
                self._backend.close()
                self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("solver is closed")
        if self._joints is None:
            self._backend.__enter__()
        return self

    def __exit__(self, *_):
        self.close()

    def _validate_particles(self, a, out, control):
        if not isinstance(a, ParticleState) or not isinstance(out, ParticleState) or not isinstance(control, StepInputs):
            raise TypeError("expected particle input/output states and force inputs")
        if self._current is not None and self._current is not a:
            raise ValueError("input must be the current accepted particle state")
        arrays = (out.position, out.velocity)
        for dest in arrays:
            if (type(dest) is not np.ndarray or dest.dtype != np.float32
                    or dest.shape != (self._model.particle_count, 3)
                    or not dest.flags.writeable or not dest.flags.c_contiguous):
                raise ValueError("output requires writable contiguous FP32 particle buffers")
            if any(np.shares_memory(dest, src) for src in (a.position, a.velocity, control.force)):
                raise ValueError("output must be distinct from input buffers")
        if np.shares_memory(*arrays) or a is out:
            raise ValueError("particle output buffers must be distinct")
