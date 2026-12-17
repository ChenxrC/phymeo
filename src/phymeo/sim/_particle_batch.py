"""Accepted state publication for model-bound particle solvers."""

from dataclasses import replace
from numbers import Integral

import numpy as np

from ..backends.batch import BatchExecution, BatchRejected
from ..core.state import StepInputs
from ..core.validation import validate_dt
from ._receipt import CommitStamp


class ParticleBatch(BatchExecution):
    """Optional device-resident elastic frames. TYX execution is synchronous even on CUDA."""

    particle_state_contract_version = 1
    particle_force_contract_version = 1
    particle_contacts_contract_version = 1
    mesh_contacts_contract_version = 1
    selected_reset_contract_version = 1

    def __init__(self, solver, model, timestep):
        self._lock = solver._lock
        self._solver = solver
        self._model = model
        self._timestep = float(validate_dt(timestep, np.float32))
        slots = model.particles.world_indices
        self._rows = np.asarray(slots, dtype=np.intp) if len({len(row) for row in slots}) == 1 else None
        self._state = model.state()
        self._control = model.control()
        self._stamps = tuple(CommitStamp(solver._runtime_id, key, 0, 0, 0) for key in model.world_keys)
        self._contacts = self._mesh_contacts = ()
        self._frames = None
        self._graph_scope = None
        self._failed = False
        self._clear()

    @property
    def timestep(self):
        return self._timestep

    def _clear(self):
        self._ticket = self._candidate = self._records = self._reason = None
        self._steps = self._requested = 0
        self._completed = False
        self._mesh_records = ()

    def _ready(self):
        if self._solver._closed:
            raise RuntimeError("solver is closed")
        if self._failed:
            raise RuntimeError("particle solver batch failed; rebuild the solver")

    def _idle(self):
        self._ready()
        if self._ticket is not None:
            raise RuntimeError("a particle execution is pending")

    def _check(self, ticket):
        self._ready()
        if ticket is None or self._ticket is not ticket:
            raise RuntimeError("invalid or stale particle solver ticket")

    @property
    def pending_execution(self):
        with self._lock:
            return self._ticket

    @property
    def stamps(self):
        with self._lock:
            self._ready()
            return self._stamps

    def enable_device_publication(self):
        """Opt in before the first step of a CUDA elastic batch."""
        with self._lock:
            self._idle()
            if self._frames is None:
                if any(s.epoch for s in self._stamps):
                    raise RuntimeError("enable device publication before stepping")
                from ..backends._elastic_frames import ElasticFrames

                self._frames = ElasticFrames(self._solver, self._state)
                self._frames.set_force(self._control.force)

    @property
    def execution_modes(self):
        return ("direct", "cuda_graph") if self._graph_scope else ("direct",)

    def prepare_mesh_graph(self):
        """Capture one resident mesh plan without advancing or publishing a step.

        Conditional graphs can capture the convergence loop for a single
        mesh or a packed group. The batch still owns acceptance.
        """
        with self._lock:
            self._idle()
            if self._frames is None:
                raise ValueError("enable device publication before preparing a CUDA mesh graph")
            self._graph_scope = self._frames.prepare_graph(np.float32(self.timestep))
            return self._graph_scope

    def copy_particle_field_into(self, field, destination, *, stream=None):
        """Synchronously copy the accepted field into caller-owned CUDA vec3f rows."""
        with self._lock:
            self._ready()
            if self._frames is None:
                raise RuntimeError("device publication is disabled")
            self._frames.copy_into(field, destination, stream)

    def read_state(self):
        """Return an owned copy in the model's global particle order."""
        with self._lock:
            self._ready()
            if self._frames and self._frames.resident:
                return self._frames.current.host()
            return self._state.copy()

    def read_field(self, field, *, by_world=False):
        """Copy in model order, or gather equal-length worlds in world_keys order."""
        with self._lock:
            self._ready()
            if self._frames and self._frames.resident and field in self._frames.current.fields:
                values = self._frames.current.fields[field].numpy()
                return values.reshape(len(self._stamps), -1, 3) if by_world else values
            if field == "particle_position":
                values = self._state.position
            elif field == "particle_velocity":
                values = self._state.velocity
            else:
                raise ValueError(f"unknown particle field {field!r}")
            if not by_world:
                return values.copy()
            if self._rows is None:
                raise ValueError("dense world reads require equal particle counts")
            return values[self._rows]

    def read_contacts(self):
        """Contacts of the latest accepted endpoint, with original world keys and indices."""
        with self._lock:
            self._ready()
            if self._contacts is None:
                self._contacts = self._frames.floor_contacts()
            return self._contacts

    def read_mesh_contacts(self):
        """Feature impulses of the latest accepted step, distinct from point contacts."""
        with self._lock:
            self._ready()
            return self._mesh_contacts

    def set_control(self, control):
        """Copy a persistent force command. Reset clears the selected worlds' commands."""
        with self._lock:
            self._idle()
            if not isinstance(control, StepInputs):
                raise TypeError("expected particle StepInputs")
            owned = control.copy()
            if owned.force.dtype != np.float32 or owned.force.shape != self._state.position.shape:
                raise ValueError("expected one FP32 force vector per particle")
            if self._frames and self._frames.resident:
                self._frames.set_force(np.ascontiguousarray(owned.force))
            self._control = owned

    def begin_execution(self):
        with self._lock:
            self._idle()
            self._ticket = object()
            # The backend returns owned results and never mutates its inputs.
            self._candidate = self._state
            return self._ticket

    def enqueue_step(self, ticket, *, steps, execution_mode="direct"):
        with self._lock:
            self._check(ticket)
            if execution_mode not in self.execution_modes or isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 1:
                raise ValueError("particle solver requires a prepared execution mode and a positive integer step count")
            if self._completed:
                raise RuntimeError("cannot extend a completed batch")
            self._requested += int(steps)
            if self._reason is not None:
                return  # Account for suppressed work until the consumer synchronizes.
            for _ in range(steps):
                try:
                    if self._frames and self._frames.resident:
                        reason, self._records = self._frames.trial(
                            self._state, self._steps == 0, np.float32(self.timestep))
                    else:
                        result = self._solver._backend.step(
                            self._model.particles.model, self._candidate, self._control, self.timestep
                        )
                        reason = None if result.report.accepted else (result.report.reason or "solver refused")
                        if result.report.accepted:
                            self._candidate, self._records = result.state, result.contacts
                            self._mesh_records = result.mesh_contacts
                    if reason is not None:
                        self._reason = f"{self.solver_name.upper()} step {self._steps + 1} rejected: {reason}"
                        return
                    self._steps += 1
                except Exception:
                    self._failed = True
                    self._clear()
                    raise

    def complete_execution(self, ticket):
        with self._lock:
            self._check(ticket)
            if self._reason is not None:
                error = BatchRejected(self._reason)
                error.rejected_step_count = self._requested
                raise error
            if not self._steps or self._completed:
                raise RuntimeError("expected an enqueued particle solver batch")
            self._completed = True

    def accept_execution(self, ticket):
        with self._lock:
            self._check(ticket)
            if not self._completed:
                raise RuntimeError("complete the batch before accepting")
            if self._frames:
                self._frames.publish()
            self._stamps = tuple(replace(s, tick=s.tick + self._steps, epoch=s.epoch + self._steps)
                                 for s in self._stamps)
            self._state = self._candidate
            self._contacts = self._records
            self._mesh_contacts = self._mesh_records
            self._clear()

    def discard_execution(self, ticket):
        with self._lock:
            self._check(ticket)
            self._clear()

    def reset(self, mask=None):
        """Restore initial rows by world slot, even for interleaved particle indices."""
        with self._lock:
            self._idle()
            n = len(self._stamps)
            selected = np.ones(n, bool) if mask is None else np.asarray(mask)
            if selected.dtype != np.bool_ or selected.shape != (n,):
                raise ValueError("reset mask must be bool[nworld]")
            if not selected.any():
                return
            layout = self._model.particles
            keys = set()
            stamps = list(self._stamps)
            for slot in np.flatnonzero(selected):
                ids = list(layout.world_indices[slot])
                self._state.position[ids] = layout.position[ids]
                self._state.velocity[ids] = layout.velocity[ids]
                self._control.force[ids] = 0
                stamp = stamps[slot]
                keys.add(stamp.world_key)
                stamps[slot] = replace(stamp, tick=0, generation=stamp.generation + 1, epoch=stamp.epoch + 1)
            if self._frames:
                self._frames.reset(selected)
                self._frames.set_force(self._control.force)
            # Deferred floor records only exist for a single resident world.
            self._contacts = tuple(c for c in (self._contacts or ()) if c.world not in keys)
            self._mesh_contacts = tuple(c for c in self._mesh_contacts if c.world not in keys)
            self._stamps = tuple(stamps)
