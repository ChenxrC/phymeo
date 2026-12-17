"""CUDA publication for synchronous elastic batches. Never export solver scratch."""

from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import tyx as tx

from ..core.state import ParticleState


@tx.kernel(gradient="unsupported")
def finite_rows(n: tx.i32, x: tx.ndarray(tx.f32, 2), v: tx.ndarray(tx.f32, 2),
                flags: tx.ndarray(tx.i32, 1), width: tx.i32):
    for i in tx.range(width):
        row = i
        bad = 0
        while row < n:
            for axis in tx.static_range(3):
                if not tx.isfinite(x[row, axis]) or not tx.isfinite(v[row, axis]):
                    bad = row + 1
            row += width
        flags[i] = bad


@tx.kernel(gradient="unsupported")
def select_rows(n: tx.i32, stride: tx.i32, mask: tx.ndarray(tx.i32, 1),
                q0: tx.ndarray(tx.f32, 2), v0: tx.ndarray(tx.f32, 2),
                q: tx.ndarray(tx.f32, 2), v: tx.ndarray(tx.f32, 2),
                dest_q: tx.ndarray(tx.f32, 2), dest_v: tx.ndarray(tx.f32, 2)):
    for i in tx.range(n):
        for axis in tx.static_range(3):
            if mask[i // stride] != 0:
                dest_q[i, axis] = q0[i, axis]
                dest_v[i, axis] = v0[i, axis]
            else:
                dest_q[i, axis] = q[i, axis]
                dest_v[i, axis] = v[i, axis]


@tx.kernel(gradient="unsupported")
def correct_rows(n: tx.i32, ids: tx.ndarray(tx.i32, 1), rows: tx.ndarray(tx.f32, 2),
                 q: tx.ndarray(tx.f32, 2), v: tx.ndarray(tx.f32, 2)):
    for i in tx.range(n):
        for axis in tx.static_range(3):
            q[ids[i], axis] = rows[i, axis]
            v[ids[i], axis] = rows[i, axis+3]


class _Frame:
    def __init__(self, alloc, state):
        self.position = alloc(state.position)
        self.velocity = alloc(state.velocity)
        self.fields = {"particle_position": tx.Array.from_storage(self.position, tx.vec3f),
                       "particle_velocity": tx.Array.from_storage(self.velocity, tx.vec3f)}

    def host(self):
        return ParticleState(self.position.to_numpy(), self.velocity.to_numpy())

    def copy_into(self, field, destination, stream):
        source = self.fields.get(field)
        if (source is None or not isinstance(destination, tx.Array) or destination.device != source.device
                or destination.dtype != source.dtype or destination.shape != source.shape
                or not destination.is_contiguous):
            raise ValueError("expected a particle field and contiguous matching CUDA vec3f output")
        stream = tx.get_stream(source.device) if stream is None else stream
        if stream.is_capturing:
            raise ValueError("synchronous publication cannot run during stream capture")
        destination.assign(source, stream=stream)
        stream.synchronize()


class ElasticFrames:
    """Per-batch storage in contiguous world order, with a separate accepted bank."""

    def __init__(self, solver, state, *, coupled=False):
        scene = solver._scene
        slots = scene.particles.world_indices
        self.n = len(state.position)
        self.stride = len(slots[0])
        if (scene.device not in ("cuda", "cuda:0") or not solver._has_meshes or not self.stride
                or any(tuple(ids) != tuple(range(i*self.stride, (i+1)*self.stride))
                       for i, ids in enumerate(slots))):
            raise ValueError("CUDA publication requires contiguous equal-sized elastic worlds")
        self.worlds = solver._backend._worlds
        for world in self.worlds:
            b = world.backend
            if b._elastic is None or len(b._colors.order) or b._contacts.has_spheres or b._config.plane is not None:
                raise ValueError("CUDA publication requires a pure elastic mesh with optional ground")
        self.resident = not coupled and all(w.backend._surface is None for w in self.worlds)
        self._scope = None
        self._staged = False
        self._floor = None
        if self.resident:
            for world in self.worlds:
                backend = world.backend
                backend._elastic.checked_edges(state.position[world.ids], keys=backend._packed_keys,
                                               prefix="invalid input: ")
        self._runtime = self.worlds[0].backend._runtime
        with ExitStack() as pending, tx.use_runtime(self._runtime):
            def alloc(data):
                buf = tx.cuda_array(np.ascontiguousarray(data))
                pending.callback(buf.free)
                return buf

            self.initial = _Frame(alloc, state)
            self.current, self.next = _Frame(alloc, state), _Frame(alloc, state)
            self.mask = alloc(np.zeros(len(slots), np.int32))
            self.force = alloc(np.zeros_like(state.position))
            if coupled:
                self._ids = alloc(np.zeros(self.n, np.int32))
                self._rows = alloc(np.zeros((self.n, 6), np.float32))

            def section(field, ids):
                if len(ids) == self.n:
                    return field
                offset = int(ids[0]) * 3 * np.dtype(np.float32).itemsize
                view = tx.CudaArray.from_external(int(field.device_ptr) + offset, (len(ids), 3),
                                                  np.float32, owner=field)
                pending.callback(view.free)
                return view

            # Each backend addresses either one contiguous world or the complete packed bank.
            self._views = {
                bank: [SimpleNamespace(position=section(bank.position, w.ids), velocity=section(bank.velocity, w.ids))
                       for w in self.worlds]
                for bank in (self.current, self.next)
            }
            self._loads = [section(self.force, w.ids) for w in self.worlds]
            self.resources = pending.pop_all()

    def close(self):
        self.resources.close()

    def prepare_graph(self, h):
        """Called with an exclusive batch and fixed timestep, before any replay."""
        if self._scope:
            return self._scope
        if not self.resident or len(self.worlds) != 1:
            raise ValueError("CUDA graph requires one resident mesh or one packed group without surface contacts")
        world = self.worlds[0]
        backend = world.backend
        if not backend._cuda_graph:
            raise ValueError("construct the elastic solver with cuda_graph=True")
        from ._elastic_workspace import ElasticWorkspace

        with tx.use_runtime(self._runtime), ExitStack() as pending:
            if backend._workspace is None or backend._workspace.h != h:
                backend._clear_workspace()
                backend._workspace = ElasticWorkspace(backend, world.model, h)
            work = backend._workspace
            if work._graph is None or work._graph.backend != "cuda":
                raise RuntimeError("no native CUDA mesh graph was captured")
            if work.solve_step:
                left, right = self._views[self.current][0], self._views[self.next][0]
                forward = work.bind_banks(left, self.force, right, pending)
                reverse = work.bind_banks(right, self.force, left, pending)
                self._runtime.sync()
                self.resources.callback(pending.pop_all().close)
                left.bank_graph, right.bank_graph = forward, reverse
                self._floor = work.contact
            self._scope = "step" if work.solve_step else "iteration"
        return self._scope

    def set_force(self, force):
        self.force.copy_from(force)
        # A non-default graph stream reads this buffer directly.
        if self._scope == "step":
            self._runtime.sync()

    def reset(self, mask):
        with tx.use_runtime(self._runtime):
            self.mask.copy_from(np.ascontiguousarray(mask, dtype=np.int32))
            select_rows(self.n, self.stride, self.mask, self.initial.position, self.initial.velocity,
                        self.current.position, self.current.velocity, self.next.position, self.next.velocity,
                        mode="cuda")
            self._swap()

    def trial(self, initial, first, h):
        if self._scope is None and len(self.worlds) == 1 and self.worlds[0].backend._cuda_graph:
            self.prepare_graph(h)
        # Subsequent trials start in workspace scratch. Their final result
        # must replace the first trial's staged output at publication.
        self._staged = first and self._scope == "step"
        records = []
        for world, current, load in zip(self.worlds, self._views[self.current], self._loads, strict=True):
            source = current if first else world.backend._workspace
            result = world.backend.step_resident(world.model, initial, source, load, h, self._floor is not None)
            if not result.report.accepted:
                prefix = "" if world.backend._packed_keys else f"world {world.key}: "
                return prefix + (result.report.reason or "solver refused"), ()
            records.extend(result.contacts)
        # Only a single resident whole-step graph has a private floor packet.
        return None, None if self._floor is not None else tuple(records)

    def floor_contacts(self):
        with tx.use_runtime(self._runtime):
            return self._floor.read_packet(self._views[self.current][0].packet)

    def publish(self, state=None, changed=None):
        # Called only at acceptance, once per submission, never once per read.
        if self._staged:
            # The report already fenced the stream, including the output copies.
            self.current, self.next = self.next, self.current
            self._staged = False
            return
        with tx.use_runtime(self._runtime):
            for world, target in zip(self.worlds, self._views[self.next], strict=True):
                work = world.backend._workspace
                target.position.copy_from_device(work.position)
                target.velocity.copy_from_device(work.velocity)
                if self._floor is not None:
                    target.packet.copy_from_device(self._floor._floor_response.packet)
            if changed is not None and len(changed):
                # The rigid impulse solve is still host-side. Only corrected
                # vertices leave the host, never the complete render mesh.
                ids = np.asarray(changed, np.int32)
                rows = np.column_stack((state.position[ids], state.velocity[ids]))
                for dest, values in ((self._ids, ids), (self._rows, rows)):
                    prefix = tx.CudaArray.from_external(int(dest.device_ptr), values.shape, values.dtype, owner=dest)
                    try:
                        prefix.copy_from(values)
                    finally:
                        prefix.free()
                correct_rows(len(ids), self._ids, self._rows, self.next.position, self.next.velocity, mode="cuda")
            self._swap()

    def _swap(self):
        self._runtime.sync()
        self.current, self.next = self.next, self.current

    def copy_into(self, field, destination, stream):
        self.current.copy_into(field, destination, stream)
