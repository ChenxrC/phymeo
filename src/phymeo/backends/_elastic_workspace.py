"""One world and timestep per workspace. No accepted state lives here."""

from contextlib import ExitStack

import numpy as np

from ._particle_contact_plan import ContactSweep


class ElasticWorkspace:
    def __init__(self, solver, model, h):
        self.h = h
        self.tx = solver._tx
        self.mode = solver.mode
        self.resources = ExitStack()
        self.contact = None
        self._graph = None
        self._direct_stream = None
        self.iterations = solver._config.iterations
        self.solve_step = None
        self._mesh = solver._elastic
        try:
            n = model.particle_count
            empty = np.empty((n, 3), np.float32)
            self.original, self.previous, self.external, self.position, self.velocity = (
                self.buffer(empty) for _ in range(5))
            self.weights = self.buffer(model.inverse_mass)
            gravity = self.buffer(model.gravity)
            self.predict = self.bind(solver._kernel, [(n, h, self.original, self.previous, self.external,
                                                       self.weights, gravity, self.position, self.velocity)])
            self.reconstruct = self.bind(solver._velocity, [(n, h, 0, np.float32(0), self.weights,
                                                             self.original, self.position, self.velocity)])
            plan = solver._contacts
            if plan.has_floor and not plan.has_spheres:
                self.contact = ContactSweep(plan, self.buffer, self.read, self.mode, solver._runtime,
                                            self.weights, self.position, self.original)
                # With no sphere pairs, every row is (vertex, floor), in vertex
                # order. These argument addresses do not change during a step.
                c = self.contact
                c.prepare_floor(self)
                self.detect = self.bind(c.kernels.contact_geometry, [
                    (n, 0, c.pairs, self.position, self.original, c.radii, plan.height, c.geometry)])
                if not self._mesh.solves_floor:
                    self.project_floor = self.bind(c.kernels.project_contacts, [
                        (n, 0, c.pairs, c.geometry, self.weights, self.position, c.correction, c.touched)])
            self.keys = solver._packed_keys
            self.worlds = len(self.keys) or 1
            self.stride = n // self.worlds
            self.frozen = self.buffer(np.zeros(self.worlds, np.int32))
            self.tolerance = solver._config.tolerance
            self.fixed_iterations = self._mesh.fixed_iterations
            # A bounded, fixed Jacobi run can postpone the full residual until
            # its last sweep. Other projections and world freezes need the
            # existing per-iteration barrier. Limit unrolled CUDA graph size.
            self.sweeps_per_check = 1
            self.intermediate_error = None
            if (self.fixed_iterations and self.mode == "cuda" and 1 < self.iterations <= 128
                    and not self.keys and not solver.color_count and not solver._config.plane
                    and not plan.has_floor and not plan.has_spheres):
                self.sweeps_per_check = self.iterations
            self.reset, self._sweep, self.residual = self._mesh.prepare(self)
            if solver._cuda_graph:
                self._capture(solver._config)
            elif (self.mode == "cuda" and not solver.color_count and solver._config.plane is None
                  and (plan is None or not plan.has_spheres)):
                # Prepared launches without a stream synchronize the entire
                # CUDA context after each color. Only the summary needs a fence.
                stream = self._direct_stream = self.tx.cuda_stream()
                self.resources.callback(stream.destroy)
                self.resources.callback(stream.synchronize)
                if self.sweeps_per_check > 1:
                    from ._elastic_graph import prepare_step
                    _, self.solve_step = prepare_step(self, solver._config)
        except BaseException:
            self.close()
            raise

    def bind_residual(self, ids, blocks, rows, *, lam=None, vertices=None, row_ids=None):
        from ._elastic_residual import cell_errors, vertex_errors

        count = len(self._mesh.ids)
        n = count + (len(self.weights) if vertices is not None else 0)
        errors = self.buffer(np.empty(n, np.float64))
        forces = self.buffer(np.empty((count if vertices is not None else 1, 12), np.float64))
        if lam is None:
            lam = self.buffer(np.empty(1, np.float32))
        if row_ids is None:
            row_ids = self.buffer(np.arange(len(rows), dtype=np.int32))
        coefficients = self.buffer(np.ascontiguousarray(rows.T))
        cells = self.bind(cell_errors, [(count, ids, blocks, coefficients, row_ids, self.position,
                                         int(vertices is not None), lam, forces, errors)])
        if vertices is not None:
            starts, incident, scale, target, floor, enabled = vertices
            gather = self.bind(vertex_errors, [(n-count, count, starts, incident, forces, self.buffer(scale),
                                                self.position, target, floor, enabled, errors)])
        else:
            gather = None
        return self.bind_summary(errors, cells, gather)

    def bind_summary(self, errors, cells, gather=None):
        from ._elastic_residual import summarize

        count = len(self._mesh.ids)
        n = len(errors)
        if self.worlds > 1:
            from ._elastic_residual import world_errors

            summary = self.buffer(np.empty((self.worlds, 2), np.float64))
            reduce = self.bind(world_errors, [(self.worlds, self.stride, count // self.worlds, count,
                                               int(gather is not None), errors, self.position,
                                               self.buffer(np.array([-1. if self.fixed_iterations else self.tolerance], np.float64)),
                                               self.frozen, summary)])
        else:
            width = min(n, 64)
            floor = self.contact
            height = floor.plan.height if floor else np.float32(0)
            radii = floor.radii if floor else self.weights
            summary = self.buffer(np.empty((width, 2), np.float64))
            # Keep the host summary bounded while distributing long stripes
            # across many blocks. The final pass only reduces pairs of maxima.
            lanes = 4096 if self.mode == "cuda" and max(n, len(self.weights)) >= 4096 else width
            partial = self.buffer(np.empty((lanes, 2), np.float64)) if lanes > width else summary
            stripes = self.bind(summarize, [(lanes, n, errors, self.position, len(self.weights),
                                             int(floor is not None), height, radii, partial)])
            if lanes > width:
                from ._elastic_residual import reduce_stripes
                finish = self.bind(reduce_stripes, [(width, lanes, partial, summary)])

                def reduce(stream=None):
                    stripes(stream)
                    finish(stream)
            else:
                reduce = stripes

        self._summary = summary

        def evaluate(stream=None):
            cells(stream)
            if gather is not None:
                gather(stream)
            reduce(stream)

        self._evaluate = evaluate

        def check():
            if self._graph is None:
                evaluate(self._direct_stream)
                if self._direct_stream is not None:
                    self._direct_stream.synchronize()
            else:
                self._stream.synchronize()
            values = self.read(summary)
            status = values[:, 0].min()
            if status < 0:
                prefix = ""
                if self.keys:
                    slot = np.flatnonzero(values[:, 0] < 0)[0]
                    prefix = f"world {self.keys[slot]}: "
                    status = values[slot, 0]
                raise FloatingPointError(prefix + {-1: "inverted tetrahedron", -2: "collapsed membrane",
                                                   -3: "non-finite elastic residual"}[status])
            if self.keys:
                self.failed_slot = int(np.argmax(values[:, 0] > self.tolerance))
            return float(values[:, 0].max()), float(values[:, 1].max())

        return check

    def buffer(self, value, *, lifetime=None):
        if self.mode != "cuda":
            return np.array(value, order="C", copy=True)
        array = self.tx.cuda_array(value)
        (self.resources if lifetime is None else lifetime).callback(array.free)
        return array

    def zero(self, array, stream=None):
        if self.mode == "cuda":
            array.zero(stream=stream)
        else:
            array.fill(0)

    def read(self, array):
        return array.to_numpy() if self.mode == "cuda" else array

    def read_prefix(self, array, count):
        """Copy only the initialized rows of growable, contiguous query tables."""
        if self.mode != "cuda":
            return array[:count]
        if count == len(array):
            return array.to_numpy()
        view = self.tx.CudaArray.from_external(
            int(array.device_ptr), (count, *array.shape[1:]), array.host_dtype,
            owner=array, device=array.device_ordinal,
        )
        try:
            return view.to_numpy()
        finally:
            view.free()

    def bind(self, kernel, calls, *, specialize=(), block_size=None):
        # Bind stable storage before any stream capture.
        if self.mode == "cuda":
            # Only use a fixed grid when the outer range is the first argument
            # and the kernel explicitly fixes the block size.
            def prepare(args):
                grid = (args[0] + block_size - 1) // block_size if block_size else None
                return kernel.prepare_cuda(*args, specialize=specialize, grid_dim=grid)

            commands = tuple(prepare(args) for args in calls)

            def replay(stream=None):
                for command in commands:
                    command.launch(stream=stream)

            return replay
        batch = self.tx.CpuLaunchBatch(mode=self.mode, dispatch="prepared_list")
        self.resources.callback(batch.close)
        with batch.capture():
            for args in calls:
                kernel(*args, mode=self.mode)
        launch = batch.finalize().replay
        return lambda stream=None: launch()

    def colors(self, kernel, offsets, args):
        args = [*args, self.frozen, self.stride]
        return self.bind(kernel, [(int(end - start), int(start), *args)
                                  for start, end in zip(offsets[:-1], offsets[1:])])

    def _capture(self, config):
        tx = self.tx
        if ((not self.contact or self.contact._floor_response is not None)
                and config.iterations <= np.iinfo(np.int32).max
                and (self.sweeps_per_check > 1
                     or getattr(tx.cuda, "is_conditional_graph_supported", lambda: False)())):
            from ._elastic_graph import prepare_step
            self._record_step, self.solve_step = prepare_step(self, config)
        stream = self._stream = tx.cuda_stream()
        self.resources.callback(stream.destroy)
        graph = tx.Graph(stream=stream, mode="cuda_stream", optimize=False)
        self.resources.callback(graph.destroy)
        self.resources.callback(stream.synchronize)
        with graph:
            if self.solve_step:
                self._record_step(stream)
            else:
                self._project(stream)
                self._evaluate(stream)
        if graph.backend != "cuda":
            raise RuntimeError("mesh capture requires a native CUDA graph")
        self._graph = graph

    def bind_banks(self, source, force, candidate, lifetime):
        """Capture against a fixed pair of banks. Only the candidate is writable."""
        stream = self._stream
        graph = self.tx.Graph(stream=stream, mode="cuda_stream", optimize=False)
        lifetime.callback(graph.destroy)
        if self.contact:
            candidate.packet = self.buffer(np.empty((len(self.weights), 6), np.float32), lifetime=lifetime)
        with graph:
            self.original.copy_from_device(source.position, stream=stream)
            self.previous.copy_from_device(source.velocity, stream=stream)
            self.external.copy_from_device(force, stream=stream)
            self._record_step(stream)
            candidate.position.copy_from_device(self.position, stream=stream)
            candidate.velocity.copy_from_device(self.velocity, stream=stream)
            if self.contact:
                candidate.packet.copy_from_device(self.contact._floor_response.packet, stream=stream)
        if graph.backend != "cuda":
            raise RuntimeError("resident mesh requires a native CUDA graph")
        return graph

    def project(self):
        if self._graph is not None:
            self._graph.replay()
        else:
            self._project(self._direct_stream)

    def _project(self, stream=None):
        for _ in range(self.sweeps_per_check):
            self._sweep(stream)
        if self.contact and not self._mesh.solves_floor:
            self.detect(stream)
            self.project_floor(stream)

    def upload(self, target, source):
        if self.mode == "cuda":
            target.copy_from(np.ascontiguousarray(source))
        else:
            np.copyto(target, source)

    def invalid_row(self):
        if not hasattr(self, "_check_finite"):
            from ._elastic_frames import finite_rows

            n = len(self.weights)
            width = min(n, 64)
            self._flags = self.buffer(np.empty(width, np.int32))
            self._check_finite = self.bind(finite_rows, [(n, self.position, self.velocity, self._flags, width)])
        self._check_finite()
        return int(self._flags.to_numpy().max())

    def begin(self, state, force, *, device=False):
        for target, source in ((self.original, state.position), (self.previous, state.velocity),
                               (self.external, force)):
            if device:
                target.copy_from_device(source)
            else:
                self.upload(target, source)
        if self.solve_step:
            return
        if self.contact:
            self.zero(self.contact.touched)
            self.zero(self.contact.correction)
        if self.worlds > 1:
            self.zero(self.frozen)
        self.predict()

    def close(self):
        self.resources.close()
        self._record_step = None
        self.intermediate_error = None
        # Release closures referring to this workspace on a timestep change.
        self.reset = self._sweep = self.residual = self.contact = self._evaluate = self._graph = None
        self.solve_step = None
