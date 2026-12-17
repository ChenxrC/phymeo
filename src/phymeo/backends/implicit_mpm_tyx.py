"""Resident TYX grid and material history for implicit MPM."""

from importlib.util import find_spec
from math import isfinite
from numbers import Integral, Real


def _solver_type():
    if find_spec("tyx.compat.warp.fem") is None:
        raise ImportError("mpm_tyx requires a TYX wheel with FEM support "
                          "(verified at 7d7106f); older 0.2.0a2 wheels lack it.")
    from mpm_tyx import SolverImplicitMPM

    return SolverImplicitMPM


class ImplicitMPMTyxSession:
    """Advance one material history on CUDA with two resident particle frames.

    The state returned by step is borrowed. Its buffer is reused two steps later.
    Inputs for moving colliders can be written directly into the current state.
    A new session starts a new solver history, including grid and contact warmstarts.
    """

    @staticmethod
    def register_custom_attributes(builder):
        _solver_type().register_custom_attributes(builder)

    def __init__(self, model, config=None, *, states=None, capture_dense=False):
        solver = _solver_type()
        from mpm_tyx import model_wp
        from mpm_tyx._particles import ParticleBinding

        if not isinstance(model, ParticleBinding):
            # Compatibility for a caller explicitly providing a Newton-owned model.
            from mpm_tyx._storage import wp as model_wp
        self._storage = model_wp
        if not model.device.is_cuda:
            raise ValueError("the Phymeo implicit MPM session requires a CUDA model")
        if config is None:
            config = solver.Config()
            config.grid_type = "dense"
        if config.grid_type not in ("dense", "fixed"):
            raise NotImplementedError("the implicit MPM session requires a Cartesian grid")
        self._fixed_grid = config.grid_type == "fixed"
        self._dense_graph = capture_dense
        if not isinstance(self._dense_graph, bool):
            raise TypeError("capture_dense must be a boolean")
        if self._dense_graph and not (
            isinstance(model, ParticleBinding) and config.grid_type == "dense" and config.max_active_cell_count == -1
            and config.transfer_scheme == "pic" and config.integration_scheme == "pic"
            # Particle stress travels with the two persistent state banks.
            # Grid stress would require remapping across logical grid changes.
            and config.warmstart_mode in ("none", "particles")
            and config.velocity_basis == "Q1" and config.strain_basis == "P0"
            and config.collider_basis in ("Q1", "S2") and config.solver in ("auto", "gs", "gauss-seidel")
        ):
            raise ValueError("dense capture requires native dense PIC, Q1 velocity, P0 strain, "
                             "Q1/S2 colliders, dynamic cell count, GS and warmstart_mode none or particles")
        if self._fixed_grid or self._dense_graph:
            from tyx import cuda

            if self._fixed_grid and config.max_active_cell_count <= 0:
                raise ValueError("fixed graph execution requires positive max_active_cell_count")
            if not cuda.is_conditional_graph_supported():
                raise RuntimeError("captured MPM steps require native CUDA conditional graphs")
        self._capture_stream = None
        self._frame_key = None
        self._frame_graphs = {}
        self._frame_stream = None
        if states is None:
            states = model.state(), model.state()
        current, following = states
        if current is following:
            raise ValueError("MPM requires two independent state buffers")
        for state in states:
            if not hasattr(state, "mpm"):
                raise ValueError(
                    "register MPM attributes on the builder before finalizing the model"
                )
            if (
                state.particle_q.shape != (model.particle_count,)
                or state.particle_q.device != model.device
            ):
                raise ValueError("MPM state particle count or device differs from the model")
        if current.particle_q.size and current.particle_q.ptr == following.particle_q.ptr:
            raise ValueError("MPM states share particle positions")
        self.model = model
        from tyx import fem
        # A dynamic grid changes size as the material moves. Bound idle FEM
        # buffers retained across steps independently of active solver storage.
        self._temporary_store = fem.TemporaryStore(max_cached_bytes=64 * 1024**2)
        options = {"_dense_replay": True} if self._dense_graph else {}
        self._solver = solver(model, config, temporary_store=self._temporary_store, **options)
        if isinstance(model, ParticleBinding) and model.kinematic_meshes:
            self._solver._last_step_data.require_collider_previous_position(model.body_q)
        if (self._fixed_grid or self._dense_graph) and isinstance(model, ParticleBinding):
            self._capture_stream = cuda.stream(device=model.device.ordinal)
        self._closed = False
        self._current, self._following = current, following
        self.steps = 0
        self.time = 0.0
        self._failed = False
        self._invalid_frame = None

    @property
    def state(self):
        return self._current

    @staticmethod
    def copy_particle_vector(source, destination):
        """Finish the device copy before the caller releases its mapped buffer."""
        import tyx as tx

        if (not isinstance(destination, tx.Array) or destination.device != source.device
                or destination.dtype != source.dtype or destination.shape != source.shape
                or not destination.is_contiguous):
            raise ValueError("expected a contiguous particle vector array on the solver device")
        stream = tx.get_stream(source.device)
        destination.assign(source, stream=stream)
        stream.synchronize()

    def extract_surface(self, surface, positions):
        """Use the current collision meshes and prescribed poses without changing solver settings."""
        surface.launch(positions, self.model.particle_radius, self._solver._mpm_model.collider, self.state)

    def validate_particle_frame(self):
        """Complete the resident frame and transfer only its finite-value flag."""
        from mpm_tyx._particles import _check_particle_frame, wp

        if self._invalid_frame is None:
            self._invalid_frame = wp.zeros(1, dtype=wp.int32, device=self.model.device)
        state = self.state
        wp.launch(_check_particle_frame, dim=self.model.particle_count, device=self.model.device,
                  inputs=[state.particle_q, state.particle_qd, self._invalid_frame])
        if self._invalid_frame.numpy()[0]:
            raise ValueError("MPM returned a non-finite particle frame")

    def _enqueue_steps(self, substep_dt, substeps, project_outside):
        current, following = self._current, self._following
        for _ in range(substeps):
            self._solver.step(current, following, control=None, contacts=None, dt=substep_dt)
            if project_outside:
                self._solver.project_outside(following, following, substep_dt)
            current, following = following, current

    def _run_frame_graph(self, dt, substeps, project_outside):
        import tyx

        owner = self._storage.get_stream(self.model.device)
        stream = tyx.CudaStream.from_protocol(owner, device=self.model.device.ordinal)
        if self._frame_stream is not None and int(stream.handle) != int(self._frame_stream.handle):
            raise ValueError("fixed MPM sessions must advance on their owning CUDA stream")
        self._frame_stream = stream
        key = (dt, substeps, project_outside)
        if key != self._frame_key:
            for previous in self._frame_graphs.values():
                previous.destroy()
            self._frame_graphs.clear()
            self._frame_key = key
        # Odd substep counts alternate the two resident input/output buffers.
        direction = id(self._current)
        graph = self._frame_graphs.get(direction)
        if graph is None:
            graph = tyx.Graph(stream=stream, mode="cuda_stream")
            with tyx.use_stream(stream), graph:
                self._enqueue_steps(dt / substeps, substeps, project_outside)
            self._frame_graphs[direction] = graph
        graph.replay(stream=stream)

    def _discard_graphs(self):
        if self._frame_graphs:
            self._storage.synchronize_device(self.model.device)
            for graph in self._frame_graphs.values():
                graph.destroy()
            self._frame_graphs.clear()

    def _run_dense_graphs(self, dt, substeps, project_outside):
        from tyx import use_stream

        current, following = self._current, self._following
        try:
            with use_stream(self._capture_stream, sync_enter=True, sync_exit=True):
                for _ in range(substeps):
                    self._solver._dense_plan.prepare(self._solver, self._current.particle_q, self._discard_graphs)
                    self._run_frame_graph(dt / substeps, 1, project_outside)
                    self._current, self._following = self._following, self._current
        finally:
            # The caller publishes the final bank and advances the clock once.
            self._current, self._following = current, following

    def step(self, dt, *, project_outside=False, substeps=1):
        """Advance by dt on the model stream, optionally splitting it into equal substeps.

        Fixed grids capture the complete frame, including projection, and replay on
        the same CUDA stream. Update resident state and collider arrays in place.
        A change of dt, substep count or projection setting records a new frame.
        Size the fixed grid and its active-cell capacity for the material's full travel.
        """
        if self._closed:
            raise RuntimeError("MPM session is closed")
        if self._failed:
            raise RuntimeError("a failed MPM step invalidated this session's warmstart")
        if isinstance(dt, bool) or not isinstance(dt, Real) or not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a positive finite timestep")
        if not isinstance(project_outside, bool):
            raise TypeError("project_outside must be a boolean")
        if isinstance(substeps, bool) or not isinstance(substeps, Integral) or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        dt = float(dt)
        substeps = int(substeps)
        from tyx import cuda

        try:
            if self._dense_graph:
                self._run_dense_graphs(dt, substeps, project_outside)
            elif self._fixed_grid:
                if self._capture_stream is None:
                    self._run_frame_graph(dt, substeps, project_outside)
                else:
                    from tyx import use_stream

                    with use_stream(self._capture_stream, sync_enter=True, sync_exit=True):
                        self._run_frame_graph(dt, substeps, project_outside)
            else:
                with cuda.allocation_scope(device=self.model.device.ordinal):
                    self._enqueue_steps(dt / substeps, substeps, project_outside)
        except BaseException:
            self._failed = True
            raise
        if substeps % 2:
            self._current, self._following = self._following, self._current
        self.steps += substeps
        self.time += dt
        return self._current

    def close(self):
        if self._closed:
            return
        self._storage.synchronize_device(self.model.device)
        for graph in self._frame_graphs.values():
            graph.destroy()
        self._frame_graphs.clear()
        if self._capture_stream is not None:
            self._capture_stream.close()
            self._capture_stream = None
        self._temporary_store.clear()
        self._invalid_frame = None
        self._current = self._following = self._solver = self._frame_stream = self.model = None
        self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("MPM session is closed")
        return self

    def __exit__(self, *_):
        self.close()

    def collect_collider_impulses(self):
        if self._closed:
            raise RuntimeError("MPM session is closed")
        if self._failed:
            raise RuntimeError("a failed MPM step invalidated the session's contact data")
        return self._solver.collect_collider_impulses(self._current)
