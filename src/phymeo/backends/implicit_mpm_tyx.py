"""A resident session for the implicit MPM backend of Newton-TYX."""

from math import isfinite
from numbers import Integral, Real


def _solver_type():
    from mpm_tyx import SolverImplicitMPM

    return SolverImplicitMPM


class ImplicitMPMTyxSession:
    """Advance one material history on CUDA with two resident Newton states.

    The state returned by step is borrowed. Its buffer is reused two steps later.
    Inputs for moving colliders can be written directly into the current state.
    A new session starts a new solver history, including grid and contact warmstarts.
    """

    @staticmethod
    def register_custom_attributes(builder):
        _solver_type().register_custom_attributes(builder)

    def __init__(self, model, config=None, *, states=None):
        solver = _solver_type()
        if not model.device.is_cuda:
            raise ValueError("the Phymeo implicit MPM session requires a CUDA model")
        if config is None:
            config = solver.Config()
            config.grid_type = "dense"
        if config.grid_type not in ("dense", "fixed"):
            raise NotImplementedError("the implicit MPM session requires a Cartesian grid")
        self._fixed_grid = config.grid_type == "fixed"
        if self._fixed_grid:
            from tyx import cuda

            if config.max_active_cell_count <= 0:
                raise ValueError("fixed graph execution requires positive max_active_cell_count")
            if not cuda.is_conditional_graph_supported():
                raise RuntimeError("fixed MPM requires native CUDA conditional graphs")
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
        self._solver = solver(model, config, temporary_store=self._temporary_store)
        self._closed = False
        self._current, self._following = current, following
        self.steps = 0
        self.time = 0.0
        self._failed = False

    @property
    def state(self):
        return self._current

    def _enqueue_steps(self, substep_dt, substeps, project_outside):
        current, following = self._current, self._following
        for _ in range(substeps):
            self._solver.step(current, following, control=None, contacts=None, dt=substep_dt)
            if project_outside:
                self._solver.project_outside(following, following, substep_dt)
            current, following = following, current

    def _run_frame_graph(self, dt, substeps, project_outside):
        import tyx

        from mpm_tyx import model_wp as wp

        owner = wp.get_stream(self.model.device)
        stream = tyx.CudaStream.from_protocol(owner, device=self.model.device.ordinal)
        if self._frame_stream is not None and int(stream.handle) != int(self._frame_stream.handle):
            raise ValueError("fixed MPM sessions must advance on their owning CUDA stream")
        self._frame_stream = stream
        key = (dt, substeps, project_outside)
        if key != self._frame_key:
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
            if self._fixed_grid:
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
        from mpm_tyx import model_wp as wp

        wp.synchronize_device(self.model.device)
        for graph in self._frame_graphs.values():
            graph.destroy()
        self._frame_graphs.clear()
        self._temporary_store.clear()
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
