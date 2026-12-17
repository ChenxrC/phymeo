"""One transactional CUDA replay for mesh + articulated multibody contact."""
from contextlib import ExitStack, nullcontext

import numpy as np

from ..core.particle_contact import ParticleStepResult
from ..core.result import StepReport
from ..core.validation import validate_step
from ._elastic_workspace import ElasticWorkspace

# The parallel Newton refinement uses at most 24 columns. A larger live
# patch retries through the general solver; no witness is silently clipped.
_MAX_ROWS = 8
_MAX_PAIRS = 4096


class RetrySegmented(Exception):
    """The candidate was discarded. Retry with general contact handling."""


def supported(pair):
    from .._multibody._src.types import JointType

    rigid = pair.rigid
    if rigid._execution_mode != "cuda_graph" or getattr(rigid, "_has_feedback", False):
        return False
    backend = pair.soft._backend._worlds[0].backend
    if (not backend._cuda_graph or backend._surface is not None or backend._contacts.has_floor
            or backend._contacts.has_spheres or backend.color_count or backend._packed_keys):
        return False
    body = pair._interface
    model = body.query._model
    rt = rigid._owner.runtime
    groups = pair._query.groups
    # record_fresh copies the compiled control bank. An imported motor
    # sharing a protected ctrl prefix still needs the general writer.
    return (not (getattr(rigid, "_motor_v", ()) and rt._controls_binding is not None)
            and rt._capture_reset_banks is None
            and rt._substep_pd is None and not model.ntendon and 0 < model.nv <= 64
            and body.to_mesh is None and not model.nmocap
            and np.isin(model.jnt_type.host_view(), (JointType.SLIDE, JointType.HINGE)).all()
            and np.array_equal(body.layout.v_index, np.arange(model.nv))
            and np.array_equal(body.layout.q_index, np.arange(model.nv))
            and 0 < sum(len(g[4])*len(g[5]) for g in groups) <= _MAX_PAIRS
            and pair._iterations <= np.iinfo(np.int32).max)


class CoupledGraph:
    def __init__(self, pair, dt):
        self.world = pair.soft._backend._worlds[0]
        self.rt = pair.rigid._owner.runtime
        self.batch = pair.rigid._interface == "batch"
        self.snapshot = self.force = None
        self.uploads = 0
        self.dt = dt
        self.replays = self.retries = 0
        backend = self.world.backend
        with ExitStack() as stack, self.rt._scope():
            h = np.float32(dt)
            # Only the elastic workspace belongs to the mesh runtime. Recording
            # the rigid step under that private runtime would lower and load
            # all the already prepared multibody kernels a second time.
            with backend._tx.use_runtime(backend._runtime):
                if backend._workspace is None or backend._workspace.h != h:
                    backend._clear_workspace()
                    backend._workspace = ElasticWorkspace(backend, self.world.model, h)
            self.work = backend._workspace
            if not self.work.solve_step:
                raise RetrySegmented
            self._bind(pair, stack)
            self.close = stack.pop_all().close

    def _bind(self, pair, stack):
        from .._multibody._src.types import JointType
        from . import _coupled_kernels as kernels
        from . import _rigid_exchange as exchange
        from ._elastic_frames import _Frame
        from ._rigid_contact_kernels import project, refine_cuda, seed_normals
        from ._surface_query_kernels import query_surface

        work, rt = self.work, self.rt
        body = pair._interface
        query = body.query
        m = query._model
        nv, nodes = m.nv, body.count
        groups = pair._query.groups
        self.shapes = [body.shapes[group[3]][0] for group in groups]
        self.pairs = np.asarray([(a, b, c, e, 1, i) if kind == "edge_edge" else (a, c, e, f, 0, i)
                                 for i, (kind, _, _, _, left, right, *_) in enumerate(groups)
                                 for a, b in left for c, e, f in right], np.int32)
        self.nodes = nodes
        self.articulated = bool(np.any(m.jnt_type.host_view() == JointType.HINGE)
                                or any(kind != "rigid_vertex" for kind, *_ in groups))
        size = len(self.pairs)
        capacity = min(_MAX_ROWS, size)
        d = 3*capacity

        # With no angular DOFs the Jacobian, mass and gravity bias are
        # constant. Evaluate the compiler's kinematics once at qpos0.
        host = np.zeros((d+nv, 9+nv))
        geometry = np.zeros((3*(capacity if self.articulated else len(groups)), nv+3))
        if not self.articulated:
            self._translation_data(body, groups, host, geometry, d, nv)

        def alloc(value):
            return work.buffer(value, lifetime=stack)

        def empty(shape, dtype=np.float64):
            return alloc(np.empty(shape, dtype))

        def bind(kernel, *args):
            return work.bind(kernel, [args])

        dims = alloc(np.array([nodes, d, self.dt, groups[0][2]]))
        jac = alloc(geometry)
        packet = alloc(host)
        points = sum(len(shape[1]) for shape in body.shapes.values())
        start, end = (empty((nodes+points, 3), np.float32) for _ in range(2))
        pairs = alloc(self.pairs)
        gaps = alloc(pair._query._materials[self.pairs[:, 5], 0].astype(np.float32))
        raw = empty((size, 9), np.float32)
        ids, hits = (alloc(self.pairs), empty((size, 9), np.float32)) if self.articulated else (pairs, raw)
        indices, live = empty(d, np.int32), empty(capacity, np.int32)
        status = self.status = alloc(np.zeros(3, np.int32))
        records = self.records = empty((capacity, 14+nv))
        loads = self.loads = empty((nv, 2))
        self.ctrl = empty(rt._banks[0].ctrl.shape, np.float32) if not self.batch and pair.rigid._motor_v else None
        self.banks = [_Frame(alloc, pair.soft._scene.state()) for _ in range(2)]
        jm, a, x = empty((d, nv)), empty((d, d+6)), empty(d+2)
        cells = work._mesh.ids.astype(np.int32).copy()
        cells[work._mesh.membrane, 3] = -1
        iters = pair._iterations
        query_commands = (bind(query_surface, size, pairs, gaps, start, end, raw),
                          bind(kernels.compact, size, capacity, raw, live, status))
        if self.articulated:
            from ._articulated_plan import MotionPlan
            motion = MotionPlan(rt, body, groups, alloc, empty)
        common = [
            bind(kernels.assemble, d, nv, dims, live, status, hits, ids, work.velocity,
                 work.weights, jac, packet, indices),
            bind(exchange.prepare, d, nv, packet, jm, a),
            bind(exchange.dense, d*d, d, nv, packet, jm, a, indices),
        ]
        if groups[0][2]:
            common.extend((bind(project, status, iters, min(16, iters//4), a, x),
                           bind(refine_cuda, 32, status, min(iters, 200), a, x)))
        else:
            shape = (capacity, capacity+1)
            common.extend((bind(seed_normals, status, iters, a, empty(shape), empty(shape),
                                empty(capacity, np.int32), empty(capacity), empty(capacity)),
                           bind(project, status, iters, 0, a, x)))
        common.append(bind(kernels.check, capacity, nv, int(self.articulated), status, live,
                           ids, start, hits, jac, a, x, records))
        validate = bind(kernels.check_elements, len(cells), alloc(cells), work.position, status)
        self.graphs = []
        self.prepared = []
        if self.batch:
            from tyx.compat import warp as wp

            from .phycore_initial import INTEGRATION_FIELDS

            # A prepared ticket may contain arbitrary state and control edits.
            # Preserve them on the device until the projection is validated.
            self.saved = {key: wp.empty_like(getattr(rt._banks[0], key))
                          for key in INTEGRATION_FIELDS if getattr(rt._banks[0], key).size}
        rt._complete()
        with rt._tyx_execution.graph_options() if rt._tyx_execution is not None else nullcontext():
            for index, bank in enumerate(rt._banks):
                predict = bind(kernels.predict, max(nodes, nv), nv, dims, bank.qvel.storage, loads,
                               packet, start, end, work.original, work.position)
                if self.articulated:
                    contact = motion.commands(bank, bind, dims, packet, status, start, end, pairs, raw,
                                              live, ids, hits, jac, predict, query_commands)
                else:
                    centers = bind(kernels.centers, len(groups), nv, dims, bank.qpos.storage, jac, packet, start, end)
                    contact = (predict, centers, *query_commands)
                respond = bind(kernels.exchange, max(nodes, nv), nv, dims, status, loads,
                               bank.qfrc_applied.storage, packet, indices, x, work.original, work.previous,
                               work.position, work.velocity)
                commands = (work._record_step, *contact, *common, respond, validate)
                if self.batch:
                    capture = bind(kernels.held_effort, nv, bank.qfrc_applied.storage, loads, 0)
                    restore = bind(kernels.held_effort, nv, bank.qfrc_applied.storage, loads, 1)
                    commands = (capture, *commands)

                def record(stream, commands=commands, bank=bank, index=index):
                    if self.ctrl is not None:
                        bank.ctrl.storage.copy_from_device(self.ctrl, stream=stream)
                    src, dst = self.banks[1-index], self.banks[index]
                    work.original.copy_from_device(src.position, stream=stream)
                    work.previous.copy_from_device(src.velocity, stream=stream)
                    for command in commands:
                        command(stream)
                    dst.position.copy_from_device(work.position, stream=stream)
                    dst.velocity.copy_from_device(work.velocity, stream=stream)

                graph = work.tx.Graph(stream=rt._stream, mode="cuda_stream", optimize=False)
                stack.callback(graph.destroy)
                with graph:
                    rt._step_graphs.record_fresh(index, record)
                    if self.batch:
                        restore(rt._stream)
                if graph.backend != "cuda":
                    raise RuntimeError("coupling requires native CUDA Graph")
                self.graphs.append(graph)
                rt._graph_captures += 1
                if self.batch:
                    staged = work.tx.Graph(stream=rt._stream, mode="cuda_stream", optimize=False)
                    stack.callback(staged.destroy)
                    with staged:
                        for key, shadow in self.saved.items():
                            shadow.assign(getattr(bank, key), stream=rt._stream)
                        record(rt._stream)
                        rt._enqueue_step_work(index, 1, record=False)
                        restore(rt._stream)
                    if staged.backend != "cuda":
                        raise RuntimeError("prepared coupling requires native CUDA Graph")
                    self.prepared.append(staged)
                    rt._graph_captures += 1
        stack.callback(rt._complete)

    @staticmethod
    def _translation_data(body, groups, host, geometry, d, nv):
        from .._multibody import cpu_execution_scope
        query = body.query
        m = query._model
        with cpu_execution_scope():
            bank = query._bank
            bank.qpos.host_view()[:] = m.qpos0.host_view()
            bank.qvel.host_view().fill(0)
            query._update_motion()
            inverse = np.linalg.inv(query._read_mass())
            host[d:, 9:] = inverse
            host[d:, 1] = bank.qfrc_bias.host_view()[0]
            host[d:, 2] = bank.qpos.host_view()[0]
            axes = bank.cdof.host_view()[0, :, 3:].astype(float)
            for i, group in enumerate(groups):
                g = group[3]
                _, _, _, active, radius = body.shapes[g]
                j = geometry[3*i:3*i+3]
                j[:, :nv] = axes.T*active
                j[:, nv] = bank.geom_xpos.host_view()[0, g]
                j[0, nv+1] = np.trace(j[:, :nv] @ inverse @ j[:, :nv].T)
                j[0, nv+2] = radius

    @property
    def current(self):
        return self.banks[self.rt.active_bank]

    def stage(self, state, inputs):
        candidate, force, _ = validate_step(self.world.model, state, inputs, self.dt)
        # Sync inputs are mutable. Compare with a private mirror of the exact
        # accepted frame, never assume the caller left an object unchanged.
        if (self.snapshot is None or not np.array_equal(candidate.position, self.snapshot.position)
                or not np.array_equal(candidate.velocity, self.snapshot.velocity)):
            self.work._mesh.checked_edges(candidate.position, prefix="invalid input: ")
            self.current.position.copy_from(candidate.position)
            self.current.velocity.copy_from(candidate.velocity)
            self.snapshot = candidate
            self.uploads += 1
        if self.force is None or not np.array_equal(force, self.force):
            self.work.external.copy_from(force)
            self.force = force

    def advance(self, prediction=None, applied=None, ctrl=None):
        rt = self.rt
        with rt._scope():
            staged = self.batch and rt.pending_execution is not None
            if not staged:
                rt._require_idle()
            if not self.batch:
                self.loads.copy_from(np.column_stack((prediction, applied)))
            if self.ctrl is not None:
                self.ctrl.copy_from(ctrl)
            ticket = rt.pending_execution if staged else rt._open_ticket()
            retain = False
            try:
                if staged:
                    rt._require_ticket(ticket, "prepared")
                    rt._updates.compose_for_execution(rt, ticket[1])
                rt._pending["phase"] = "enqueued"
                (self.prepared if staged else self.graphs)[ticket[1]].replay()
                rt._step_graphs.record_replay()
                self.replays += 1
                count, error, bad_mass = self.status.to_numpy(stream=rt._stream)
                iteration, residual, depth = self.work.step_report.to_numpy(stream=rt._stream)
                if error or bad_mass or not 0 <= residual <= self.work.tolerance:
                    self.retries += 1
                    self.snapshot = self.force = None
                    if staged:
                        for key, shadow in self.saved.items():
                            getattr(rt._banks[ticket[1]], key).assign(shadow, stream=rt._stream)
                        rt._pending["phase"] = "prepared"
                        retain = True
                    raise RetrySegmented
                rt._pending["observations_ready"] = True
                rt._pending["packed_frame"] = not self.batch
                self.contact_count = int(count)
                if self.batch:
                    rt.commit_execution(ticket)
                    return
                rt.complete_execution(ticket)
                self.candidate = ParticleStepResult(
                    self.banks[ticket[1]].host(),
                    StepReport(accepted=True, backend="tyx:cuda", iterations=int(iteration),
                               max_residual=float(residual), max_constraint_error=float(depth)))
                self.contacts = self.read_contacts()
                self.snapshot = self.candidate.state
                rt.accept_execution(ticket)
            finally:
                if not retain and rt.pending_execution is not None:
                    rt.discard_execution(ticket)

    def read_contacts(self):
        from ..sim._elastic_rigid import RigidMeshContact
        count = self.contact_count
        if not count:
            return ()
        records = []
        for row in self.records.to_numpy()[:count]:
            feature = self.pairs[int(row[0])]
            nodes = tuple(int(v) for v in feature[:4] if v < self.nodes)
            group = feature[5]
            shape = self.shapes[group]
            records.append(RigidMeshContact(self.world.key, shape.name, shape.source_body_name,
                                            tuple(row[11:14]), tuple(row[2:5]), nodes,
                                            tuple(row[8:8+len(nodes)]), float(row[1]), tuple(row[5:8]), tuple(row[14:])))
        return tuple(records)
