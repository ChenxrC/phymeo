"""Reusable inverse dynamics for multibody batches. Never mutates a state bank."""

import copy
from types import SimpleNamespace

import numpy as np

_SCRATCH = (
    "qpos qvel qacc mocap_pos mocap_quat xpos xquat xanchor xaxis xmat xipos ximat "
    "geom_xpos geom_xmat site_xpos site_xmat subtree_com cinert cdof cvel cdof_dot "
    "cacc cfrc_ext cfrc_int qfrc_bias"
).split()


class InverseDynamicsQuery:
    """RNE plus joint armature, without passive, actuator, constraint or contact loads.

    Public columns use native scalar/ball tangent coordinates and world COM twists
    for free roots. A compact selection retains the caller's row order.
    """

    def __init__(self, owner, columns, kernels):
        if kernels is None:
            from . import phycore_inverse_kernels as kernels
        self.kernels = kernels
        self.owner = owner
        self.storage = owner.storage_binding()
        dofs = owner.joint_layout.dof_indices
        columns = tuple(range(len(dofs))) if columns is None else tuple(columns)
        if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not -1 <= i < len(dofs)
               for i in columns):
            raise ValueError("Invalid public DOF column.")
        lanes = tuple(dofs[i] if i >= 0 else -1 for i in columns)
        active = [i for i in lanes if i >= 0]
        if not active or len(set(active)) != len(active):
            raise ValueError("Inverse dynamics requires distinct mapped DOFs.")
        try:
            self._prepare(owner, lanes)
        except BaseException:
            self.close()
            raise

    def _prepare(self, owner, lanes):
        m, banks = owner._model, owner._banks
        bank = banks[0]
        if m.ntendon:
            raise NotImplementedError("Inverse dynamics requires an unconstrained tree without tendons.")
        import tyx as tx

        from .phycore_queries import EqType, JointType

        joint_types = m.jnt_type.numpy().reshape(-1)
        if m.neq:
            eq_type = m.eq_type.numpy().reshape(-1)
            eq_data = m.eq_data.numpy().reshape(-1, m.neq, 11)
            if np.any(eq_type != int(EqType.JOINT)) or np.any(eq_data[:, :, 2:5]):
                raise NotImplementedError("Inverse dynamics permits only linear scalar joint equalities.")
            joints = np.concatenate([m.eq_obj1id.numpy().ravel(), m.eq_obj2id.numpy().ravel()])
            if not np.isin(joint_types[joints[joints >= 0]], [int(JointType.HINGE), int(JointType.SLIDE)]).all():
                raise NotImplementedError("Inverse dynamics permits only scalar joint equalities.")

        mapped = {lane for lane in lanes if lane >= 0}
        roots = m.body_rootid.numpy().reshape(-1)
        dof_body = m.dof_bodyid.numpy().reshape(-1)
        mapped_roots = {roots[dof_body[lane]] for lane in mapped}
        if any(lane not in mapped and roots[body] in mapped_roots
               for lane, body in enumerate(dof_body)):
            raise NotImplementedError("All DOFs of each evaluated robot tree require public mappings.")
        free = []
        free_ids = np.flatnonzero(joint_types == int(JointType.FREE))
        if len(free_ids):
            # An implicit free prop can coexist with a robot. A robot's own
            # floating root needs all six public lanes to specify its acceleration.
            jqs, jvs, jbs = (a.numpy().reshape(-1) for a in (m.jnt_qposadr, m.jnt_dofadr, m.jnt_bodyid))
            parents = m.body_parentid.numpy().reshape(-1)
            for j in free_ids:
                body, first = int(jbs[j]), int(jvs[j])
                if roots[body] in mapped_roots:
                    if first not in mapped or parents[body] != 0:
                        raise NotImplementedError("Robot FREE roots require a world parent and six public DOFs.")
                    free.append((int(jqs[j]), first, body))

        self.n, self.width = owner.nworld, len(lanes)
        # Autonomous compilation broadcasts body, joint and inertia parameters.
        # Gravity is the per-world parameter consumed by these native RNE kernels.
        shared = ("qpos0", "body_pos", "body_quat", "jnt_pos", "jnt_axis", "body_ipos",
                  "body_iquat", "body_mass", "body_subtreemass", "body_inertia", "dof_armature")
        if m.opt.gravity.shape[0] != self.n or any(getattr(m, name).shape[0] != 1 for name in shared):
            raise NotImplementedError("Unsupported PhyCore per-world RNE parameter layout.")
        self.model = copy.copy(m)
        self.model.opt = copy.copy(m.opt)
        self.model.opt.gravity = tx.zeros_like(m.opt.gravity)
        self.data = SimpleNamespace(nworld=self.n)
        for name in _SCRATCH:
            original = getattr(bank, name)
            array = tx.zeros_like(original)
            setattr(self.data, name, array)
            # Fixed world transform is initialized by the native compiler.
            if name in ("xpos", "xquat"):
                array.assign(original, stream=self.storage.stream)

        def flat(a):
            return a.view(tx.f32).flatten()

        self.flat = {name: flat(getattr(self.data, name)) for name in
                     ("qpos", "qvel", "qacc", "qfrc_bias", "mocap_pos", "mocap_quat")}
        self.gathers = []
        for name in ("qpos", "qvel", "mocap_pos", "mocap_quat"):
            inputs = tuple(flat(getattr(b, name)) for b in banks)
            if inputs[0].size:
                self.gathers.append((inputs, self.flat[name], inputs[0].size // self.n))
        self.gathers.append(((flat(m.opt.gravity),) * 2, flat(self.model.opt.gravity), 3))
        self.armature = flat(m.dof_armature)
        self.com = flat(m.body_ipos)
        device = self.storage.device
        self.columns = tx.Array(np.array(lanes, np.int32), device=device)
        self.free = tx.Array(np.array(free, np.int32).reshape(-1, 3), device=device)
        self.force = tx.zeros(self.n * self.width, tx.f32, device=device)
        self.native_error = self.storage.borrow("execution_error", 0)
        self.host_all = np.arange(self.n, dtype=np.int32)
        self.host_counts = np.zeros(self.n, dtype=np.int32)
        self.selected = tx.Array(self.host_all.copy(), device=device)
        self.host_indices = self.host_all.copy() if self.storage.stream is not None else self.selected.host_view()
        self.error = tx.zeros(1, tx.i32, device=device)
        self._run(owner.active_bank, self.selected, self.force, self.force, self.n, self.error)

    @property
    def protected_ranges(self):
        """Address ranges a zero-copy transport must exclude from client buffers."""
        self._require_open()
        return tuple((array.ptr, array.ptr + array.storage.nbytes)
                     for array in (*vars(self.data).values(), self.model.opt.gravity, self.columns,
                                   self.force, self.free, self.selected, self.error) if getattr(array, "size", 0))

    def _project_free(self, kernel, field, rows, force, options):
        if self.free.size:
            kernel(self.flat["qpos"], self.flat["qvel"], self.com, self.free,
                   self.flat[field], self.model.nq, self.model.nv, rows, force, **options)

    def _run(self, bank, selected, source, target, rows, error):
        from .phycore_queries import inverse_dynamics

        k, m, d = self.kernels, self.model, self.data
        d.nworld = rows
        kw = dict(mode="cuda" if self.storage.stream is not None else "cpu_cpp", stream=self.storage.stream)
        for inputs, dst, width in self.gathers:
            k.gather_rows(inputs[bank], selected, error, dst, width, rows, **kw)
        k.expand_acceleration(source, self.columns, error, self.flat["qacc"], m.nv, rows, **kw)
        self._project_free(k.transform_free, "qacc", rows, 0, kw)
        inverse_dynamics(m, d)
        k.add_armature(self.flat["qacc"], self.armature, self.flat["qfrc_bias"], m.nv, rows, **kw)
        self._project_free(k.transform_free, "qfrc_bias", rows, 1, kw)
        k.stage_force(self.flat["qfrc_bias"], self.columns, self.force, error, m.nv, rows, **kw)
        k.publish_force(self.force, target, error, self.native_error, rows * self.width, **kw)

    def _host_selection(self, kind, values, rows):
        selected = self.host_indices
        if kind == 0 and rows == self.n:
            selected[:] = self.host_all
        elif kind == 1 and values.dtype in (np.int32, np.int64) and values.shape == (rows,):
            if rows and (values.min() < 0 or values.max() >= self.n):
                raise ValueError("Inverse dynamics environment index out of range.")
            self.host_counts.fill(0)
            np.add.at(self.host_counts, values, 1)
            if self.host_counts.max() > 1:
                raise ValueError("Inverse dynamics environment indices contain duplicates.")
            selected[:rows] = values
        elif kind == 2 and values.dtype in (np.int32, np.uint8) and values.shape in ((self.n,), (self.n, 1)):
            if np.count_nonzero(values) != rows:
                raise ValueError("Inverse dynamics mask count does not match buffer rows.")
            np.compress(values.reshape(-1), self.host_all, out=selected[:rows])
        else:
            raise ValueError("Invalid inverse dynamics selector or row count.")

    def _require_open(self):
        if self.owner is None:
            raise RuntimeError("Inverse dynamics query is closed.")
        self.storage.require_valid()

    def evaluate_into(self, acceleration, out, *, worlds=None, mask=None):
        """Synchronous accepted-state query. Flat or (rows, width) host FP32 arrays."""
        import tyx as tx

        self._require_open()
        if worlds is not None and mask is not None:
            raise ValueError("Specify either worlds or mask.")
        if (not all(isinstance(a, np.ndarray) and a.dtype == np.float32 and a.flags.c_contiguous
                    for a in (acceleration, out)) or not out.flags.writeable or acceleration.shape != out.shape
                or np.shares_memory(acceleration, out)):
            raise ValueError("Inverse dynamics requires nonoverlapping contiguous float32 buffers.")
        rows, extra = divmod(acceleration.size, self.width)
        if extra or rows > self.n or acceleration.shape not in ((rows, self.width), (rows * self.width,)):
            raise ValueError("Inverse dynamics buffer does not match selected row width/count.")
        with self.owner._scope():
            if worlds is not None:
                values = np.asarray(worlds)
                if not values.size and isinstance(worlds, (tuple, list)):
                    values = values.astype(np.int32)
                self._host_selection(1, values, rows)
            elif mask is not None:
                values = np.asarray(mask)
                self._host_selection(2, values.view(np.uint8) if values.dtype == bool else values, rows)
            else:
                self._host_selection(0, None, rows)
            if not rows:
                return
            stream = self.storage.stream
            if stream is None:
                self.error.host_view()[0] = 0
                src, dst = (tx.Array(a.reshape(-1), device="cpu", copy=False) for a in (acceleration, out))
            else:
                self.error.assign(np.zeros(1, np.int32), stream=stream)
                self.selected.assign(self.host_indices, stream=stream)
                src = tx.Array(acceleration.reshape(-1), device=self.storage.device)
                dst = tx.empty(src.size, tx.f32, device=self.storage.device)
            self._run(self.owner.active_bank, self.selected, src, dst, rows, self.error)
            if (self.error.host_view() if stream is None else self.error.numpy(stream=stream))[0]:
                raise ValueError("Inverse dynamics requires finite inputs/results and zero padding.")
            if (self.native_error.host_view() if stream is None else self.native_error.numpy(stream=stream))[0]:
                raise RuntimeError("Cannot publish forces from a rejected execution.")
            if stream is not None:
                dst.copy_to_host(out.reshape(-1), stream=stream)

    def enqueue_selected_into(self, selected, source, target, rows, *, error):
        """Ordered CUDA transport for prevalidated compact selections on the bound stream.

        Caller owns selection validation, buffer lifetimes and deferred error handling.
        The output is suppressed on selector, execution or numerical failure.
        """
        import tyx as tx

        self._require_open()
        arrays = ((selected, tx.i32), (source, tx.f32), (target, tx.f32), (error, tx.i32))
        if (self.storage.stream is None or isinstance(rows, bool) or not isinstance(rows, (int, np.integer))
                or not 0 < rows <= self.n
                or any(not isinstance(a, tx.Array) or a.device != self.force.device or a.dtype != dtype
                       or len(a.shape) != 1 or not a.is_contiguous for a, dtype in arrays)
                or selected.size < rows or error.size != 1 or source.size != rows * self.width
                or target.size != source.size or abs(source.ptr - target.ptr) < source.size * 4):
            raise ValueError("Invalid compact inverse dynamics device buffers.")
        with self.owner._scope():
            self._run(self.owner.ordered_read_bank(), selected, source, target, rows, error)

    def close(self):
        if self.owner is not None:
            if self.storage.stream is not None:
                self.storage.stream.synchronize()
            # A closed query may stay referenced by a context-manager variable.
            # Drop scratch and borrowed views so neither the banks nor their owner stay pinned.
            self.gathers = self.flat = self.model = self.data = None
            self.armature = self.com = self.native_error = self.storage = None
            self.force = self.error = self.columns = self.free = self.selected = None
            self.host_all = self.host_indices = self.host_counts = None
            self.owner = None

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *exc):
        self.close()
