"""Selected-world site projection of retained solve-time body measurements."""

import numpy as np
import tyx as tx

from ..builders.native_sites import NativeBodySites


@tx.func
def _rotate(q: tx.vec4f, v: tx.vec3f) -> tx.vec3f:
    axis = tx.vec3f(q[0], q[1], q[2])
    return v + 2.0 * tx.cross(axis, tx.cross(axis, v) + q[3] * v)


@tx.kernel(gradient="unsupported")
def _sample(
    selected: tx.Array[tx.i32],
    count: tx.Array[tx.i32],
    gate: tx.Array[tx.i32],
    native_error: tx.Array[tx.i32],
    bodies: tx.Array[tx.i32],
    anchors: tx.ndarray(tx.f32, 2),
    position: tx.ndarray(tx.f32, 3),
    rotation: tx.ndarray(tx.f32, 3),
    com: tx.ndarray(tx.f32, 3),
    specific: tx.ndarray(tx.f32, 3),
    alpha: tx.ndarray(tx.f32, 3),
    twist: tx.ndarray(tx.f32, 3),
    wrench: tx.ndarray(tx.f32, 3),
    output: tx.ndarray(tx.f32, 2),
    errors: tx.Array[tx.i32],
    rows: tx.i32,
):
    for i in tx.range(rows * bodies.shape[0]):
        if gate[0] == 0 and native_error[0] == 0:
            row, site = i // bodies.shape[0], i % bodies.shape[0]
            if row < count[0]:
                world, body = selected[row], bodies[site]
                # Selector validation belongs to the batch boundary; guard before any indexing.
                if world < 0 or world >= position.shape[0]:
                    tx.atomic_or(errors[0], 1)
                else:
                    q = tx.vec4f(
                        rotation[world, body, 1],
                        rotation[world, body, 2],
                        rotation[world, body, 3],
                        rotation[world, body, 0],
                    )
                    invq = tx.vec4f(-q[0], -q[1], -q[2], q[3])
                    local = tx.vec4f(
                        -anchors[site, 3], -anchors[site, 4], -anchors[site, 5], anchors[site, 6]
                    )
                    p = tx.vec3f(
                        position[world, body, 0], position[world, body, 1], position[world, body, 2]
                    )
                    c = tx.vec3f(com[world, body, 0], com[world, body, 1], com[world, body, 2])
                    r = (
                        p
                        + _rotate(q, tx.vec3f(anchors[site, 0], anchors[site, 1], anchors[site, 2]))
                        - c
                    )
                    a = tx.vec3f(
                        alpha[world, body, 0], alpha[world, body, 1], alpha[world, body, 2]
                    )
                    omega = tx.vec3f(
                        twist[world, body, 3], twist[world, body, 4], twist[world, body, 5]
                    )
                    f = tx.vec3f(
                        specific[world, body, 0], specific[world, body, 1], specific[world, body, 2]
                    )
                    f = _rotate(
                        local,
                        _rotate(invq, f + tx.cross(a, r) + tx.cross(omega, tx.cross(omega, r))),
                    )
                    gyro = _rotate(local, _rotate(invq, omega))
                    force = tx.vec3f(
                        wrench[world, body, 0], wrench[world, body, 1], wrench[world, body, 2]
                    )
                    torque = tx.vec3f(
                        wrench[world, body, 3], wrench[world, body, 4], wrench[world, body, 5]
                    ) - tx.cross(r, force)
                    force = _rotate(local, _rotate(invq, force))
                    torque = _rotate(local, _rotate(invq, torque))
                    for j in range(3):
                        output[i, j] = f[j]
                        output[i, j + 3] = gyro[j]
                        output[i, j + 6] = force[j]
                        output[i, j + 9] = torque[j]
                    for j in range(12):
                        if not tx.isfinite(output[i, j]):
                            tx.atomic_or(errors[0], 1)


@tx.kernel(gradient="unsupported")
def sample_magnetic_field(
    selected: tx.Array[tx.i32],
    count: tx.Array[tx.i32],
    gate: tx.Array[tx.i32],
    native_error: tx.Array[tx.i32],
    bodies: tx.Array[tx.i32],
    anchors: tx.ndarray(tx.f32, 2),
    rotation: tx.ndarray(tx.f32, 3),
    magnetic: tx.ndarray(tx.f32, 2),
    output: tx.ndarray(tx.f32, 2),
    errors: tx.Array[tx.i32],
    rows: tx.i32,
):
    for i in tx.range(rows * bodies.shape[0]):
        if gate[0] == 0 and native_error[0] == 0:
            row, site = i // bodies.shape[0], i % bodies.shape[0]
            if row < count[0]:
                world = selected[row]
                if world < 0 or world >= rotation.shape[0]:
                    tx.atomic_or(errors[0], 1)
                else:
                    body, option_row = bodies[site], world % magnetic.shape[0]
                    inverse_body = tx.vec4f(
                        -rotation[world, body, 1], -rotation[world, body, 2],
                        -rotation[world, body, 3], rotation[world, body, 0],
                    )
                    inverse_site = tx.vec4f(
                        -anchors[site, 3], -anchors[site, 4], -anchors[site, 5], anchors[site, 6],
                    )
                    field = tx.vec3f(magnetic[option_row, 0], magnetic[option_row, 1], magnetic[option_row, 2])
                    local_field = _rotate(inverse_site, _rotate(inverse_body, field))
                    for axis in range(3):
                        output[i, 12 + axis] = local_field[axis]
                        if not tx.isfinite(local_field[axis]):
                            tx.atomic_or(errors[0], 1)


class PreparedSiteMeasurements:
    """Owned projection output/scratch; caller retains until stream work completes.

    Values are [selected row * site count, component]. The wrench is
    parent-on-child at site origin in site axes. Optional magnetic projection
    uses the same solver evaluation pose and adds columns 12 through 14.
    """

    contract_version = 1

    def __init__(self, runtime, binding, *, magnetic=False, inertial=True):
        if (
            not isinstance(binding, NativeBodySites)
            or binding.contract_version != 1
            or binding.compilation is not runtime._compilation
        ):
            raise ValueError("site binding belongs to another compilation or contract")
        if not (magnetic or inertial):
            raise ValueError("site projection requires at least one measurement")
        if inertial and runtime._body_measurements is None:
            raise RuntimeError("site projection requires body_measurements=True")
        if (
            not binding.sites
            or len(binding.sites) != len(binding.bodies)
            or any(type(i) is not int or not 0 <= i < runtime._model.nbody for i in binding.bodies)
        ):
            raise ValueError("site binding has invalid native body indices")
        self._closed = False
        self.runtime, self.binding = runtime, binding
        self.storage = runtime.storage_binding()
        self.mode = (
            "cuda" if self.storage.device != "cpu"
            else "cpu_cpp" if runtime.kernel_execution == "aot" else "cpu_llvm"
        )
        self.resources = []
        self.bodies = self._array(np.asarray(binding.bodies, np.int32), tx.i32)
        self.anchors = self._array(
            np.asarray([(*s.position, *s.rotation_xyzw) for s in binding.sites], np.float32), tx.f32
        )
        self.values = tx.empty(
            (runtime.nworld * len(binding.sites), 15 if magnetic else 12),
            tx.f32, device=self.storage.device,
        )
        self.resources.append(self.values)
        self.errors = self._array(np.zeros(1, np.int32), tx.i32)
        fields = (
            "xpos",
            "xquat",
            "measured_body_com_position",
            "measured_body_specific_acceleration",
            "measured_body_angular_acceleration",
            "measured_body_com_twist",
            "measured_body_internal_wrench",
        )
        self.inputs = (
            tuple(tuple(self.storage.borrow(f, bank) for f in fields) for bank in (0, 1))
            if inertial else ()
        )
        self.magnetic = None
        self.rotations = ()
        if magnetic:
            field = runtime._model.opt.magnetic
            self.magnetic = field.view(tx.f32).reshape((field.shape[0], 3))
            self.rotations = tuple(self.storage.borrow("xquat", bank) for bank in (0, 1))
        self.native_error = self.storage.borrow("execution_error", 0)

    def _array(self, values, dtype):
        array = tx.empty(values.shape, dtype, device=self.storage.device)
        self.resources.append(array)
        array.assign(values, stream=self.storage.stream)
        return array

    def sample(self, selected, count, gate, rows):
        """Enqueue a projection, returning no host result or completion wait.

        Caller prevalidates unique world IDs and count[0]==rows in the same
        stream, retains inputs, and excludes concurrent mutation/close. Inputs
        must not alias this plan's output/error resources. A nonzero gate
        suppresses work. Check errors after completion before publishing values.
        """
        self.storage.require_valid()
        if self._closed:
            raise RuntimeError("site measurement plan is closed")
        if type(rows) is not int or not 0 <= rows <= self.runtime.nworld:
            raise ValueError("site sample rows exceed prepared capacity")
        for array, size in ((selected, rows), (count, 1), (gate, 1)):
            if (
                array.dtype != tx.i32
                or array.ndim != 1
                or array.size < size
                or str(array.device) != self.storage.device
                or tuple(array.strides) != (4,)
            ):
                raise ValueError(
                    "site selection/count/gate require same-device contiguous int32 arrays"
                )
        stream = self.storage.stream
        self.errors.zero_(stream=stream)
        if rows:
            bank = self.runtime.observation_bank
            if self.inputs:
                _sample(
                    selected, count, gate, self.native_error, self.bodies, self.anchors,
                    *self.inputs[bank], self.values, self.errors, rows, mode=self.mode, stream=stream,
                )
            if self.magnetic is not None:
                sample_magnetic_field(
                    selected, count, gate, self.native_error, self.bodies, self.anchors,
                    self.rotations[bank], self.magnetic, self.values, self.errors, rows,
                    mode=self.mode, stream=stream,
                )

    @property
    def allocated_bytes(self):
        return sum(a.size * np.dtype(a.dtype.numpy_dtype).itemsize for a in self.resources)

    def close(self):
        if self.resources and self.storage.stream is not None:
            self.storage.stream.synchronize()
        self.resources.clear()
        self.inputs = self.rotations = ()
        self.magnetic = None
        self.values = self.bodies = self.anchors = self.errors = None
        self._closed = True


@tx.kernel(gradient="unsupported")
def gather_fixed_wrench(
    requests: tx.ndarray(tx.i32, 2),
    anchors: tx.ndarray(tx.f32, 2),
    position: tx.ndarray(tx.f32, 3),
    rotation: tx.ndarray(tx.f32, 3),
    com: tx.ndarray(tx.f32, 3),
    wrench: tx.ndarray(tx.f32, 3),
    output: tx.ndarray(tx.f32, 2),
):
    for i in tx.range(requests.shape[0]):
        world, body, frame = requests[i, 0], requests[i, 1], requests[i, 2]
        force = tx.vec3f(0.0, 0.0, 0.0)
        torque = tx.vec3f(0.0, 0.0, 0.0)
        status = 0.0
        if world >= 0:
            q = tx.vec4f(rotation[world, body, 1], rotation[world, body, 2],
                         rotation[world, body, 3], rotation[world, body, 0])
            invq = tx.vec4f(-q[0], -q[1], -q[2], q[3])
            inv_anchor = tx.vec4f(-anchors[frame, 3], -anchors[frame, 4],
                                  -anchors[frame, 5], anchors[frame, 6])
            anchor = tx.vec3f(anchors[frame, 0], anchors[frame, 1], anchors[frame, 2])
            origin = tx.vec3f(position[world, body, 0], position[world, body, 1],
                              position[world, body, 2])
            center = tx.vec3f(com[world, body, 0], com[world, body, 1], com[world, body, 2])
            world_force = tx.vec3f(wrench[world, body, 0], wrench[world, body, 1],
                                  wrench[world, body, 2])
            world_torque = tx.vec3f(wrench[world, body, 3], wrench[world, body, 4],
                                   wrench[world, body, 5])
            offset = origin + _rotate(q, anchor) - center
            moment = _rotate(inv_anchor, _rotate(invq, world_torque - tx.cross(offset, world_force)))
            load = _rotate(inv_anchor, _rotate(invq, world_force))
            if (tx.isfinite(load[0]) and tx.isfinite(load[1]) and tx.isfinite(load[2])
                    and tx.isfinite(moment[0]) and tx.isfinite(moment[1]) and tx.isfinite(moment[2])):
                force = load
                torque = moment
                status = 1.0
        output[i, 0] = status
        output[i, 1] = force[0]
        output[i, 2] = force[1]
        output[i, 3] = force[2]
        output[i, 4] = torque[0]
        output[i, 5] = torque[1]
        output[i, 6] = torque[2]


class FixedJointWrenchReader:
    """Selected native solve-time loads, parent acting on child, at the joint origin in joint axes."""

    def __init__(self, template, runtime):
        if template.compilation is not runtime._compilation:
            raise ValueError("fixed joint frames belong to a different compilation")
        self.runtime = runtime
        self.storage = runtime.storage_binding()
        self.mode = "cpu_cpp" if self.storage.device == "cpu" else "cuda"
        frames = template.fixed_joint_frames
        body_ids = dict(template.body_bindings)
        self.frames = {(f.instance, f.source_name): (body_ids[f.child_body], i)
                       for i, f in enumerate(frames)}
        self.request = None
        if frames:
            self.inputs = tuple(tuple(self.storage.borrow(field, bank) for field in (
                "xpos", "xquat", "measured_body_com_position", "measured_body_internal_wrench"
            )) for bank in (0, 1))
            self.anchors = tx.empty((len(frames), 7), tx.f32, device=self.storage.device)
            self.anchors.assign(np.asarray([f.child_anchor for f in frames], np.float32),
                                stream=self.storage.stream)

    def read_into(self, bindings, destination, *, candidate=False):
        """Copy [valid,Fx,Fy,Fz,Tx,Ty,Tz] for each (instance,joint,world). Missing rows are zero."""
        with self.runtime._scope():
            self._read(tuple(bindings), destination, candidate=candidate)

    def _read(self, bindings, destination, *, candidate=False):
        if (not isinstance(destination, np.ndarray) or destination.shape != (len(bindings), 7)
                or destination.dtype != np.float32 or not destination.flags.c_contiguous
                or not destination.flags.writeable):
            raise ValueError("wrench destination requires a writable contiguous (rows,7) FP32 array")
        self.storage.require_valid()
        if candidate and self.runtime.pending_execution is None:
            raise RuntimeError("fixed-joint candidate requires a pending execution")
        if not candidate and self.runtime.pending_execution is not None:
            raise RuntimeError("fixed-joint wrench requires completed PHYMEO execution")
        bank = self.runtime.observation_bank if candidate else self.runtime.active_bank
        if not bindings or not self.frames:
            destination.fill(0)
            return
        stream = self.storage.stream
        if self.request != bindings:
            indices = np.full((len(bindings), 3), -1, np.int32)
            for i, (instance, joint, world) in enumerate(bindings):
                if (instance, joint) in self.frames and 0 <= world < self.runtime.nworld:
                    indices[i] = (world, *self.frames[instance, joint])
            ids = tx.empty(indices.shape, tx.i32, device=self.storage.device)
            result = tx.empty(destination.shape, tx.f32, device=self.storage.device)
            ids.assign(indices, stream=stream)
            self.indices, self.result, self.request = ids, result, bindings
        gather_fixed_wrench(self.indices, self.anchors, *self.inputs[bank],
                            self.result, mode=self.mode, stream=stream)
        if self.mode == "cpu_cpp":
            destination[:] = self.result.host_view()
        else:
            self.result.copy_to_host(destination, stream=stream)


@tx.kernel(gradient="unsupported")
def wrench_at_child_com(
    root_ids: tx.Array[tx.i32],
    subtree: tx.ndarray(tx.f32, 3),
    com: tx.ndarray(tx.f32, 3),
    spatial: tx.ndarray(tx.f32, 3),
    output: tx.ndarray(tx.f32, 3),
):
    # RNE returns world axes and a moment about the root subtree COM.
    for i in tx.range(output.shape[0] * output.shape[1]):
        w, b = i // output.shape[1], i % output.shape[1]
        r = root_ids[b]
        offset = tx.vec3f(
            com[w, b, 0] - subtree[w, r, 0],
            com[w, b, 1] - subtree[w, r, 1],
            com[w, b, 2] - subtree[w, r, 2],
        )
        force = tx.vec3f(spatial[w, b, 3], spatial[w, b, 4], spatial[w, b, 5])
        torque = tx.vec3f(spatial[w, b, 0], spatial[w, b, 1], spatial[w, b, 2]) - tx.cross(
            offset, force
        )
        for axis in range(3):
            output[w, b, axis] = force[axis]
            output[w, b, axis + 3] = torque[axis]


class TyxFixedJointWrenches:
    """Prepared solve-time projection in (world, fixed joint) order."""

    def __init__(self, template, model, data, device):
        self.keys = [(f.instance, f.source_name) for f in template.fixed_joint_frames]
        self.worlds = data.nworld
        if not self.keys:
            return
        self.device = device
        nbody = model.nbody
        def view(a, width):
            return a.view(tx.f32).reshape((self.worlds, nbody, width))
        self.roots = model.body_rootid.view(tx.i32).flatten()
        self.subtree = view(data.subtree_com, 3)
        self.centers = view(data.xipos, 3)
        self.spatial = view(data.cfrc_int, 6)
        self.positions = view(data.xpos, 3)
        self.rotations = view(data.xquat, 4)
        self.loads = tx.empty((self.worlds, nbody, 6), tx.f32, device=device)
        frames = template.fixed_joint_frames
        bodies = dict(template.body_bindings)
        requests = [(w, bodies[f.child_body], i) for w in range(self.worlds)
                    for i, f in enumerate(frames)]
        self.requests = tx.Array(np.asarray(requests, np.int32), device=device)
        self.anchors = tx.Array(np.asarray([f.child_anchor for f in frames], np.float32), device=device)
        self.output = tx.empty((len(requests), 7), tx.f32, device=device)

    def sample(self):
        from tyx.runtime import get_cpu_mode
        if not self.keys:
            return np.empty((self.worlds, 0, 6), np.float32)
        mode = get_cpu_mode() if self.device == "cpu" else "cuda"
        wrench_at_child_com(self.roots, self.subtree, self.centers, self.spatial, self.loads, mode=mode)
        gather_fixed_wrench(self.requests, self.anchors, self.positions, self.rotations,
                            self.centers, self.loads, self.output, mode=mode)
        rows = self.output.numpy().reshape(self.worlds, len(self.keys), 7)
        if not np.all(rows[:, :, 0] == 1):
            raise ValueError("invalid fixed-joint measurement")
        return rows[:, :, 1:]
