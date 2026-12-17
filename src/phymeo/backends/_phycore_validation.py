"""Prepared device validation with one fixed-size host completion result."""

import numpy as np
import tyx as tx


def check_solver_failure(pivot):
    if pivot:
        raise RuntimeError(
            f"PhyCore Cholesky factorization failed at principal minor {pivot}; candidate not published"
        )


def capacity_failure(peaks, contact_limit, row_limit):
    counters = (("nacon", "naconmax", contact_limit), ("ncollision", "naconmax", contact_limit),
                ("nefc", "njmax", row_limit))
    details = [f"{name} peak={value} > {option}={limit}"
               for value, (name, option, limit) in zip(peaks, counters, strict=True) if value > limit]
    reason = ", ".join(details) or "negative solver counter"
    return RuntimeError(f"PhyCore contact/constraint capacity exceeded; not published: {reason}")


def compile_joint_velocity_limits(compilation, scale, *, scalar):
    """Use the same FP32 authored limits for host checks and device checks."""
    if scale is None:
        return None
    if not scalar or type(scale) not in (float, int):
        raise ValueError("joint_velocity_limit_scale requires an autonomous scalar model and a number")
    limits = np.asarray([row[2] for row in compilation.limits], dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        thresholds = limits * np.float32(scale)
    if not np.isfinite(thresholds).all() or np.any(thresholds <= 0) or scale <= 0 or np.any(limits <= 0):
        raise ValueError("joint_velocity_limit_scale requires finite positive URDF velocity limits")
    return thresholds


@tx.kernel(gradient="unsupported")
def _finite(values: tx.Array[tx.f32], flags: tx.Array[tx.i32], bit: tx.i32):
    for i in tx.range(values.shape[0]):
        if not tx.isfinite(values[i]):
            tx.atomic_or(flags[0], bit)


@tx.kernel(gradient="unsupported")
def _capacity(values: tx.Array[tx.i32], flags: tx.Array[tx.i32], limit: tx.i32, slot: tx.i32):
    for i in tx.range(values.shape[0]):
        if values[i] < 0 or values[i] > limit:
            tx.atomic_or(flags[0], 1)
            tx.atomic_max(flags[slot], values[i])


@tx.kernel(gradient="unsupported")
def _integration_finite(q: tx.Array[tx.f32], v: tx.Array[tx.f32], a: tx.Array[tx.f32],
                        time: tx.Array[tx.f32], ctrl: tx.Array[tx.f32], effort: tx.Array[tx.f32],
                        act: tx.Array[tx.f32], flags: tx.Array[tx.i32], size: tx.i32):
    for i in tx.range(size):
        bits = 0
        if i < q.shape[0]:
            if not tx.isfinite(q[i]):
                bits = bits | 2
        if i < v.shape[0]:
            if not tx.isfinite(v[i]):
                bits = bits | 4
        if i < a.shape[0]:
            if not tx.isfinite(a[i]):
                bits = bits | 8
        if i < time.shape[0]:
            if not tx.isfinite(time[i]):
                bits = bits | 16
        if i < ctrl.shape[0]:
            if not tx.isfinite(ctrl[i]):
                bits = bits | 32
        if i < effort.shape[0]:
            if not tx.isfinite(effort[i]):
                bits = bits | 64
        if i < act.shape[0]:
            if not tx.isfinite(act[i]):
                bits = bits | 16777216
        if bits != 0:
            tx.atomic_or(flags[0], bits)


@tx.kernel(gradient="unsupported")
def _joint_velocity_limit(velocity: tx.Array[tx.f32], limits: tx.Array[tx.f32],
                          flags: tx.Array[tx.i32], dof_start: tx.i32, dof_count: tx.i32):
    for i in tx.range(velocity.shape[0] // dof_count * limits.shape[0]):
        joint = i % limits.shape[0]
        world = i // limits.shape[0]
        if tx.abs(velocity[world * dof_count + dof_start + joint]) > limits[joint]:
            tx.atomic_or(flags[0], 8388608)


@tx.kernel(gradient="unsupported")
def _pack_frame(flags: tx.Array[tx.i32], clock: tx.Array[tx.i32], q: tx.Array[tx.i32],
                v: tx.Array[tx.i32], output: tx.Array[tx.i32], count: tx.i32):
    # Copy FP32 bit patterns without casting. This must follow every writer
    # of the validation flags on the canonical stream, including observations.
    for i in tx.range(count):
        if i < flags.shape[0]:
            output[i] = flags[i]
        if i < clock.shape[0]:
            output[flags.shape[0] + i] = clock[i]
        if i < q.shape[0]:
            output[flags.shape[0] + clock.shape[0] + i] = q[i]
        if i < v.shape[0]:
            output[flags.shape[0] + clock.shape[0] + q.shape[0] + i] = v[i]


class SynchronousFrame:
    """One stream-ordered completion for validation and host coordinates."""

    def __init__(self, banks, flags, device):
        self.plans = []
        for bank in banks:
            fields = (flags, *(a.view(tx.i32).flatten() for a in (bank.time, bank.qpos, bank.qvel)))
            if not self.plans:
                offsets = np.cumsum([a.size for a in fields])
                self.buffer = tx.zeros(int(offsets[-1]), tx.i32, device=device)
                self.host = np.empty(self.buffer.size, dtype=np.int32)
                self.flags, clock, q, v = np.split(self.host, offsets[:-1])
                self.clock = clock.view(np.float32)
                self.coordinates = (q.view(np.float32).reshape(bank.qpos.shape),
                                    v.view(np.float32).reshape(bank.qvel.shape))
            self.plans.append(_pack_frame.prepare_cuda(*fields, self.buffer, max(a.size for a in fields)))


class PreparedValidation:
    """Borrow fixed bank views; no per-world dispatch or full-state host readback."""

    finite_fields = ("qpos", "qvel", "qacc", "time", "ctrl", "qfrc_applied")
    activation_bit = 1 << 24

    def __init__(self, banks, device, extra_banks=None, solver_failures=None):
        self.capacity_limits = (banks[0].naconmax, banks[0].njmax)
        self.solver_failures = solver_failures or (None,) * len(banks)
        self.flags = tx.zeros(5, tx.i32, device=device)
        self.host = np.zeros(5, dtype=np.int32)
        self.checks = []
        self.joint_velocity_plans = ()
        self.readbacks = 0
        self.frame = None
        self.frame_readbacks = 0
        self.frame_bytes = 0
        self.extra_plans = [(), ()]
        for index, bank in enumerate(banks):
            finite = tuple(getattr(bank, name).view(tx.f32).flatten()
                           for name in (*self.finite_fields, "act"))
            capacity = tuple(
                (getattr(bank, name).view(tx.i32).flatten(), limit)
                for name, limit in (
                    ("nacon", bank.naconmax),
                    ("ncollision", bank.naconmax),
                    ("nefc", bank.njmax),
                )
            )
            checks = [_integration_finite.prepare_cuda(*finite, self.flags, max(a.size for a in finite))]
            checks.extend(_capacity.prepare_cuda(array, self.flags, limit, slot)
                          for slot, (array, limit) in enumerate(capacity, start=1))
            failure = self.solver_failures[index]
            if failure is not None:
                checks.append(_capacity.prepare_cuda(failure, self.flags, 0, 4))
            self.checks.append(checks)
        if extra_banks is not None:
            names = tuple(extra_banks[0])
            self.extra_plans = [
                tuple(
                    (name, bank[name].flatten(), 1 << (i + 1 + len(self.finite_fields)))
                    for i, name in enumerate(names)
                )
                for bank in extra_banks
            ]
            self.finite_fields = (*self.finite_fields, *names)
        self.extra_checks = [tuple(_finite.prepare_cuda(array, self.flags, bit)
                                   for _, array, bit in extra) for extra in self.extra_plans]

    def prepare_joint_velocity_limits(self, banks, offset, limits, device, stream):
        thresholds = tx.Array(limits, device=device)
        self.joint_velocity_plans = tuple(
            _joint_velocity_limit.prepare_cuda(
                bank.qvel.view(tx.f32).flatten(), thresholds, self.flags, offset, bank.qvel.shape[1]
            )
            for bank in banks
        )

    def enqueue_joint_velocity(self, index, stream):
        if self.joint_velocity_plans:
            self.joint_velocity_plans[index].launch(stream=stream)

    def prepare(self, stream):
        # The runtime owns this object before launches can fail in flight.
        self.clear(stream)
        self.enqueue(0, stream)
        self.read(stream)
        self.readbacks = 0

    def clear(self, stream):
        self.flags.zero_(stream=stream)

    def enqueue(self, index, stream, *, include_extra=True):
        for check in self.checks[index]:
            check.launch(stream=stream)
        if include_extra:
            self.enqueue_extra(index, stream)

    def enqueue_extra(self, index, stream):
        for check in self.extra_checks[index]:
            check.launch(stream=stream)

    def read(self, stream, *, frame=None):
        # TYX fills this persistent caller buffer and waits only for this stream.
        if frame is not None:
            frame.buffer.copy_to_host(frame.host, stream=stream)
            self.host[:] = frame.flags
            self.frame_readbacks += 1
            self.frame_bytes += frame.host.nbytes - self.host.nbytes
        else:
            self.flags.copy_to_host(self.host, stream=stream)
        self.readbacks += 1
        check_solver_failure(int(self.host[4]))
        bits = int(self.host[0])
        if bits & 8388608:
            raise RuntimeError("joint velocity limit exceeded; PhyCore candidate not published")
        if bits & 4194304:
            raise RuntimeError("non-finite PhyCore current-forward observation; not published")
        if bits & 1:
            raise capacity_failure(self.host[1:4], *self.capacity_limits)
        if bits & 65536:
            raise RuntimeError("invalid PhyCore contact indices/dimension; not published")
        if bits & 131072:
            raise RuntimeError("non-finite PhyCore contact measurement; not published")
        if bits & 262144:
            raise RuntimeError(
                "PhyCore mixed contact observation capacity exceeded; not published"
            )
        if bits & 1048576:
            raise RuntimeError('non-finite PhyCore body measurement; not published')
        input_bits = 2097152 | 524288
        if bits & input_bits:
            from .phycore_runtime import PhyCoreInputError
            error = PhyCoreInputError if not bits & ~input_bits else RuntimeError
            labels = []
            if bits & 524288:
                labels.append('invalid PhyCore free-body input or converted coordinates')
            if bits & 2097152:
                labels.append('non-finite derived PhyCore scalar control')
            raise error('; '.join(labels) + '; not published')
        names = [name for i, name in enumerate(self.finite_fields) if bits & (1 << (i + 1))]
        if bits & self.activation_bit:
            names.append("act")
        if names:
            raise RuntimeError(f"non-finite PhyCore {', '.join(names)}; not published")
