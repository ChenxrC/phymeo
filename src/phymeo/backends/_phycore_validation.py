"""Prepared device validation with one fixed-size host completion result."""

import numpy as np
import tyx as tx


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
def _capacity(values: tx.Array[tx.i32], flags: tx.Array[tx.i32], limit: tx.i32):
    for i in tx.range(values.shape[0]):
        if values[i] < 0 or values[i] > limit:
            tx.atomic_or(flags[0], 1)


@tx.kernel(gradient="unsupported")
def _joint_velocity_limit(velocity: tx.Array[tx.f32], limits: tx.Array[tx.f32],
                          flags: tx.Array[tx.i32], dof_start: tx.i32, dof_count: tx.i32):
    for i in tx.range(velocity.shape[0] // dof_count * limits.shape[0]):
        joint = i % limits.shape[0]
        world = i // limits.shape[0]
        if tx.abs(velocity[world * dof_count + dof_start + joint]) > limits[joint]:
            tx.atomic_or(flags[0], 8388608)


class PreparedValidation:
    """Borrow fixed bank views; no per-world dispatch or full-state host readback."""

    finite_fields = ("qpos", "qvel", "qacc", "time", "ctrl", "qfrc_applied")
    activation_bit = 1 << 24

    def __init__(self, banks, device, extra_banks=None):
        self.flags = tx.zeros(1, tx.i32, device=device)
        self.host = np.zeros(1, dtype=np.int32)
        self.plans = []
        self.joint_velocity_plans = ()
        self.readbacks = 0
        self.extra_plans = [(), ()]
        for bank in banks:
            finite = tuple(
                (name, getattr(bank, name).view(tx.f32).flatten(), 1 << (i + 1))
                for i, name in enumerate(self.finite_fields)
                if getattr(bank, name).size
            )
            if bank.act.size:
                finite += (("act", bank.act.view(tx.f32).flatten(), self.activation_bit),)
            capacity = tuple(
                (getattr(bank, name).view(tx.i32).flatten(), limit)
                for name, limit in (
                    ("nacon", bank.naconmax),
                    ("ncollision", bank.naconmax),
                    ("nefc", bank.njmax),
                )
            )
            self.plans.append((finite, capacity))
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
        finite, capacity = self.plans[index]
        for _, array, bit in finite:
            _finite(array, self.flags, bit, mode="cuda", stream=stream)
        for array, limit in capacity:
            _capacity(array, self.flags, limit, mode="cuda", stream=stream)
        if include_extra:
            self.enqueue_extra(index, stream)

    def enqueue_extra(self, index, stream):
        for _, array, bit in self.extra_plans[index]:
            _finite(array, self.flags, bit, mode="cuda", stream=stream)

    def read(self, stream):
        # TYX fills this persistent caller buffer and waits only for this stream.
        self.flags.copy_to_host(self.host, stream=stream)
        self.readbacks += 1
        bits = int(self.host[0])
        if bits & 8388608:
            raise RuntimeError("joint velocity limit exceeded; PhyCore candidate not published")
        if bits & 4194304:
            raise RuntimeError("non-finite PhyCore current-forward observation; not published")
        if bits & 1:
            raise RuntimeError("PhyCore contact/constraint capacity exceeded; not published")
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
