"""Device transaction plumbing, not MuJoCo physics. Uses public TYX kernels."""

import tyx as tx


@tx.struct
class FloatField:
    live: tx.Array[tx.f32]
    safe: tx.Array[tx.f32]
    work: tx.Array[tx.f32]
    input_error: tx.i32


@tx.kernel(gradient="unsupported")
def check_fields(fields: tx.Array[FloatField], count: tx.i32, width: tx.i32,
                 candidate: tx.bool1, status: tx.Array[tx.i32]):
    for i in tx.range(count * width):
        field = fields[i // width]
        j = i % width
        if j < field.live.shape[0]:
            if candidate:
                if not tx.isfinite(field.work[j]):
                    tx.atomic_max(status[0], 4)
            elif not tx.isfinite(field.live[j]):
                tx.atomic_max(status[0], field.input_error)


@tx.kernel(gradient="unsupported")
def prepare_fields(fields: tx.Array[FloatField], width: tx.i32, status: tx.Array[tx.i32]):
    for i in tx.range(fields.shape[0] * width):
        field = fields[i // width]
        j = i % width
        if j < field.live.shape[0]:
            if status[0] == 0:
                field.work[j] = field.live[j]
            else:
                field.work[j] = field.safe[j]


@tx.kernel(gradient="unsupported")
def commit_fields(fields: tx.Array[FloatField], count: tx.i32, width: tx.i32, status: tx.Array[tx.i32]):
    for i in tx.range(count * width):
        field = fields[i // width]
        j = i % width
        if status[0] == 0 and j < field.live.shape[0]:
            field.live[j] = field.work[j]


@tx.kernel(gradient="unsupported")
def reset_status(status: tx.ndarray(tx.i32, 1)):
    for i in tx.range(4):
        status[i] = 0


@tx.kernel(gradient="unsupported")
def check_finite(values: tx.ndarray(tx.f32, 1), status: tx.ndarray(tx.i32, 1), code: tx.i32):
    for i in tx.range(values.shape[0]):
        if not tx.isfinite(values[i]):
            tx.atomic_max(status[0], code)


@tx.kernel(gradient="unsupported")
def check_quaternions(
    values: tx.ndarray(tx.f32, 2), starts: tx.ndarray(tx.i32, 1),
    status: tx.ndarray(tx.i32, 1), code: tx.i32,
):
    for world in tx.range(values.shape[0]):
        for j in range(starts.shape[0]):
            offset = starts[j]
            norm2 = 0.0
            for k in range(4):
                norm2 += values[world, offset + k] * values[world, offset + k]
            if not tx.isfinite(norm2) or tx.abs(tx.sqrt(norm2) - 1.0) > 0.00001:
                tx.atomic_max(status[0], code)


@tx.kernel(gradient="unsupported")
def prepare_float(
    source: tx.ndarray(tx.f32, 1), safe: tx.ndarray(tx.f32, 1),
    target: tx.ndarray(tx.f32, 1), status: tx.ndarray(tx.i32, 1),
):
    for i in tx.range(source.shape[0]):
        if status[0] == 0:
            target[i] = source[i]
        else:
            # Invalid caller data never enters native physics kernels. This
            # safe trial is discarded by the GPU gate; public state is untouched.
            target[i] = safe[i]


@tx.kernel(gradient="unsupported")
def prepare_bool(
    source: tx.ndarray(tx.bool1, 1), safe: tx.ndarray(tx.bool1, 1),
    target: tx.ndarray(tx.bool1, 1), status: tx.ndarray(tx.i32, 1),
):
    for i in tx.range(source.shape[0]):
        if status[0] == 0:
            target[i] = source[i]
        else:
            target[i] = safe[i]


@tx.kernel(gradient="unsupported")
def check_output(
    before_time: tx.ndarray(tx.f32, 1), after_time: tx.ndarray(tx.f32, 1), dt: tx.f32,
    contacts: tx.ndarray(tx.i32, 1), constraints: tx.ndarray(tx.i32, 1),
    iterations: tx.ndarray(tx.i32, 1), contact_capacity: tx.i32, constraint_capacity: tx.i32,
    status: tx.ndarray(tx.i32, 1),
):
    for world in tx.range(before_time.shape[0]):
        if status[0] == 0 and after_time[world] != before_time[world] + dt:
            tx.atomic_max(status[0], 6)
        if contacts[0] >= contact_capacity or constraints[world] >= constraint_capacity:
            tx.atomic_max(status[0], 5)
        tx.atomic_max(status[1], iterations[world])
        tx.atomic_max(status[2], contacts[0])
        tx.atomic_max(status[3], constraints[world])


@tx.kernel(gradient="unsupported")
def commit_float(
    candidate: tx.ndarray(tx.f32, 1), state: tx.ndarray(tx.f32, 1),
    status: tx.ndarray(tx.i32, 1),
):
    for i in tx.range(state.shape[0]):
        if status[0] == 0:
            state[i] = candidate[i]


@tx.kernel(gradient="unsupported")
def count_outcome(status: tx.ndarray(tx.i32, 1), counts: tx.ndarray(tx.i64, 1)):
    for i in tx.range(1):
        counts[0] += 1
        if status[0] == 0:
            counts[1] += 1
        else:
            counts[2] += 1
            if counts[3] == 0:
                counts[3] = status[0]


@tx.kernel(gradient="unsupported")
def restore_masked_float(source: tx.ndarray(tx.f32, 1), target: tx.ndarray(tx.f32, 1),
                         mask: tx.ndarray(tx.bool1, 1), width: tx.i32):
    for i in tx.range(target.shape[0]):
        if mask[i // width]:
            target[i] = source[i]


@tx.kernel(gradient="unsupported")
def restore_masked_bool(source: tx.ndarray(tx.bool1, 1), target: tx.ndarray(tx.bool1, 1),
                        mask: tx.ndarray(tx.bool1, 1), width: tx.i32):
    for i in tx.range(target.shape[0]):
        if mask[i // width]:
            target[i] = source[i]


@tx.kernel(gradient="unsupported")
def check_capacity(contacts: tx.ndarray(tx.i32, 1), constraints: tx.ndarray(tx.i32, 1),
                   contact_capacity: tx.i32, constraint_capacity: tx.i32,
                   status: tx.ndarray(tx.i32, 1)):
    for world in tx.range(constraints.shape[0]):
        if contacts[0] >= contact_capacity or constraints[world] >= constraint_capacity:
            tx.atomic_max(status[0], 5)
