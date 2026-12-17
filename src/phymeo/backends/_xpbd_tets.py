"""Uniform tetrahedra: one lane per cell, coefficients indexed by rest shape."""

import numpy as np
import tyx as tx

from ._elastic_kernels import _point
from ._elastic_residual import _grad
from ._elastic_residual import _point as _point64

# The small final colors need more independent blocks than the default
# launch shape provides. Each thread projects its own element sequentially.
_BLOCK = 64
_SCHEDULE = tx.GpuSchedule(block_dim=_BLOCK, serial_loop_unroll_count=1)


def prepare_tetrahedra(work, mesh, rows):
    n = len(mesh.ids)
    arity = len(rows) // n
    # Order cells by color. Coefficients may be shared, multipliers never are.
    ids = work.buffer(np.ascontiguousarray(mesh.ids[mesh.order]))
    table = rows.reshape(n, arity, 12)[mesh.order]
    # Compare whole FP64 records including compliance, with no rounding.
    keys = table.reshape(n, -1).view(np.dtype((np.void, table.strides[0]))).reshape(-1)
    _, first, template = np.unique(keys, return_index=True, return_inverse=True)
    if len(first) <= n // 2:
        table = table[first]
    else:
        template = np.arange(n)
    indices = work.buffer(template.astype(np.int32))
    # The projection only needs the upper triangle of the symmetric strain
    # matrix. Keep the independent validator in the general FP64 layout.
    coeff = table[:, :, [0, 1, 2, 4, 5, 8, 9, 10]].reshape(len(table), -1)
    with np.errstate(over="ignore"):
        packed = np.ascontiguousarray(coeff.T, np.float32)
    if not np.isfinite(packed).all() or np.any(packed[7::8] <= 0):
        raise FloatingPointError("scaled elastic compliance outside FP32 range")
    lam = work.buffer(np.zeros(arity*n, np.float32))
    data = work.buffer(packed)
    check = work.buffer(np.ascontiguousarray(table.transpose(2, 1, 0)).reshape(12, -1))
    progress = work.buffer(np.zeros(2, np.int32))
    args = (n, arity, ids, indices, data, work.weights, work.position, lam, progress)
    calls = [(int(end-start), int(start), *args) for start, end in zip(mesh.offsets[:-1], mesh.offsets[1:])]
    sweep = work.bind(project_tets, calls, specialize=("arity",), block_size=_BLOCK)

    def reset(_prediction, stream=None):
        work.zero(lam, stream)
        work.zero(progress, stream)

    output = work.buffer(np.empty(n, np.float64))
    inputs = (n, arity, ids, indices, check, work.position, lam, progress, output)
    check_cells = work.bind(tet_errors, [inputs], specialize=("arity",), block_size=_BLOCK)
    if n >= 8192 and work.iterations < 2**31:
        count = min(n // 16, 2048)
        tolerance = work.buffer(np.array([work.tolerance], np.float64))
        probe = work.bind(probe_errors, [(count, *inputs, int(work.iterations), tolerance)])

        def evaluate(stream=None):
            probe(stream)
            check_cells(stream)
    else:
        evaluate = check_cells

    return reset, sweep, work.bind_summary(output, evaluate)


@tx.kernel(gradient="unsupported", schedule=_SCHEDULE)
def project_tets(count: tx.i32, start: tx.i32, n: tx.i32, arity: tx.i32,
                 ids: tx.ndarray(tx.i32, 2), template: tx.ndarray(tx.i32, 1),
                 q: tx.ndarray(tx.f32, 2), weights: tx.ndarray(tx.f32, 1),
                 x: tx.ndarray(tx.f32, 2), lam: tx.ndarray(tx.f32, 1), progress: tx.ndarray(tx.i32, 1)):
    for lane in tx.range(count):
        i = start + lane
        # Only the first color has this lane. The probe reads this counter
        # after all colors have completed on the same stream.
        if i == 0:
            progress[0] += 1
            progress[1] = 0
        a = ids[i, 0]
        b = ids[i, 1]
        c = ids[i, 2]
        d = ids[i, 3]
        key = template[i]
        pa = _point(x, a)
        pb = _point(x, b)
        pc = _point(x, c)
        pd = _point(x, d)
        wa = weights[a]
        wb = weights[b]
        wc = weights[c]
        wd = weights[d]
        for row in range(arity):
            j = row*n+i
            k = row*8
            u = pb - pa
            v = pc - pa
            t = pd - pa
            g1 = u*q[k, key] + v*q[k+1, key] + t*q[k+2, key]
            g2 = u*q[k+1, key] + v*q[k+3, key] + t*q[k+4, key]
            g3 = u*q[k+2, key] + v*q[k+4, key] + t*q[k+5, key]
            g0 = (g1 + g2 + g3) * -1.0
            strain = 0.5 * (tx.dot(u, g1) + tx.dot(v, g2) + tx.dot(t, g3)) - q[k+6, key]
            alpha = q[k+7, key]
            denom = alpha + wa * tx.dot(g0, g0) + wb * tx.dot(g1, g1)
            denom += wc * tx.dot(g2, g2) + wd * tx.dot(g3, g3)
            dl = -(strain + alpha * lam[j]) / denom
            lam[j] += dl
            pa = pa + g0 * (dl * wa)
            pb = pb + g1 * (dl * wb)
            pc = pc + g2 * (dl * wc)
            pd = pd + g3 * (dl * wd)
        for axis in tx.static_range(3):
            x[a, axis] = pa[axis]
            x[b, axis] = pb[axis]
            x[c, axis] = pc[axis]
            x[d, axis] = pd[axis]


@tx.func
def _error(i: tx.i32, n: tx.i32, arity: tx.i32, key: tx.i32, q: tx.ndarray(tx.f64, 2),
           lam: tx.ndarray(tx.f32, 1), u: tx.vec3d, v: tx.vec3d, t: tx.vec3d) -> tx.f64:
    worst = tx.f64(0)
    for row in range(arity):
        j = row*(q.shape[1] // arity) + key
        g1 = _grad(q, j, 0, u, v, t)
        g2 = _grad(q, j, 3, u, v, t)
        g3 = _grad(q, j, 6, u, v, t)
        strain = tx.dot(u, g1) + tx.dot(v, g2) + tx.dot(t, g3)
        if q[11, j] == tx.f64(0):
            strain = strain*tx.f64(.5) - q[9, j]
        error = strain + q[10, j]*tx.f64(lam[row*n+i])
        if error < tx.f64(0):
            error = -error
        if worst >= tx.f64(0) and error > worst:
            worst = error
        if error != error:
            worst = tx.f64(-3)
    return worst


@tx.kernel(gradient="unsupported", schedule=_SCHEDULE)
def probe_errors(count: tx.i32, n: tx.i32, arity: tx.i32, ids: tx.ndarray(tx.i32, 2),
                 template: tx.ndarray(tx.i32, 1), q: tx.ndarray(tx.f64, 2), x: tx.ndarray(tx.f32, 2),
                 lam: tx.ndarray(tx.f32, 1), progress: tx.ndarray(tx.i32, 1), errors: tx.ndarray(tx.f64, 1),
                 limit: tx.i32, tolerance: tx.ndarray(tx.f64, 1)):
    # A single violation proves that another iteration is required. Never
    # certify convergence or report the last iteration from this prefix.
    for i in tx.range(count):
        if progress[0] < limit:
            p = _point64(x, ids[i, 0])
            u = _point64(x, ids[i, 1]) - p
            v = _point64(x, ids[i, 2]) - p
            t = _point64(x, ids[i, 3]) - p
            e = _error(i, n, arity, template[i], q, lam, u, v, t)
            if e > tolerance[0]:
                tx.atomic_max(progress[1], i + 1)
            errors[i] = e


@tx.kernel(gradient="unsupported", schedule=_SCHEDULE)
def tet_errors(n: tx.i32, arity: tx.i32, ids: tx.ndarray(tx.i32, 2), template: tx.ndarray(tx.i32, 1),
               q: tx.ndarray(tx.f64, 2), x: tx.ndarray(tx.f32, 2), lam: tx.ndarray(tx.f32, 1),
               progress: tx.ndarray(tx.i32, 1), errors: tx.ndarray(tx.f64, 1)):
    for i in tx.range(n):
        p = _point64(x, ids[i, 0])
        u = _point64(x, ids[i, 1]) - p
        v = _point64(x, ids[i, 2]) - p
        t = _point64(x, ids[i, 3]) - p
        worst = tx.f64(0)
        if progress[1] == 0:
            worst = _error(i, n, arity, template[i], q, lam, u, v, t)
        else:
            # Always check orientation and multiplier validity on ALL cells.
            # Finite FP32 positions, multipliers and FP32-representable
            # coefficients cannot overflow the FP64 strain evaluation.
            if progress[1] == i + 1:
                worst = errors[i]
            for row in range(arity):
                if not tx.isfinite(lam[row*n+i]):
                    worst = tx.f64(-3)
        if tx.dot(tx.cross(u, v), t) <= tx.f64(0):
            worst = tx.f64(-1)
        errors[i] = worst
