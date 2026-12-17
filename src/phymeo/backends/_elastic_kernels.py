"""CPU LLVM and CUDA execute the same colored element sweeps."""

import tyx as tx


@tx.func
def _point(x: tx.ndarray(tx.f32, 2), i: tx.i32) -> tx.vec3f:
    return tx.vec3f(x[i, 0], x[i, 1], x[i, 2])


@tx.func
def _gradient(rows: tx.ndarray(tx.f32, 2), j: tx.i32, k: tx.i32,
              u: tx.vec3f, v: tx.vec3f, t: tx.vec3f) -> tx.vec3f:
    # Each row is a quadratic strain or a linear bending component.
    a = rows[k, j]
    b = rows[k+1, j]
    c = rows[k+2, j]
    g = u * a + v * b + t * c
    if rows[11, j] != 0.0:
        g = tx.vec3f(a, b, c)
    return g


@tx.func
def _strain(rows: tx.ndarray(tx.f32, 2), j: tx.i32, u: tx.vec3f, v: tx.vec3f, t: tx.vec3f,
            a: tx.vec3f, b: tx.vec3f, c: tx.vec3f) -> tx.f32:
    value = tx.dot(u, a) + tx.dot(v, b) + tx.dot(t, c)
    if rows[11, j] == 0.0:
        value = 0.5 * value - rows[9, j]
    return value


@tx.kernel
def project_elements(count: tx.i32, start: tx.i32, order: tx.ndarray(tx.i32, 1),
                     ids: tx.ndarray(tx.i32, 2), blocks: tx.ndarray(tx.i32, 1),
                     rows: tx.ndarray(tx.f32, 2), row_ids: tx.ndarray(tx.i32, 1), w: tx.ndarray(tx.f32, 1),
                     x: tx.ndarray(tx.f32, 2), lam: tx.ndarray(tx.f32, 1),
                     frozen: tx.ndarray(tx.i32, 1), stride: tx.i32):
    for item in tx.range(count):
        cell = order[start + item]
        a = ids[cell, 0]
        b = ids[cell, 1]
        c = ids[cell, 2]
        d = ids[cell, 3]
        stop = blocks[cell + 1]
        if frozen[a // stride] != 0:
            stop = blocks[cell]
        # Cells of a color have disjoint vertex sets. Project all strain rows
        # in order locally, then publish the four updated points only once.
        pa = _point(x, a)
        pb = _point(x, b)
        pc = _point(x, c)
        pd = _point(x, d)
        for row in range(blocks[cell], stop):
            j = row_ids[row]
            u = pb - pa
            v = pc - pa
            t = pd - pa
            g1 = _gradient(rows, j, 0, u, v, t)
            g2 = _gradient(rows, j, 3, u, v, t)
            g3 = _gradient(rows, j, 6, u, v, t)
            g0 = (g1 + g2 + g3) * -1.0
            strain = _strain(rows, j, u, v, t, g1, g2, g3)
            alpha = rows[10, j]
            denom = alpha + w[a] * tx.dot(g0, g0) + w[b] * tx.dot(g1, g1)
            denom += w[c] * tx.dot(g2, g2) + w[d] * tx.dot(g3, g3)
            dl = -(strain + alpha * lam[j]) / denom
            lam[j] += dl
            pa = pa + g0 * (dl * w[a])
            pb = pb + g1 * (dl * w[b])
            pc = pc + g2 * (dl * w[c])
            if a != d:
                pd = pd + g3 * (dl * w[d])
            else:
                pd = pa
        for axis in tx.static_range(3):
            x[a, axis] = pa[axis]
            x[b, axis] = pb[axis]
            x[c, axis] = pc[axis]
            if a != d:
                x[d, axis] = pd[axis]
