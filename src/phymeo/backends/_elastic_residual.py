"""TYX FP64 acceptance checks, independent of the FP32 projection coefficients.

Negative entries flag inverted tetrahedra (-1), collapsed triangles (-2) or
non-finite values (-3). A failure survives all subsequent positive reductions.
"""

import tyx as tx


@tx.func
def _point(x: tx.ndarray(tx.f32, 2), i: tx.i32) -> tx.vec3d:
    return tx.vec3d(tx.f64(x[i, 0]), tx.f64(x[i, 1]), tx.f64(x[i, 2]))


@tx.func
def _grad(q: tx.ndarray(tx.f64, 2), r: tx.i32, k: tx.i32,
          u: tx.vec3d, v: tx.vec3d, w: tx.vec3d) -> tx.vec3d:
    a = q[k, r]
    b = q[k+1, r]
    c = q[k+2, r]
    g = u*a + v*b + w*c
    if q[11, r] != tx.f64(0):
        g = tx.vec3d(a, b, c)
    return g


@tx.kernel(gradient="unsupported")
def cell_errors(n: tx.i32, ids: tx.ndarray(tx.i32, 2), blocks: tx.ndarray(tx.i32, 1),
                q: tx.ndarray(tx.f64, 2), row_ids: tx.ndarray(tx.i32, 1), x: tx.ndarray(tx.f32, 2), vbd: tx.i32,
                lam: tx.ndarray(tx.f32, 1), forces: tx.ndarray(tx.f64, 2),
                errors: tx.ndarray(tx.f64, 1)):
    for i in tx.range(n):
        p = _point(x, ids[i, 0])
        u = _point(x, ids[i, 1]) - p
        v = _point(x, ids[i, 2]) - p
        w = _point(x, ids[i, 3]) - p
        maximum = tx.f64(0)
        zero = tx.vec3d(tx.f64(0), tx.f64(0), tx.f64(0))
        a = zero
        b = zero
        c = zero
        for row in range(blocks[i], blocks[i+1]):
            r = row_ids[row]
            g = _grad(q, r, 0, u, v, w)
            h = _grad(q, r, 3, u, v, w)
            k = _grad(q, r, 6, u, v, w)
            strain = tx.dot(u, g) + tx.dot(v, h) + tx.dot(w, k)
            if q[11, r] == tx.f64(0):
                strain = strain*tx.f64(.5) - q[9, r]
            if vbd != 0:
                s = strain*q[10, r]
                a = a + g*s
                b = b + h*s
                c = c + k*s
            else:
                error = strain + q[10, r]*tx.f64(lam[r])
                if error < tx.f64(0):
                    error = -error
                if maximum >= tx.f64(0) and error > maximum:
                    maximum = error
                if error != error:
                    maximum = tx.f64(-3)
        if vbd != 0:
            for j in tx.static_range(3):
                forces[i, j] = -(a[j] + b[j] + c[j])
                forces[i, j+3] = a[j]
                forces[i, j+6] = b[j]
                forces[i, j+9] = c[j]
        if q[11, row_ids[blocks[i]]] == tx.f64(0):
            normal = tx.cross(u, v)
            if ids[i, 3] != ids[i, 0]:
                if tx.dot(normal, w) <= tx.f64(0):
                    maximum = tx.f64(-1)
            elif tx.dot(normal, normal) == tx.f64(0):
                maximum = tx.f64(-2)
        errors[i] = maximum


@tx.kernel(gradient="unsupported")
def vertex_errors(n: tx.i32, start: tx.i32, offsets: tx.ndarray(tx.i32, 1),
                  incident: tx.ndarray(tx.i32, 2), forces: tx.ndarray(tx.f64, 2),
                  scale: tx.ndarray(tx.f64, 1), x: tx.ndarray(tx.f32, 2),
                  target: tx.ndarray(tx.f32, 2), floor: tx.ndarray(tx.f32, 1),
                  has_floor: tx.i32, errors: tx.ndarray(tx.f64, 1)):
    for i in tx.range(n):
        # Fixed incidence order avoids device-dependent atomic sums.
        norm2 = tx.f64(0)
        for j in tx.static_range(3):
            f = tx.f64(0)
            for e in range(offsets[i], offsets[i+1]):
                f += forces[incident[e, 0], 3*incident[e, 1]+j]
            d = tx.f64(x[i, j]) - tx.f64(target[i, j]) + scale[i]*f
            if has_floor != 0 and j == 2:
                gap = tx.f64(x[i, 2] - floor[i])
                if gap < d:
                    d = gap
            norm2 += d*d
        error = tx.sqrt(norm2)
        if scale[i] == tx.f64(0):
            error = tx.f64(0)
        errors[start+i] = error


@tx.kernel(gradient="unsupported")
def summarize(width: tx.i32, n: tx.i32, errors: tx.ndarray(tx.f64, 1), x: tx.ndarray(tx.f32, 2),
              vertices: tx.i32, has_floor: tx.i32, height: tx.f32, radii: tx.ndarray(tx.f32, 1),
              out: tx.ndarray(tx.f64, 2)):
    for i in tx.range(width):
        worst = tx.f64(0)
        j = i
        while j < n:
            e = errors[j]
            if e != e:
                e = tx.f64(-3)
            if e < tx.f64(0) or (worst >= tx.f64(0) and e > worst):
                worst = e
            j += width
        penetration = 0.0
        k = i
        while k < vertices:
            for axis in tx.static_range(3):
                if not tx.isfinite(x[k, axis]):
                    worst = tx.f64(-3)
            if has_floor != 0:
                depth = -(x[k, 2] - height - radii[k])
                if depth > penetration:
                    penetration = depth
            k += width
        out[i, 0] = worst
        out[i, 1] = tx.f64(penetration)


@tx.kernel(gradient="unsupported")
def reduce_stripes(width: tx.i32, n: tx.i32, partial: tx.ndarray(tx.f64, 2),
                   out: tx.ndarray(tx.f64, 2)):
    for i in tx.range(width):
        worst = tx.f64(0)
        depth = tx.f64(0)
        j = i
        while j < n:
            value = partial[j, 0]
            if value < tx.f64(0) or (worst >= tx.f64(0) and value > worst):
                worst = value
            if partial[j, 1] > depth:
                depth = partial[j, 1]
            j += width
        out[i, 0] = worst
        out[i, 1] = depth


@tx.kernel(gradient="unsupported")
def world_errors(worlds: tx.i32, stride: tx.i32, cells: tx.i32, count: tx.i32, vbd: tx.i32,
                 errors: tx.ndarray(tx.f64, 1), x: tx.ndarray(tx.f32, 2),
                 tolerance: tx.ndarray(tx.f64, 1), frozen: tx.ndarray(tx.i32, 1),
                 out: tx.ndarray(tx.f64, 2)):
    # The packed path contains no inter-world constraints or ground. Freeze the
    # first accepted iterate, even if another world needs more iterations.
    for i in tx.range(worlds):
        worst = tx.f64(0)
        for j in range(cells + vbd*stride):
            idx = i*cells+j
            if j >= cells:
                idx = count+i*stride+j-cells
            e = errors[idx]
            if e != e:
                e = tx.f64(-3)
            if e < tx.f64(0) or (worst >= tx.f64(0) and e > worst):
                worst = e
        for k in range(i*stride, (i+1)*stride):
            for axis in tx.static_range(3):
                if not tx.isfinite(x[k, axis]):
                    worst = tx.f64(-3)
        if worst >= tx.f64(0) and worst <= tolerance[0]:
            frozen[i] = 1
        out[i, 0] = worst
        out[i, 1] = tx.f64(0)
