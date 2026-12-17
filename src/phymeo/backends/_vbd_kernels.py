"""Inertial vertex blocks for StVK membranes and solids."""

import tyx as tx

from ._elastic_kernels import _gradient, _point, _strain


@tx.kernel
def solve_color(count: tx.i32, start: tx.i32, order: tx.ndarray(tx.i32, 1),
                offsets: tx.ndarray(tx.i32, 1), incident: tx.ndarray(tx.i32, 2),
                ids: tx.ndarray(tx.i32, 2), blocks: tx.ndarray(tx.i32, 1),
                rows: tx.ndarray(tx.f32, 2), h2: tx.f32, weights: tx.ndarray(tx.f32, 1),
                target: tx.ndarray(tx.f32, 2), x: tx.ndarray(tx.f32, 2),
                has_floor: tx.i32, heights: tx.ndarray(tx.f32, 1), correction: tx.ndarray(tx.f32, 2),
                frozen: tx.ndarray(tx.i32, 1), stride: tx.i32):
    # Scale the local implicit Euler gradient and Hessian by h² / m.
    # All neighbors of this color remain stationary for this launch.
    for item in tx.range(count):
        i = order[start + item]
        if weights[i] > 0.0 and frozen[i // stride] == 0:
            rhs = _point(target, i) - _point(x, i)
            xx = 1.0
            yy = 1.0
            zz = 1.0
            xy = 0.0
            yz = 0.0
            xz = 0.0
            for e in range(offsets[i], offsets[i + 1]):
                cell = incident[e, 0]
                corner = incident[e, 1]
                p = _point(x, ids[cell, 0])
                u = _point(x, ids[cell, 1]) - p
                v = _point(x, ids[cell, 2]) - p
                t = _point(x, ids[cell, 3]) - p
                for j in range(blocks[cell], blocks[cell + 1]):
                    a = _gradient(rows, j, 0, u, v, t)
                    b = _gradient(rows, j, 3, u, v, t)
                    c = _gradient(rows, j, 6, u, v, t)
                    strain = _strain(rows, j, u, v, t, a, b, c)
                    g = (a + b + c) * -1.0
                    curvature = rows[0, j] + rows[4, j] + rows[8, j] + 2.0 * (rows[1, j] + rows[2, j] + rows[5, j])
                    if corner == 1:
                        g = a
                        curvature = rows[0, j]
                    elif corner == 2:
                        g = b
                        curvature = rows[4, j]
                    elif corner == 3:
                        g = c
                        curvature = rows[8, j]
                    if rows[11, j] != 0.0:
                        curvature = 0.0
                    k = h2 * weights[i] * rows[10, j]
                    rhs = rhs - g * (k * strain)
                    # Retain positive curvature and the full gradient outer product.
                    shift = tx.max(0.0, strain * curvature)
                    xx += k * (g[0] * g[0] + shift)
                    yy += k * (g[1] * g[1] + shift)
                    zz += k * (g[2] * g[2] + shift)
                    xy += k * g[0] * g[1]
                    yz += k * g[1] * g[2]
                    xz += k * g[0] * g[2]
            # Solve the symmetric 3x3 block with LDL^T.
            l10 = xy / xx
            l20 = xz / xx
            d1 = yy - l10 * xy
            l21 = (yz - l20 * xy) / d1
            d2 = zz - l20 * xz - l21 * l21 * d1
            r1 = rhs[1] - l10 * rhs[0]
            dz = (rhs[2] - l20 * rhs[0] - l21 * r1) / d2
            # With an active lower bound, back-substitute the constrained
            # normal increment. The Schur complement gives h²/m times the
            # normal reaction for velocity reconstruction, once per step.
            z = x[i, 2] + dz
            if has_floor != 0:
                floor = heights[i]
                correction[i, 2] = 0.0
                if z < floor:
                    correction[i, 2] = (floor - z) * d2
                    dz = floor - x[i, 2]
                    z = floor
            dy = r1 / d1 - l21 * dz
            dx = rhs[0] / xx - l10 * dy - l20 * dz
            x[i, 0] += dx
            x[i, 1] += dy
            x[i, 2] = z
