"""Colored normal projection and accumulated Coulomb impulses on TYX."""

import tyx as tx

from ._elastic_kernels import _point


@tx.func(inline=True)
def _project_one(k: tx.i32, nodes: tx.ndarray(tx.i32, 2), row: tx.ndarray(tx.f32, 2),
                     inv: tx.ndarray(tx.f32, 1), values: tx.ndarray(tx.f32, 2),
                     dual: tx.ndarray(tx.f32, 2)):
    denom = 0.0
    normal = tx.vec3f(row[k, 4], row[k, 5], row[k, 6])
    origin = _point(values, nodes[k, 0])
    rel = tx.vec3f(0.0, 0.0, 0.0)
    for j in tx.static_range(4):
        i = nodes[k, j]
        coeff = row[k, j]
        denom += inv[i] * coeff * coeff
        rel = rel + coeff * (_point(values, i) - origin)
    if denom > 0.0:
        speed = tx.dot(normal, rel)
        dn = tx.max(-dual[k, 3], (row[k, 7] - speed) / denom)
        dual[k, 3] += dn
        old = _point(dual, k)
        trial = old - (rel - normal * speed) / denom
        length = tx.sqrt(tx.dot(trial, trial))
        scale = tx.min(1.0, row[k, 8] * dual[k, 3] / tx.max(1.e-30, length))
        tangent = trial * scale
        change = normal * dn + (tangent - old)
        for axis in tx.static_range(3):
            dual[k, axis] = tangent[axis]
        for j in tx.static_range(4):
            i = nodes[k, j]
            scalar = inv[i] * row[k, j]
            for axis in tx.static_range(3):
                values[i, axis] += scalar * change[axis]


@tx.kernel(gradient="unsupported")
def project_features(count: tx.i32, start: tx.i32, order: tx.ndarray(tx.i32, 1),
                     nodes: tx.ndarray(tx.i32, 2), row: tx.ndarray(tx.f32, 2),
                     inv: tx.ndarray(tx.f32, 1), values: tx.ndarray(tx.f32, 2),
                     dual: tx.ndarray(tx.f32, 2)):
    for item in tx.range(count):
        _project_one(order[start + item], nodes, row, inv, values, dual)


@tx.kernel(gradient="unsupported", schedule=tx.GpuSchedule(block_dim=128, grid_stride=False))
def project_colors(rounds: tx.i32, colors: tx.i32, offsets: tx.ndarray(tx.i32, 1),
                   order: tx.ndarray(tx.i32, 1), nodes: tx.ndarray(tx.i32, 2), row: tx.ndarray(tx.f32, 2),
                     inv: tx.ndarray(tx.f32, 1), values: tx.ndarray(tx.f32, 2),
                     dual: tx.ndarray(tx.f32, 2)):
    # Exactly one block, with one barrier after each independent set. All
    # lanes must reach the barrier even when the color has fewer than 128 rows.
    for lane in tx.range(128):
        for sweep in range(rounds):
            for color in range(colors):
                item = offsets[color] + lane
                while item < offsets[color+1]:
                    _project_one(order[item], nodes, row, inv, values, dual)
                    item += 128
                tx.sync_threads()
