"""Discrete sphere/sphere and Z-up sphere/plane contacts. Normals point B to A."""

import tyx as tx


@tx.kernel
def contact_geometry(count: tx.i32, start: tx.i32, pairs: tx.ndarray(tx.i32, 2),
                     x: tx.ndarray(tx.f32, 2), original: tx.ndarray(tx.f32, 2),
                     radius: tx.ndarray(tx.f32, 1), height: tx.f32, geom: tx.ndarray(tx.f32, 2)):
    for item in tx.range(count):
        k = start + item
        a = pairs[k, 0]
        b = pairs[k, 1]
        nx = 0.0
        ny = 0.0
        nz = 1.0
        gap = x[a, 2] - height - radius[a]
        if b >= 0:
            dx = x[a, 0] - x[b, 0]
            dy = x[a, 1] - x[b, 1]
            dz = x[a, 2] - x[b, 2]
            length = tx.sqrt(dx * dx + dy * dy + dz * dz)
            gap = length - radius[a] - radius[b]
            if length == 0.0:
                dx = original[a, 0] - original[b, 0]
                dy = original[a, 1] - original[b, 1]
                dz = original[a, 2] - original[b, 2]
                length = tx.sqrt(dx * dx + dy * dy + dz * dz)
            nx = 1.0
            nz = 0.0
            if length > 0.0:
                nx = dx / length
                ny = dy / length
                nz = dz / length
        geom[k, 0] = nx
        geom[k, 1] = ny
        geom[k, 2] = nz
        geom[k, 3] = gap


@tx.kernel
def project_contacts(count: tx.i32, start: tx.i32, pairs: tx.ndarray(tx.i32, 2),
                     geom: tx.ndarray(tx.f32, 2), weights: tx.ndarray(tx.f32, 1),
                     x: tx.ndarray(tx.f32, 2), correction: tx.ndarray(tx.f32, 2),
                     touched: tx.ndarray(tx.i32, 1)):
    for item in tx.range(count):
        k = start + item
        a = pairs[k, 0]
        b = pairs[k, 1]
        wa = weights[a]
        wb = 0.0
        if b >= 0:
            wb = weights[b]
        gap = geom[k, 3]
        if gap <= 0.0:
            touched[k] = 1
            if wa + wb > 0.0:
                magnitude = -gap / (wa + wb)
                for axis in tx.static_range(3):
                    delta = geom[k, axis] * magnitude
                    x[a, axis] = x[a, axis] + wa * delta
                    correction[a, axis] = correction[a, axis] + wa * delta
                    if b >= 0:
                        x[b, axis] = x[b, axis] - wb * delta
                        correction[b, axis] = correction[b, axis] - wb * delta


@tx.kernel
def remove_position_bias(n: tx.i32, dt: tx.f32, correction: tx.ndarray(tx.f32, 2),
                         v: tx.ndarray(tx.f32, 2), before: tx.ndarray(tx.f32, 2)):
    for i in tx.range(n):
        for axis in tx.static_range(3):
            value = v[i, axis] - correction[i, axis] / dt
            before[i, axis] = value
            v[i, axis] = value


@tx.kernel
def solve_contact_velocities(count: tx.i32, start: tx.i32, pairs: tx.ndarray(tx.i32, 2),
                             geom: tx.ndarray(tx.f32, 2), weights: tx.ndarray(tx.f32, 1),
                             active: tx.ndarray(tx.i32, 1), before: tx.ndarray(tx.f32, 2),
                             v: tx.ndarray(tx.f32, 2), mu: tx.f32, restitution: tx.f32,
                             impulses: tx.ndarray(tx.f32, 2)):
    for item in tx.range(count):
        k = start + item
        a = pairs[k, 0]
        b = pairs[k, 1]
        wa = weights[a]
        wb = 0.0
        if b >= 0:
            wb = weights[b]
        if active[k] != 0 and wa + wb > 0.0:
            vn = 0.0
            vn_before = 0.0
            for axis in tx.static_range(3):
                rel = v[a, axis]
                pre = before[a, axis]
                if b >= 0:
                    rel = rel - v[b, axis]
                    pre = pre - before[b, axis]
                vn = vn + rel * geom[k, axis]
                vn_before = vn_before + pre * geom[k, axis]
            target = tx.max(0.0, -restitution * vn_before)
            old_jn = impulses[k, 3]
            jn = tx.max(0.0, old_jn + (target - vn) / (wa + wb))
            impulses[k, 3] = jn
            tangent_norm2 = 0.0
            for axis in tx.static_range(3):
                rel = v[a, axis]
                if b >= 0:
                    rel = rel - v[b, axis]
                trial = impulses[k, axis] - (rel - vn * geom[k, axis]) / (wa + wb)
                tangent_norm2 = tangent_norm2 + trial * trial
            scale = 1.0
            if tangent_norm2 > 0.0:
                scale = tx.min(1.0, mu * jn / tx.sqrt(tangent_norm2))
            for axis in tx.static_range(3):
                rel = v[a, axis]
                if b >= 0:
                    rel = rel - v[b, axis]
                old_jt = impulses[k, axis]
                jt = scale * (old_jt - (rel - vn * geom[k, axis]) / (wa + wb))
                impulses[k, axis] = jt
                dj = (jn - old_jn) * geom[k, axis] + jt - old_jt
                v[a, axis] = v[a, axis] + wa * dj
                if b >= 0:
                    v[b, axis] = v[b, axis] - wb * dj
