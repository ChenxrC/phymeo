"""Swept AABB and closest-feature CCD for linear vertex paths on TYX."""

import tyx as tx

from ._elastic_kernels import _point


@tx.func
def _unit(x: tx.f32) -> tx.f32:
    return tx.max(0.0, tx.min(1.0, x))


@tx.func
def _triangle(p: tx.vec3f, a: tx.vec3f, b: tx.vec3f, c: tx.vec3f) -> tx.vec4f:
    # Test the projected interior, then the three closed boundary segments.
    u = b - a
    v = c - a
    r = p - a
    n = tx.cross(u, v)
    det = tx.max(1.e-32, tx.dot(n, n))
    s = tx.dot(tx.cross(r, v), n) / det
    t = tx.dot(tx.cross(u, r), n) / det
    if s < 0.0 or t < 0.0 or s + t > 1.0 or det <= 1.e-32:
        s = _unit(tx.dot(r, u) / tx.max(tx.dot(u, u), 1.e-32))
        t = 0.0
        x = r - s * u
        d = tx.dot(x, x)
        f = _unit(tx.dot(r, v) / tx.max(tx.dot(v, v), 1.e-32))
        y = r - f * v
        if tx.dot(y, y) < d:
            d = tx.dot(y, y)
            s = 0.0
            t = f
        e = c - b
        h = _unit(tx.dot(p-b, e) / tx.max(tx.dot(e, e), 1.e-32))
        z = (p-b) - h * e
        if tx.dot(z, z) < d:
            s = 1.0 - h
            t = h
    return tx.vec4f(1.0, s+t-1.0, -s, -t)


@tx.func
def _edges(a: tx.vec3f, b: tx.vec3f, c: tx.vec3f, d: tx.vec3f) -> tx.vec4f:
    u = b-a
    v = d-c
    r = a-c
    uu = tx.max(tx.dot(u, u), 1.e-32)
    vv = tx.max(tx.dot(v, v), 1.e-32)
    uv = tx.dot(u, v)
    ur = tx.dot(u, r)
    vr = tx.dot(v, r)
    n = tx.cross(u, v)
    det = tx.dot(n, n)
    s = 0.0
    if det > 1.e-12 * uu * vv:
        s = _unit(tx.dot(tx.cross(v, r), n) / det)
    t = _unit((vr + uv*s) / vv)
    s = _unit((uv*t - ur) / uu)
    return tx.vec4f(1.0-s, s, t-1.0, -t)


@tx.func
def _distance2(a: tx.vec3f, b: tx.vec3f) -> tx.f32:
    return tx.dot(a-b, a-b)


@tx.func
def _diff(w: tx.vec4f, a: tx.vec3f, b: tx.vec3f, c: tx.vec3f, d: tx.vec3f) -> tx.vec3f:
    return (w[1]*(b-a) + w[2]*(c-a)) + w[3]*(d-a)


@tx.func
def _wide(v: tx.vec3f) -> tx.vec3d:
    return tx.vec3d(tx.f64(v[0]), tx.f64(v[1]), tx.f64(v[2]))


@tx.func
def _separating_face(a: tx.vec3f, b: tx.vec3f, c: tx.vec3f, d: tx.vec3f,
                     a1: tx.vec3f, b1: tx.vec3f, c1: tx.vec3f, d1: tx.vec3f, gap: tx.f32,
                     interior_start: tx.i32) -> tx.i32:
    # The moving face normal is quadratic in time. Its Bernstein control
    # vectors bound its norm. Dotting with the linear point offset gives
    # four cubic coefficients bounding signed volume over the entire sweep.
    u = _wide(c) - _wide(b)
    v = _wide(d) - _wide(b)
    u1 = _wide(c1) - _wide(b1)
    v1 = _wide(d1) - _wide(b1)
    x = _wide(a) - _wide(b)
    y = _wide(a1) - _wide(b1)
    n = tx.cross(u, v)
    m = (tx.cross(u, v1) + tx.cross(u1, v))*tx.f64(.5)
    r = tx.cross(u1, v1)
    scale = tx.dot(n, n)
    if tx.dot(m, m) > scale:
        scale = tx.dot(m, m)
    if tx.dot(r, r) > scale:
        scale = tx.dot(r, r)
    h = tx.f64(gap)*tx.sqrt(scale)
    s0 = tx.dot(x, n)
    s1 = tx.dot(y, n) + tx.f64(2)*tx.dot(x, m)
    s2 = tx.dot(x, r) + tx.f64(2)*tx.dot(y, m)
    s3 = tx.dot(y, r)
    safe = 0
    h3 = tx.f64(3)*h
    first = h
    # An interior witness can start inside the clearance shell. Certify
    # distance >= (1-t)*min(initial distance,gap) + t*gap throughout.
    # Its first volume coefficient is exactly initial distance * |n|.
    # The other three still exceed gap * max(|n|, |m|, |r|), bounding
    # the remaining coefficients of the linear clearance times the
    # quadratic normal norm bound. Never relax crossing or edge tests.
    if interior_start != 0:
        first = tx.f64(0)
    if ((s0 > first and s1 > h3 and s2 > h3 and s3 > h)
            or (s0 < -first and s1 < -h3 and s2 < -h3 and s3 < -h)):
        safe = 1
    return safe


@tx.kernel
def query_surface(count: tx.i32, pairs: tx.ndarray(tx.i32, 2), gaps: tx.ndarray(tx.f32, 1),
                  start: tx.ndarray(tx.f32, 2), end: tx.ndarray(tx.f32, 2), result: tx.ndarray(tx.f32, 2)):
    for k in tx.range(count):
        edge = pairs[k, 4] == 1
        gap = gaps[k]
        limit = gap + 2.e-7
        # Status 0 separated, 1 contact, -1 unresolved.
        result[k, 0] = 0.0
        live = 1
        a0 = _point(start, pairs[k, 0])
        b0 = _point(start, pairs[k, 1])
        c0 = _point(start, pairs[k, 2])
        d0 = _point(start, pairs[k, 3])
        a1 = _point(end, pairs[k, 0])
        b1 = _point(end, pairs[k, 1])
        c1 = _point(end, pairs[k, 2])
        d1 = _point(end, pairs[k, 3])
        if live == 1:
            da = a1-a0
            db = b1-b0
            dc = c1-c0
            dd = d1-d0
            speed2 = tx.max(_distance2(da, dc), _distance2(da, dd))
            if edge:
                speed2 = tx.max(speed2, tx.max(_distance2(db, dc), _distance2(db, dd)))
            else:
                speed2 = tx.max(speed2, _distance2(da, db))
            t = 0.0
            if speed2 < gap*gap:
                t = 1.0
            result[k, 0] = -1.0
            # A rotating triangle can approach nearly tangentially. Stop on
            # the first certificate, but allow more conservative advances
            # when the closing speed bound greatly exceeds the actual speed.
            attempt = 0
            while live == 1 and attempt < 512:
                a = a0 + t*da
                b = b0 + t*db
                c = c0 + t*dc
                d = d0 + t*dd
                w = tx.vec4f(0.0, 0.0, 0.0, 0.0)
                if edge:
                    w = _edges(a, b, c, d)
                else:
                    w = _triangle(a, b, c, d)
                delta = _diff(w, a, b, c, d)
                # At an interior projection the normal is exactly the
                # triangle normal. Subtracting interpolated FP32 points
                # near contact can tilt the witness plane and stall CCD.
                if attempt > 0 and not edge and w[1] < 0.0 and w[2] < 0.0 and w[3] < 0.0:
                    face = tx.cross(c-b, d-b)
                    area2 = tx.dot(face, face)
                    if area2 > 1.e-32:
                        delta = face * (tx.dot(a-b, face) / area2)
                distance = tx.sqrt(tx.dot(delta, delta))
                if attempt == 0 and t == 1.0 and distance*distance <= speed2:
                    t = 0.0
                elif distance <= 1.e-12:
                    live = 0
                else:
                    n = delta / distance
                    pb = tx.dot(n, b1-a1)
                    pc = tx.dot(n, c1-a1)
                    pd = tx.dot(n, d1-a1)
                    lower = -tx.max(pb, tx.max(pc, pd))
                    if edge:
                        lower = tx.min(0.0, pb) - tx.max(pc, pd)
                    if lower > limit or (t == 1.0 and distance > limit):
                        result[k, 0] = 0.0
                        live = 0
                    elif distance <= limit:
                        interior_start = 0
                        if t == 0.0 and w[1] < -1.e-5 and w[2] < -1.e-5 and w[3] < -1.e-5:
                            interior_start = 1
                        sep = tx.dot(n, _diff(w, a1, b1, c1, d1)) - gap
                        if sep > 2.e-7 and lower < gap - 2.e-7:
                            if edge:
                                w = _edges(a1, b1, c1, d1)
                            else:
                                w = _triangle(a1, b1, c1, d1)
                            sep = tx.dot(n, _diff(w, a1, b1, c1, d1)) - gap
                        if sep <= 2.e-7:
                            result[k, 0] = 1.0
                            result[k, 1] = sep
                            for j in tx.static_range(4):
                                result[k, j+2] = w[j]
                            for j in tx.static_range(3):
                                result[k, j+6] = n[j]
                        elif lower >= gap - 2.e-7:
                            result[k, 0] = 0.0
                        elif not edge:
                            # A fixed witness may be inconclusive for a
                            # rotating face, even as the point moves away.
                            if _separating_face(a, b, c, d, a1, b1, c1, d1, gap, interior_start) == 1:
                                result[k, 0] = 0.0
                        live = 0
                    else:
                        t = tx.min(1.0, t + (1.0-t) * ((distance-gap)/(distance-lower)))
                attempt += 1


@tx.kernel
def swept_bounds(n: tx.i32, size: tx.i32, width: tx.i32, right: tx.ndarray(tx.i32, 2),
                 start: tx.ndarray(tx.f32, 2), end: tx.ndarray(tx.f32, 2),
                 boxes: tx.ndarray(tx.f32, 2)):
    # Each leaf encloses every endpoint of every swept edge or triangle in
    # this range. Refit from both poses even when a query reuses its buffers.
    for leaf in tx.range(n):
        first = leaf*size
        for axis in tx.static_range(3):
            lo = start[right[first, 0], axis]
            hi = lo
            for j in range(first, tx.min(first+size, width)):
                for corner in tx.static_range(3):
                    node = right[j, corner]
                    lo = tx.min(lo, tx.min(start[node, axis], end[node, axis]))
                    hi = tx.max(hi, tx.max(start[node, axis], end[node, axis]))
            boxes[leaf, axis] = lo
            boxes[leaf, axis+3] = hi


@tx.kernel
def swept_pairs(count: tx.i32, width: tx.i32, leaves: tx.i32, size: tx.i32,
                boxes: tx.ndarray(tx.f32, 2), group: tx.i32, edge: tx.i32, same: tx.i32,
                gap: tx.f32, left: tx.ndarray(tx.i32, 2), right: tx.ndarray(tx.i32, 2),
                offsets: tx.ndarray(tx.i32, 1), neighbors: tx.ndarray(tx.i32, 1),
                start: tx.ndarray(tx.f32, 2), end: tx.ndarray(tx.f32, 2),
                capacity: tx.i32, used: tx.ndarray(tx.i32, 1),
                ids: tx.ndarray(tx.i32, 2), gaps: tx.ndarray(tx.f32, 1)):
    for item in tx.range(count):
        i = item // leaves
        leaf = item % leaves
        first = leaf * size
        last = tx.min(first + size, width)
        if size > 1:
            a0 = left[i, 0]
            b0 = left[i, 1]
            for axis in tx.static_range(3):
                low = tx.min(tx.min(start[a0, axis], end[a0, axis]), tx.min(start[b0, axis], end[b0, axis]))
                high = tx.max(tx.max(start[a0, axis], end[a0, axis]), tx.max(start[b0, axis], end[b0, axis]))
                if high + (gap + 2.e-7) < boxes[leaf, axis] or boxes[leaf, axis+3] + (gap + 2.e-7) < low:
                    last = first
        for j in range(first, last):
            k = i * width + j
            live = 1
            if same == 1 and edge == 1 and i >= j:
                live = 0
            if live == 1:
                a = left[i, 0]
                b = left[i, 1]
                c = right[j, 0]
                d = right[j, 1]
                e = right[j, 2]
                for axis in tx.static_range(3):
                    lo = tx.min(tx.min(start[a, axis], end[a, axis]), tx.min(start[b, axis], end[b, axis]))
                    hi = tx.max(tx.max(start[a, axis], end[a, axis]), tx.max(start[b, axis], end[b, axis]))
                    lower = tx.min(tx.min(start[c, axis], end[c, axis]), tx.min(start[d, axis], end[d, axis]))
                    upper = tx.max(tx.max(start[c, axis], end[c, axis]), tx.max(start[d, axis], end[d, axis]))
                    lower = tx.min(lower, tx.min(start[e, axis], end[e, axis]))
                    upper = tx.max(upper, tx.max(start[e, axis], end[e, axis]))
                    if hi + (gap + 2.e-7) < lower or upper + (gap + 2.e-7) < lo:
                        live = 0
                if live == 1 and same == 1:
                    for h in range(1+edge):
                        v = left[i, h]
                        for slot in range(offsets[v], offsets[v+1]):
                            neighbor = neighbors[slot]
                            if neighbor == c or neighbor == d or neighbor == e:
                                live = 0
                if live == 1:
                    row = tx.atomic_add(used[0], 1)
                    if row < capacity:
                        ids[row, 0] = a
                        if edge == 1:
                            ids[row, 1] = b
                            ids[row, 2] = c
                            ids[row, 3] = d
                        else:
                            ids[row, 1] = c
                            ids[row, 2] = d
                            ids[row, 3] = e
                        ids[row, 4] = edge
                        ids[row, 5] = group
                        ids[row, 6] = k
                        gaps[row] = gap
