"""Device exchange between the mesh predictor and a multibody tree.

Keep candidate slots in authored feature-pair order. The dense contact packet
has fixed capacity but projection and refinement see only its live prefix.
"""
import tyx as tx

from ._rigid_contact_kernels import _column, _read3, _relative


@tx.kernel(gradient="unsupported")
def predict(n: tx.i32, nv: tx.i32, dims: tx.ndarray(tx.f64, 1),
            v: tx.ndarray(tx.f32, 2), loads: tx.ndarray(tx.f64, 2), packet: tx.ndarray(tx.f64, 2),
            start: tx.ndarray(tx.f32, 2), end: tx.ndarray(tx.f32, 2),
            original: tx.ndarray(tx.f32, 2), position: tx.ndarray(tx.f32, 2)):
    for i in tx.range(n):
        nodes = tx.cast_i32(dims[0])
        d = tx.cast_i32(dims[1])
        dt = dims[2]
        if i < nv:
            acc = tx.f64(0)
            for j in range(nv):
                acc += packet[d+i, 9+j]*(loads[j, 0]-packet[d+j, 1])
            packet[d+i, 0] = tx.f64(v[0, i])+dt*acc
        if i < nodes:
            for k in tx.static_range(3):
                start[i, k] = original[i, k]
                end[i, k] = position[i, k]


@tx.kernel(gradient="unsupported")
def centers(shapes: tx.i32, nv: tx.i32, dims: tx.ndarray(tx.f64, 1), q: tx.ndarray(tx.f32, 2),
            jac: tx.ndarray(tx.f64, 2), packet: tx.ndarray(tx.f64, 2),
            start: tx.ndarray(tx.f32, 2), end: tx.ndarray(tx.f32, 2)):
    for g in tx.range(shapes):
        i = tx.cast_i32(dims[0])+g
        d = tx.cast_i32(dims[1])
        for axis in tx.static_range(3):
            r = 3*g+axis
            x = jac[r, nv]
            speed = tx.f64(0)
            for j in range(nv):
                x += jac[r, j]*(tx.f64(q[0, j])-packet[d+j, 2])
                speed += jac[r, j]*packet[d+j, 0]
            start[i, axis] = tx.cast_f32(x)
            end[i, axis] = tx.cast_f32(tx.f64(start[i, axis])+speed*dims[2])


@tx.kernel(gradient="unsupported")
def compact(size: tx.i32, capacity: tx.i32, hits: tx.ndarray(tx.f32, 2),
            live: tx.ndarray(tx.i32, 1), status: tx.ndarray(tx.i32, 1)):
    for lane in tx.range(1):
        count = 0
        status[1] = 0
        for i in range(size):
            if hits[i, 0] < 0.0:
                status[1] = 1
            elif hits[i, 0] > 0.0:
                if count < capacity:
                    live[count] = i
                    count += 1
                else:
                    status[1] = 2
        status[lane] = count


@tx.kernel(gradient="unsupported")
def assemble(d: tx.i32, nv: tx.i32, dims: tx.ndarray(tx.f64, 1), live: tx.ndarray(tx.i32, 1),
             status: tx.ndarray(tx.i32, 1), hits: tx.ndarray(tx.f32, 2), ids: tx.ndarray(tx.i32, 2),
             velocity: tx.ndarray(tx.f32, 2), inv: tx.ndarray(tx.f32, 1), jac: tx.ndarray(tx.f64, 2),
             packet: tx.ndarray(tx.f64, 2), indices: tx.ndarray(tx.i32, 1)):
    for i in tx.range(d):
        row = i//3
        axis = i%3
        # Clear all fields used in the fixed-width matrix products.
        for k in range(nv+9):
            packet[i, k] = tx.f64(0)
        indices[i] = -1
        if row < status[0]:
            h = live[row]
            g = ids[h, 5]
            idx = ids[h, axis+1]
            indices[i] = idx
            w = tx.abs(tx.f64(hits[h, axis+3]))
            packet[i, 1] = w
            packet[i, 2] = w*tx.f64(inv[idx])
            for k in tx.static_range(3):
                packet[i, 6+k] = tx.f64(velocity[idx, k])
            for k in range(nv):
                packet[i, 9+k] = jac[3*g+axis, k]
            n = tx.vec3d(tx.f64(hits[h, 6]), tx.f64(hits[h, 7]), tx.f64(hits[h, 8]))
            n = n/tx.sqrt(tx.dot(n, n))
            packet[i, 0] = n[axis]
            if axis == 0:
                trace = jac[3*g, nv+1]
                vn = tx.f64(0)
                for k in tx.static_range(3):
                    node = ids[h, k+1]
                    weight = tx.abs(tx.f64(hits[h, 3+k]))
                    trace += tx.f64(3)*weight*weight*tx.f64(inv[node])
                    speed = tx.f64(0)
                    for j in range(nv):
                        speed += jac[3*g+k, j]*packet[d+j, 0]
                    for slot in tx.static_range(3):
                        speed -= tx.abs(tx.f64(hits[h, 3+slot]))*tx.f64(velocity[ids[h, slot+1], k])
                    vn += n[k]*speed
                packet[i, 3] = dims[3]
                packet[i, 4] = tx.max(tx.f64(0), vn-tx.f64(hits[h, 1])/dims[2])
                packet[i, 5] = trace


@tx.kernel(gradient="unsupported")
def held_effort(nv: tx.i32, effort: tx.ndarray(tx.f32, 2), loads: tx.ndarray(tx.f64, 2), restore: tx.i32):
    for i in tx.range(nv):
        if restore == 0:
            loads[i, 0] = tx.f64(effort[0, i])
            loads[i, 1] = tx.f64(effort[0, i])
        else:
            effort[0, i] = tx.cast_f32(loads[i, 1])


@tx.kernel(gradient="unsupported")
def exchange(size: tx.i32, nv: tx.i32, dims: tx.ndarray(tx.f64, 1), status: tx.ndarray(tx.i32, 1),
             loads: tx.ndarray(tx.f64, 2), effort: tx.ndarray(tx.f32, 2),
             packet: tx.ndarray(tx.f64, 2), indices: tx.ndarray(tx.i32, 1), result: tx.ndarray(tx.f64, 1),
             original: tx.ndarray(tx.f32, 2), previous: tx.ndarray(tx.f32, 2),
             position: tx.ndarray(tx.f32, 2), velocity: tx.ndarray(tx.f32, 2)):
    for i in tx.range(size):
        d = 3*status[0]
        dt = dims[2]
        if i < nv:
            impulse = tx.f64(0)
            for j in range(d):
                impulse += packet[j, 9+i]*result[j]
            effort[0, i] = tx.cast_f32(loads[i, 1]+impulse/dt)
            if not tx.isfinite(effort[0, i]):
                tx.atomic_or(status[1], 4)
                effort[0, i] = 0.0
        if i < tx.cast_i32(dims[0]):
            for k in tx.static_range(3):
                delta = tx.f64(0)
                for j in range(d):
                    if indices[j] == i:
                        delta -= packet[j, 2]*result[j-j%3+k]
                old = tx.f64(velocity[i, k])
                value = old+delta
                position[i, k] = tx.cast_f32(tx.f64(position[i, k])+dt*(value-old))
                velocity[i, k] = tx.cast_f32(value)
                tiny = tx.f64(1.1754943508222875e-38)
                if velocity[i, k] != previous[i, k] and tx.abs(tx.f64(velocity[i, k]))*dt < tiny:
                    if tx.abs(tx.f64(position[i, k])-tx.f64(original[i, k])) < tiny:
                        position[i, k] = original[i, k]
                        velocity[i, k] = 0.0
                if not tx.isfinite(position[i, k]) or not tx.isfinite(velocity[i, k]):
                    tx.atomic_or(status[1], 4)


@tx.kernel(gradient="unsupported")
def check(capacity: tx.i32, nv: tx.i32, articulated: tx.i32,
          status: tx.ndarray(tx.i32, 1), live: tx.ndarray(tx.i32, 1),
          ids: tx.ndarray(tx.i32, 2), start: tx.ndarray(tx.f32, 2), hits: tx.ndarray(tx.f32, 2),
          jac: tx.ndarray(tx.f64, 2), a: tx.ndarray(tx.f64, 2), x: tx.ndarray(tx.f64, 1),
          records: tx.ndarray(tx.f64, 2)):
    for row in tx.range(capacity):
        if row < status[0]:
            i = 3*row
            n = _column(a, i, 0)
            v = _relative(a, i, 3*status[0], x)
            speed = tx.dot(n, v)-a[i, 4]
            p = _read3(x, i)
            normal = tx.dot(n, p)
            tangent = p-n*normal
            limit = a[i, 3]*tx.max(normal, tx.f64(0))
            bad = 0
            if normal < tx.f64(-1.e-10) or tx.sqrt(tx.dot(tangent, tangent)) > limit+tx.f64(1.e-9):
                bad = 1
            if speed < tx.f64(-2.e-5) or (normal > tx.f64(1.e-8) and speed > tx.f64(2.e-5)):
                bad = 1
            if normal > tx.f64(1.e-8) and a[i, 3] > tx.f64(0):
                trial = tangent-(v-n*tx.dot(v, n))/a[i, 5]
                scale = tx.min(tx.f64(1), limit/tx.max(tx.f64(1.e-30), tx.sqrt(tx.dot(trial, trial))))
                diff = trial*scale-tangent
                if a[i, 5]*tx.sqrt(tx.dot(diff, diff)) > tx.f64(2.e-5):
                    bad = 1
            h = live[row]
            g = ids[h, 5]
            records[row, 0] = tx.f64(h)
            records[row, 1] = normal
            for k in tx.static_range(3):
                records[row, k+2] = n[k]
                records[row, k+5] = tangent[k]
                records[row, k+8] = tx.abs(tx.f64(hits[h, k+3]))
                if articulated != 0:
                    records[row, k+11] = jac[3*g+k, nv]
                else:
                    records[row, k+11] = (tx.abs(tx.f64(hits[h, 2]))*tx.f64(start[ids[h, 0], k])
                                         - n[k]*jac[3*g, nv+2])
            for j in range(nv):
                records[row, 14+j] = tx.dot(p, _column(jac, 3*g, j))
            for j in range(14+nv):
                if not tx.isfinite(records[row, j]):
                    bad = 1
            if bad != 0 or not tx.isfinite(speed):
                tx.atomic_or(status[1], 8)


@tx.func(inline=True)
def _node(x: tx.ndarray(tx.f32, 2), i: tx.i32) -> tx.vec3d:
    return tx.vec3d(tx.f64(x[i, 0]), tx.f64(x[i, 1]), tx.f64(x[i, 2]))


@tx.kernel(gradient="unsupported")
def check_elements(count: tx.i32, cells: tx.ndarray(tx.i32, 2), x: tx.ndarray(tx.f32, 2),
                   status: tx.ndarray(tx.i32, 1)):
    for i in tx.range(count):
        a = _node(x, cells[i, 0])
        n = tx.cross(_node(x, cells[i, 1])-a, _node(x, cells[i, 2])-a)
        if cells[i, 3] < 0:
            if tx.dot(n, n) == tx.f64(0):
                tx.atomic_or(status[1], 16)
        elif tx.dot(n, _node(x, cells[i, 3])-a) <= tx.f64(0):
            tx.atomic_or(status[1], 16)
