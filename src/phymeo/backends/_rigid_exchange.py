"""Contact packet layout shared by CPU LLVM and CUDA.

Each witness occupies three rows. Per axis: normal, weight, inverse-mass
weighted shape, friction/target/trace, node velocity (xyz),
then J. The trailing nv rows carry the rigid velocity and inverse inertia.
"""

import tyx as tx


@tx.kernel(gradient="unsupported")
def prepare(d: tx.i32, nv: tx.i32, packet: tx.ndarray(tx.f64, 2), jm: tx.ndarray(tx.f64, 2),
            a: tx.ndarray(tx.f64, 2)):
    for i in tx.range(d):
        base = i - i % 3
        v = tx.f64(0)
        for j in range(nv):
            v += packet[i, 9+j] * packet[d+j, 0]
            entry = tx.f64(0)
            for k in range(nv):
                entry += packet[i, 9+k] * packet[d+j, 9+k]
            jm[i, j] = entry
        for k in tx.static_range(3):
            v -= packet[base+k, 1] * packet[base+k, 6+i%3]
        a[i, 0] = packet[i, 0]
        a[i, 1] = v
        a[i, 2] = tx.f64(0)
        for k in tx.static_range(3):
            a[i, 3+k] = packet[i, 3+k]


@tx.kernel(gradient="unsupported")
def dense(entries: tx.i32, d: tx.i32, nv: tx.i32, packet: tx.ndarray(tx.f64, 2),
          jm: tx.ndarray(tx.f64, 2), a: tx.ndarray(tx.f64, 2), indices: tx.ndarray(tx.i32, 1)):
    # Full cross terms for shared joint columns and shared soft vertices.
    for index in tx.range(entries):
        i = index // d
        j = index % d
        value = tx.f64(0)
        for k in range(nv):
            value += jm[i, k]*packet[j, 9+k]
        if i%3 == j%3:
            for u in tx.static_range(3):
                r = i-i%3+u
                for v in tx.static_range(3):
                    s = j-j%3+v
                    if indices[r] == indices[s]:
                        value += packet[r, 2]*packet[s, 1]
        a[i, 6+j] = value


@tx.kernel(gradient="unsupported")
def sparse(d: tx.i32, nv: tx.i32, packet: tx.ndarray(tx.f64, 2),
           jm: tx.ndarray(tx.f64, 2), a: tx.ndarray(tx.f64, 2)):
    for i in tx.range(d):
        a[i, 9] = packet[i, 1]
        a[i, 10] = packet[i, 2]
        for k in range(nv):
            a[i, 11+k] = packet[i, 9+k]
            a[i, 11+nv+k] = jm[i, k]
        for axis in tx.static_range(3):
            value = tx.f64(0)
            j = i-i%3+axis
            for k in range(nv):
                value += jm[i, k]*packet[j, 9+k]
            if j == i:
                for k in tx.static_range(3):
                    r = i-i%3+k
                    value += packet[r, 1]*packet[r, 2]
            a[i, 6+axis] = value


@tx.kernel(gradient="unsupported")
def respond(n: tx.i32, d: tx.i32, nv: tx.i32, large: tx.i32, packet: tx.ndarray(tx.f64, 2),
            jm: tx.ndarray(tx.f64, 2), indices: tx.ndarray(tx.i32, 1), dv: tx.ndarray(tx.f64, 1),
            result: tx.ndarray(tx.f64, 1)):
    # One writer per rigid coordinate and soft node. Sparse PGS already
    # maintains the accumulated velocity increments, including shared nodes.
    for i in tx.range(n):
        offset = d+2
        if i < nv:
            impulse = tx.f64(0)
            delta = tx.f64(0)
            for j in range(d):
                impulse += packet[j, 9+i]*result[j]
                delta += jm[j, i]*result[j]
            result[offset+i] = impulse
            result[offset+nv+i] = packet[d+i, 0]+delta
        else:
            node = i-nv
            for axis in tx.static_range(3):
                change = tx.f64(0)
                if large != 0:
                    change = dv[nv+3*node+axis]
                else:
                    for j in range(d):
                        if indices[j] == node:
                            change -= packet[j, 2]*result[j-j%3+axis]
                result[offset+2*nv+3*node+axis] = change
