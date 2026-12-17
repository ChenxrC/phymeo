"""TYX operators for articulated rigid/elastic exchange in a single CUDA graph."""
import tyx as tx


@tx.kernel(gradient="unsupported")
def factor(nv: tx.i32, d: tx.i32, mass: tx.ndarray(tx.f32, 1), addresses: tx.ndarray(tx.i32, 2),
           bias: tx.ndarray(tx.f32, 2), lower: tx.ndarray(tx.f64, 2),
           packet: tx.ndarray(tx.f64, 2), status: tx.ndarray(tx.i32, 1)):
    # Small SPD tree mass. Decode sparse or padded dense storage without
    # assuming that separated branches have an explicit matrix entry.
    for lane in tx.range(1):
        status[2] = 0
        for i in range(nv):
            packet[d+i, 1] = tx.f64(bias[0, i])
            for j in range(i+1):
                address = addresses[i, j]
                value = tx.f64(0)
                if address >= 0:
                    value = tx.f64(mass[address])
                for k in range(j):
                    value -= lower[i, k]*lower[j, k]
                if i == j:
                    if value <= tx.f64(0) or not tx.isfinite(value):
                        status[2] = 1
                        value = tx.f64(1)
                    lower[i, j] = tx.sqrt(value)
                else:
                    lower[i, j] = value/lower[j, j]


@tx.kernel(gradient="unsupported")
def solve_columns(nv: tx.i32, d: tx.i32, lower: tx.ndarray(tx.f64, 2),
                  packet: tx.ndarray(tx.f64, 2)):
    # Each lane solves one column of M^-1. The mesh projection consumes it
    # repeatedly for the free prediction and for all cross-contact terms.
    for col in tx.range(nv):
        for i in range(nv):
            x = tx.f64(0)
            if i == col:
                x = tx.f64(1)
            for j in range(i):
                x -= lower[i, j]*packet[d+j, 9+col]
            packet[d+i, 9+col] = x/lower[i, i]
        for step in range(nv):
            r = nv-1-step
            y = packet[d+r, 9+col]
            for j in range(r+1, nv):
                y -= lower[j, r]*packet[d+j, 9+col]
            packet[d+r, 9+col] = y/lower[r, r]


@tx.func(inline=True)
def _at(a: tx.ndarray(tx.f32, 3), i: tx.i32) -> tx.vec3d:
    return tx.vec3d(tx.f64(a[0, i, 0]), tx.f64(a[0, i, 1]), tx.f64(a[0, i, 2]))


@tx.func(inline=True)
def _axis(cdof: tx.ndarray(tx.f32, 3), j: tx.i32, offset: tx.vec3d) -> tx.vec3d:
    v = tx.vec3d(tx.f64(cdof[0, j, 3]), tx.f64(cdof[0, j, 4]), tx.f64(cdof[0, j, 5]))
    return v + tx.cross(_at(cdof, j), offset)


@tx.kernel(gradient="unsupported")
def sweep(count: tx.i32, nv: tx.i32, nodes: tx.i32, d: tx.i32, dims: tx.ndarray(tx.f64, 1),
          points: tx.ndarray(tx.f64, 2), owners: tx.ndarray(tx.i32, 1),
          shapes: tx.ndarray(tx.i32, 2), cdof: tx.ndarray(tx.f32, 3), com: tx.ndarray(tx.f32, 3),
          center: tx.ndarray(tx.f32, 3), rotation: tx.ndarray(tx.f32, 1),
          packet: tx.ndarray(tx.f64, 2), xyz: tx.ndarray(tx.f64, 2),
          start: tx.ndarray(tx.f32, 2), end: tx.ndarray(tx.f32, 2)):
    for i in tx.range(count):
        g = owners[i]
        geom = shapes[g, 0]
        for k in tx.static_range(3):
            coord = tx.f64(center[0, geom, k])
            for j in tx.static_range(3):
                coord += tx.f64(rotation[9*geom+3*k+j])*points[i, j]
            xyz[i, k] = coord
        p = tx.vec3d(xyz[i, 0], xyz[i, 1], xyz[i, 2])
        offset = p-_at(com, shapes[g, 1])
        speed = tx.vec3d(tx.f64(0), tx.f64(0), tx.f64(0))
        for j in range(nv):
            if shapes[g, j+2] != 0:
                speed = speed + _axis(cdof, j, offset)*packet[d+j, 0]
        for k in tx.static_range(3):
            start[nodes+i, k] = tx.cast_f32(p[k])
            end[nodes+i, k] = tx.cast_f32(p[k]+dims[2]*speed[k])


@tx.kernel(gradient="unsupported")
def witnesses(capacity: tx.i32, nv: tx.i32, nodes: tx.i32, d: tx.i32,
              status: tx.ndarray(tx.i32, 1), live: tx.ndarray(tx.i32, 1),
              pairs: tx.ndarray(tx.i32, 2), hits: tx.ndarray(tx.f32, 2),
              shapes: tx.ndarray(tx.i32, 2), radius: tx.ndarray(tx.f64, 1),
              cdof: tx.ndarray(tx.f32, 3), com: tx.ndarray(tx.f32, 3), xyz: tx.ndarray(tx.f64, 2),
              packet: tx.ndarray(tx.f64, 2), ids: tx.ndarray(tx.i32, 2),
              rows: tx.ndarray(tx.f32, 2), jac: tx.ndarray(tx.f64, 2)):
    # Pack every witness as (rigid point, up to three soft nodes). Zero
    # weight padding is omitted on publication. The original topology
    # stays immutable across replays, even as active contacts change.
    for r in tx.range(capacity):
        if r < status[0]:
            h = live[r]
            g = pairs[h, 5]
            ids[h, 5] = r
            rows[h, 1] = hits[h, 1]
            p = tx.vec3d(tx.f64(0), tx.f64(0), tx.f64(0))
            s = 0
            sign = 1.0
            if pairs[h, 0] < nodes:
                sign = -1.0
            for k in tx.static_range(3):
                ids[h, 1+k] = 0
                rows[h, 3+k] = 0.0
                rows[h, 6+k] = sign*hits[h, 6+k]
            for k in tx.static_range(4):
                index = pairs[h, k]
                weight = hits[h, 2+k]
                if index < nodes:
                    ids[h, 1+s] = index
                    rows[h, 3+s] = weight
                    s += 1
                else:
                    t = index-nodes
                    p = p + tx.vec3d(xyz[t, 0], xyz[t, 1], xyz[t, 2])*tx.abs(tx.f64(weight))
            n = tx.vec3d(tx.f64(rows[h, 6]), tx.f64(rows[h, 7]), tx.f64(rows[h, 8]))
            # The lever arm ends on the sphere/capsule surface, not its axis.
            p = p - n*(radius[g]/tx.sqrt(tx.dot(n, n)))
            offset = p-_at(com, shapes[g, 1])
            for k in tx.static_range(3):
                jac[3*r+k, nv] = p[k]
            for j in range(nv):
                v = tx.vec3d(tx.f64(0), tx.f64(0), tx.f64(0))
                if shapes[g, j+2] != 0:
                    v = _axis(cdof, j, offset)
                for k in tx.static_range(3):
                    jac[3*r+k, j] = v[k]
            trace = tx.f64(0)
            for k in tx.static_range(3):
                for i in range(nv):
                    u = tx.f64(0)
                    for j in range(nv):
                        u += jac[3*r+k, j]*packet[d+j, 9+i]
                    trace += u*jac[3*r+k, i]
            jac[3*r, nv+1] = trace
