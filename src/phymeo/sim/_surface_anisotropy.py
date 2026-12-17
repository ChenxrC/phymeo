"""TYX weighted PCA on occupied half-radius bins for single-world MPM surfaces."""

import math

from tyx.compat import warp as tx


@tx.kernel
def _minimum(q: tx.array(dtype=tx.vec3), lower: tx.array(dtype=float)):
    i = tx.tid()
    p = q[i]
    for j in range(i + 1024, q.shape[0], 1024):
        v = q[j]
        p = tx.vec3(tx.min(p[0], v[0]), tx.min(p[1], v[1]), tx.min(p[2], v[2]))
    for a in range(3):
        tx.atomic_min(lower, a, p[a])


@tx.kernel
def _link(q: tx.array(dtype=tx.vec3), lower: tx.array(dtype=float), inv: float,
          dims: tx.vec3i, heads: tx.array(dtype=int), links: tx.array(dtype=int),
          keys: tx.array(dtype=int), counts: tx.array(dtype=int)):
    i = tx.tid()
    p = q[i]
    x = int(tx.floor((p[0] - lower[0]) * inv))
    y = int(tx.floor((p[1] - lower[1]) * inv))
    z = int(tx.floor((p[2] - lower[2]) * inv))
    if x < 0 or y < 0 or z < 0 or x >= dims[0] or y >= dims[1] or z >= dims[2]:
        tx.atomic_max(counts, 2, 1)
        keys[i] = -1
        return
    key = (z * dims[1] + y) * dims[0] + x
    keys[i] = key
    old = tx.atomic_exch(heads, key, i)
    links[i] = old


@tx.kernel
def _estimate(q: tx.array(dtype=tx.vec3), lower: tx.array(dtype=float), radius: float,
              dims: tx.vec3i, heads: tx.array(dtype=int), links: tx.array(dtype=int),
              keys: tx.array(dtype=int), transforms: tx.array(dtype=tx.mat33),
              extents: tx.array(dtype=tx.vec3), determinants: tx.array(dtype=float)):
    i = tx.tid()
    key = keys[i]
    if key < 0:
        return
    if heads[key] != i:
        return
    nx = dims[0]
    ny = dims[1]
    x = key % nx
    y = (key // nx) % ny
    z = key // (nx * ny)
    center = tx.vec3(lower[0], lower[1], lower[2]) + (0.5 * radius) * tx.vec3(
        float(x) + 0.5, float(y) + 0.5, float(z) + 0.5)
    moment = tx.mat33()
    mean = tx.vec3(0.0)
    total = float(0.0)
    count = int(0)
    inv_sq = 1.0 / (radius * radius)
    for k in range(tx.max(z - 2, 0), tx.min(z + 3, dims[2])):
        for j in range(tx.max(y - 2, 0), tx.min(y + 3, ny)):
            for b in range(tx.max(x - 2, 0), tx.min(x + 3, nx)):
                entry = heads[(k * ny + j) * nx + b]
                while entry >= 0:
                    delta = q[entry] - center
                    dist2 = tx.dot(delta, delta) * inv_sq
                    if dist2 < 1.0:
                        weight = 1.0 - dist2 * tx.sqrt(dist2)
                        mean += weight * delta
                        moment += tx.outer(weight * delta, delta)
                        total += weight
                        count += 1
                    entry = links[entry]
    # Water preset: scale 2, axis ratio <= 16, strength .95. Sparse bins stay spherical.
    inv = 1.0 / (0.6 * radius)
    g = tx.diag(tx.vec3(inv))
    det = inv * inv * inv
    reach = tx.vec3(2.0 / inv)
    if count > 4 and total > 0.0:
        mean = mean / total
        cov = moment * (1.0 / total) - tx.outer(mean, mean)
        u, values, v = tx.svd3(cov)
        a0 = tx.sqrt(tx.max(1.e-10, values[0]))
        a1 = tx.max(a0 / 16.0, tx.sqrt(tx.max(1.e-10, values[1])))
        a2 = tx.max(a0 / 16.0, tx.sqrt(tx.max(1.e-10, values[2])))
        geometric = tx.pow(a0 * a1 * a2, 1.0 / 3.0)
        scale = 0.95 * geometric / (1.2 * radius)
        axes = tx.vec3(0.05 * inv + scale / a0, 0.05 * inv + scale / a1, 0.05 * inv + scale / a2)
        g = u @ tx.diag(axes) @ tx.transpose(u)
        det = axes[0] * axes[1] * axes[2]
        # Column lengths of the inverse metric bound each axis of the ellipsoid.
        for a in range(3):
            reach[a] = 2.0 * tx.length(tx.vec3(u[a, 0] / axes[0], u[a, 1] / axes[1], u[a, 2] / axes[2]))
    transforms[i] = g
    determinants[i] = det
    extents[i] = reach


@tx.kernel
def _deposit(q: tx.array(dtype=tx.vec3), radii: tx.array(dtype=float),
             keys: tx.array(dtype=int), heads: tx.array(dtype=int),
             transforms: tx.array(dtype=tx.mat33), extents: tx.array(dtype=tx.vec3),
             determinants: tx.array(dtype=float), origin: tx.vec3, dx: float,
             dims: tx.vec3i, field: tx.array(dtype=float), counts: tx.array(dtype=int)):
    # A warp cooperates on a particle. Bound each line exactly by the quadratic form.
    thread = tx.tid()
    i = thread // 32
    key = keys[i]
    if key < 0:
        return
    owner = heads[key]
    center = (q[i] - origin) / dx
    for a in range(3):
        if center[a] < 4.0 or center[a] > float(dims[a] - 5):
            tx.atomic_max(counts, 2, 1)
            return
    extent = extents[owner] / dx
    g = transforms[owner] * dx
    along = tx.vec3(g[0, 0], g[1, 0], g[2, 0])
    inv_sq = 1.0 / tx.dot(along, along)
    d = 2.0 * radii[i]
    weight = d * d * d * determinants[owner] * 0.3183098861837907
    y0 = tx.max(int(tx.ceil(center[1] - extent[1])), 0)
    z0 = tx.max(int(tx.ceil(center[2] - extent[2])), 0)
    ny = tx.min(int(tx.floor(center[1] + extent[1])) + 1, dims[1]) - y0
    nz = tx.min(int(tx.floor(center[2] + extent[2])) + 1, dims[2]) - z0
    for line in range((thread % 32) // 4, ny * nz, 8):
        y = y0 + line % ny
        z = z0 + line // ny
        offset = g * tx.vec3(0.0, float(y) - center[1], float(z) - center[2])
        shift = -tx.dot(along, offset) * inv_sq
        near = offset + shift * along
        r2 = (4.0 - tx.dot(near, near)) * inv_sq
        if r2 > 0.0:
            r = tx.sqrt(r2)
            first = tx.max(int(tx.ceil(center[0] + shift - r)), 0)
            last = tx.min(int(tx.floor(center[0] + shift + r)), dims[0] - 1)
            base = (z * dims[1] + y) * dims[0]
            for x in range(first + thread % 4, last + 1, 4):
                delta = offset + (float(x) - center[0]) * along
                sq = tx.dot(delta, delta)
                length = tx.sqrt(sq)
                t = tx.max(2.0 - length, 0.0)
                b = 0.25 * t * t * t
                if length < 1.0:
                    b = 1.0 + sq * (0.75 * length - 1.5)
                tx.atomic_add(field, base + x, weight * b)


class AnisotropicKernels:
    def __init__(self, device, capacity, extent, radius):
        shape = [math.ceil(2 * x / radius) + 1 for x in extent]
        cells = math.prod(shape)
        if cells > 16_000_000:
            raise ValueError("anisotropic neighborhood exceeds 16M bins")
        self.radius = radius
        self.dims = tx.vec3i(*shape)
        self.lower = tx.empty(3, dtype=float, device=device)
        self.heads = tx.empty(cells, dtype=int, device=device)
        self.keys = tx.empty(capacity, dtype=int, device=device)
        self.links = tx.empty_like(self.keys)
        self.transforms = tx.empty(capacity, dtype=tx.mat33, device=device)
        self.extents = tx.empty(capacity, dtype=tx.vec3, device=device)
        self.determinants = tx.empty(capacity, dtype=float, device=device)

    def splat(self, points, radii, start, dx, size, field, counts):
        self.lower.fill_(1.e30)
        self.heads.fill_(-1)
        n, device = points.size, points.device
        bins = [self.dims, self.heads, self.links, self.keys]
        metrics = [self.transforms, self.extents, self.determinants]
        tx.launch(_minimum, min(n, 1024), inputs=[points, self.lower], device=device)
        tx.launch(_link, n, inputs=[points, self.lower, 2. / self.radius, *bins, counts], device=device)
        tx.launch(_estimate, n, inputs=[points, self.lower, self.radius, *bins, *metrics], device=device)
        tx.launch(_deposit, 32 * n, inputs=[points, radii, self.keys, self.heads, *metrics,
                                          start, dx, size, field, counts], device=device)
