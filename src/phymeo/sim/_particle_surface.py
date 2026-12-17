"""On-demand TYX isosurface of the accepted MPM state, independent of the physics grid."""

import math
from numbers import Integral

import numpy as np
from tyx.algorithms import marching_cubes_tables as mc
from tyx.compat import warp as tx


@tx.kernel
def _splat(points: tx.array(dtype=tx.vec3), radii: tx.array(dtype=float),
           start: tx.vec3, dx: float, h: float, size: tx.vec3i, field: tx.array(dtype=float),
           counts: tx.array(dtype=int)):
    i = tx.tid()
    p = (points[i] - start) / dx
    r = 2.0 * h / dx
    # The active field must fit inside the padded domain. Never output a clipped mesh.
    for a in range(3):
        if p[a] < r + 3.0 or p[a] > float(size[a] - 4) - r:
            tx.atomic_max(counts, 2, 1)
            return
    diameter = 2.0 * radii[i] / h
    weight = diameter * diameter * diameter * 0.3183098861837907
    for z in range(int(tx.ceil(p[2] - r)), int(tx.floor(p[2] + r)) + 1):
        dz = (float(z) - p[2]) * (dx / h)
        for y in range(int(tx.ceil(p[1] - r)), int(tx.floor(p[1] + r)) + 1):
            dy = (float(y) - p[1]) * (dx / h)
            yz = dy * dy + dz * dz
            base = (z * size[1] + y) * size[0]
            for x in range(int(tx.ceil(p[0] - r)), int(tx.floor(p[0] + r)) + 1):
                d = (float(x) - p[0]) * (dx / h)
                sq = yz + d * d
                if sq < 4.0:
                    q = tx.sqrt(sq)
                    t = 2.0 - q
                    b = 0.25 * t * t * t
                    if q < 1.0:
                        b = 1.0 + sq * (0.75 * q - 1.5)
                    tx.atomic_add(field, base + x, weight * b)


@tx.kernel
def _blur(src: tx.array(dtype=float), dst: tx.array(dtype=float), stride: int, width: int):
    i = tx.tid()
    coord = (i // stride) % width
    if coord < 2 or coord >= width - 2:
        dst[i] = 0.0
    else:
        dst[i] = (0.402619947 * src[i] + 0.244201342 * (src[i - stride] + src[i + stride])
                  + 0.054488685 * (src[i - 2 * stride] + src[i + 2 * stride]))


@tx.func
def _gradient(f: tx.array(dtype=float), i: int, sy: int, sz: int):
    return tx.vec3(f[i - 1] - f[i + 1], f[i - sy] - f[i + sy], f[i - sz] - f[i + sz])


@tx.kernel
def _vertices(f: tx.array(dtype=float), iso: float, start: tx.vec3, dx: float,
              size: tx.vec3i, counts: tx.array(dtype=int), edges: tx.array(dtype=int),
              vertices: tx.array(dtype=tx.vec3), capacity: int):
    # One writer per lattice edge, shared by up to four cubes.
    i = tx.tid()
    sy = size[0]
    sz = sy * size[1]
    x = i % sy
    y = (i // sy) % size[1]
    z = i // sz
    if x <= 1 or y <= 1 or z <= 1 or x >= sy - 2 or y >= size[1] - 2 or z >= size[2] - 2:
        if f[i] >= iso:
            tx.atomic_max(counts, 2, 1)
        if x == 0 or y == 0 or z == 0 or x >= sy - 2 or y >= size[1] - 2 or z >= size[2] - 2:
            return
    for a in range(3):
        step = int(1)
        if a == 1:
            step = sy
        if a == 2:
            step = sz
        j = i + step
        if (f[i] >= iso) != (f[j] >= iso):
            v = tx.atomic_add(counts, 0, 1)
            edges[3 * i + a] = v
            if v < capacity:
                t = (iso - f[i]) / (f[j] - f[i])
                p = tx.vec3(float(x), float(y), float(z))
                p[a] += t
                g = (1.0 - t) * _gradient(f, i, sy, sz) + t * _gradient(f, j, sy, sz)
                if tx.dot(g, g) < 1.e-20:
                    g[a] = f[i] - f[j]
                vertices[2 * v] = start + dx * p
                vertices[2 * v + 1] = tx.normalize(g)


@tx.kernel
def _triangles(f: tx.array(dtype=float), iso: float, size: tx.vec3i, counts: tx.array(dtype=int),
               edges: tx.array(dtype=int), ranges: tx.array(dtype=int), offsets: tx.array(dtype=int),
               indices: tx.array(dtype=int), capacity: int):
    i = tx.tid()
    sy = size[0]
    sz = sy * size[1]
    if i % sy == sy - 1 or (i // sy) % size[1] == size[1] - 1 or i // sz == size[2] - 1:
        return
    # Low density is outside. This case convention gives outward face winding.
    mask = (int(f[i] < iso) + 2 * int(f[i + 1] < iso)
            + 4 * int(f[i + sy + 1] < iso) + 8 * int(f[i + sy] < iso)
            + 16 * int(f[i + sz] < iso) + 32 * int(f[i + sz + 1] < iso)
            + 64 * int(f[i + sz + sy + 1] < iso) + 128 * int(f[i + sz + sy] < iso))
    if mask != 0 and mask != 255 and counts[2] == 0:
        begin = ranges[mask]
        end = ranges[mask + 1]
        base = tx.atomic_add(counts, 1, end - begin)
        if base + end - begin <= capacity:
            for k in range(begin, end):
                indices[base + k - begin] = edges[3 * i + offsets[k]]



@tx.kernel
def _scatter(vertices: tx.array(dtype=tx.vec3), indices: tx.array(dtype=int),
             counts: tx.array(dtype=int), sums: tx.array(dtype=tx.vec3),
             degree: tx.array(dtype=int), normals: int):
    i = tx.tid() * 3
    if i >= counts[1] or counts[1] > indices.shape[0] or counts[0] > degree.shape[0]:
        return
    a = indices[i]
    b = indices[i + 1]
    c = indices[i + 2]
    pa = vertices[2 * a]
    pb = vertices[2 * b]
    pc = vertices[2 * c]
    if normals == 1:
        normal = tx.cross(pb - pa, pc - pa)
        tx.atomic_add(sums, a, normal)
        tx.atomic_add(sums, b, normal)
        tx.atomic_add(sums, c, normal)
    else:
        tx.atomic_add(sums, a, pb + pc)
        tx.atomic_add(sums, b, pa + pc)
        tx.atomic_add(sums, c, pa + pb)
        tx.atomic_add(degree, a, 2)
        tx.atomic_add(degree, b, 2)
        tx.atomic_add(degree, c, 2)


@tx.kernel
def _apply(vertices: tx.array(dtype=tx.vec3), counts: tx.array(dtype=int),
           sums: tx.array(dtype=tx.vec3), degree: tx.array(dtype=int), normals: int):
    i = tx.tid()
    if i < counts[0]:
        if normals == 1:
            if tx.dot(sums[i], sums[i]) > 1.e-24:
                vertices[2 * i + 1] = tx.normalize(sums[i])
        elif degree[i] > 0:
            vertices[2 * i] = sums[i] / float(degree[i])


@tx.kernel
def _pack_surface(counts: tx.array(dtype=int), vertices: tx.array(dtype=tx.vec3),
                  indices: tx.array(dtype=int), rotation: tx.mat33, origin: tx.vec3,
                  rows: tx.array(dtype=tx.vec3)):
    nv = counts[0]
    ni = counts[1]
    # Keep the borrowed destination untouched if extraction failed. Synchronize
    # only once, when the caller checks these same three counters after packing.
    if counts[2] != 0 or 2 * nv > vertices.shape[0] or ni > indices.shape[0]:
        return
    i = tx.tid()
    j = i - 1
    value = tx.vec3(0.0)
    if i == 0:
        value = tx.vec3(float(nv), float(ni // 3), 0.0)
    elif j < 2 * nv:
        value = rotation * vertices[j]
        if j % 2 == 0:
            value = value + origin
    elif j < 2 * nv + ni // 3:
        k = (j - 2 * nv) * 3
        value = tx.vec3(float(indices[k]), float(indices[k + 1]), float(indices[k + 2]))
    rows[i] = value


class ParticleSurface:
    """Fixed CUDA workspace. Coordinates and particle radii are in solver units."""

    def __init__(self, device, particle_count, *, lower, upper, voxel_size, kernel_radius, threshold=0.25,
                 anisotropic=False, extrapolate_into_colliders=False, collider_extrapolation_depth=None,
                 mesh_smooth_iterations=0,
                 max_vertices=65536, max_triangles=131072):
        lo, hi = np.asarray(lower, float), np.asarray(upper, float)
        if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all() or np.any(lo >= hi):
            raise ValueError("surface requires finite increasing xyz bounds")
        for value in (voxel_size, kernel_radius, threshold):
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not 1.e-12 < value < 1.e12:
                raise ValueError("surface voxel_size, kernel_radius and threshold must be positive finite numbers")
        for count in (max_vertices, max_triangles):
            if isinstance(count, bool) or not isinstance(count, Integral) or not 0 < count <= 4_000_000:
                raise ValueError("surface capacities must be positive integers up to 4000000")
        if type(anisotropic) is not bool or type(extrapolate_into_colliders) is not bool:
            raise TypeError("surface anisotropic and extrapolate_into_colliders must be booleans")
        if type(mesh_smooth_iterations) is not int or not 0 <= mesh_smooth_iterations <= 32:
            raise ValueError("mesh_smooth_iterations must be an integer between 0 and 32")
        self.smoothing = mesh_smooth_iterations
        self.stencil = None
        self.depth = 0.0
        if extrapolate_into_colliders:
            depth = 2 * voxel_size if collider_extrapolation_depth is None else collider_extrapolation_depth
            if type(depth) not in (int, float) or not 0 < depth <= 4 * voxel_size:
                raise ValueError("collider_extrapolation_depth must be positive and at most four voxels")
            self.depth = float(depth)
        elif collider_extrapolation_depth is not None:
            raise ValueError("collider_extrapolation_depth requires extrapolate_into_colliders")
        self.max_vertices, self.max_triangles = max_vertices, max_triangles
        self.dx, self.h, self.iso = float(voxel_size), 0.6 * kernel_radius, float(threshold)
        # Compensate for Laplacian shrinkage before extraction. The signed field
        # here is positive inside, so extending the surface lowers the isovalue.
        shrink = .15 * self.dx * math.sqrt(self.smoothing)
        self.level = self.iso
        if self.depth:
            self.level = -shrink
        elif self.smoothing:
            self.level = max(.01, self.iso - shrink / kernel_radius)
        pad = math.ceil((4 if anisotropic else 2) * self.h / self.dx) + 5 + math.ceil(self.depth / self.dx)
        # Keep the lattice anchored at world zero when the caller enlarges the box.
        origin = np.floor(lo / self.dx) - pad
        dims = np.ceil(hi / self.dx) - origin + pad + 1
        if not np.prod(dims) <= 16_000_000 or self.h / self.dx > 6:
            raise ValueError("surface grid exceeds 16M nodes or kernel support exceeds 12 voxels")
        nx, ny, nz = map(int, dims)
        self.size = tx.vec3i(nx, ny, nz)
        self.start = tx.vec3(*(origin * self.dx))
        self.device = device
        self.nodes = nx * ny * nz
        self.axes = ((1, nx), (nx, ny), (nx * ny, nz))
        self.anisotropy = None
        if anisotropic:
            from ._surface_anisotropy import AnisotropicKernels

            self.anisotropy = AnisotropicKernels(device, particle_count, dims * self.dx, kernel_radius)
        if self.smoothing:
            self.sums = tx.empty(max_vertices, dtype=tx.vec3, device=device)
            self.degree = tx.empty(max_vertices, dtype=int, device=device)
        self.a = tx.empty(self.nodes, dtype=float, device=device)
        self.b = tx.empty_like(self.a)
        self.edges = tx.empty(3 * self.nodes, dtype=int, device=device)
        self.vertices = tx.empty(2 * max_vertices, dtype=tx.vec3, device=device)
        self.indices = tx.empty(3 * max_triangles, dtype=int, device=device)
        self.counts = tx.empty(3, dtype=int, device=device)
        # Positive X/Y/Z edges anchored at each node, in standard MC local edge order.
        z = nx * ny
        edge_offsets = [0, 4, 3*nx, 1, 3*z, 3*z+4, 3*(z+nx), 3*z+1, 2, 5, 3*nx+5, 3*nx+2]
        self.ranges = tx.array(np.array(mc.MC_CASE_TO_TRI_RANGE, np.int32), dtype=int, device=device)
        self.offsets = tx.array(np.array(edge_offsets, np.int32)[list(mc.MC_TRI_LOCAL_INDICES)],
                                dtype=int, device=device)

    def launch(self, positions, radii, collider=None, state=None):
        self.counts.zero_()
        self.a.zero_()
        if self.anisotropy is None:
            tx.launch(_splat, positions.size, inputs=[positions, radii, self.start, self.dx, self.h,
                                                     self.size, self.a, self.counts], device=self.device)
        else:
            self.anisotropy.splat(positions, radii, self.start, self.dx, self.size, self.a, self.counts)
        src, dst = self.a, self.b
        for stride, width in self.axes:
            tx.launch(_blur, self.nodes, inputs=[src, dst, stride, width], device=self.device)
            src, dst = dst, src
        iso = self.level
        if self.depth:
            from ._surface_boundary import extend

            src = extend(self, src, dst, collider, state)
        tx.launch(_vertices, self.nodes, inputs=[src, iso, self.start, self.dx, self.size,
                                               self.counts, self.edges, self.vertices, self.max_vertices],
                  device=self.device)
        tx.launch(_triangles, self.nodes, inputs=[src, iso, self.size, self.counts, self.edges,
                                                self.ranges, self.offsets, self.indices, 3 * self.max_triangles],
                  device=self.device)

        if self.smoothing:
            for iteration in range(self.smoothing + 1):
                normals = int(iteration == self.smoothing)
                self.sums.zero_()
                if not normals:
                    self.degree.zero_()
                args = [self.counts, self.sums, self.degree, normals]
                tx.launch(_scatter, self.max_triangles, inputs=[self.vertices, self.indices, *args],
                          device=self.device)
                tx.launch(_apply, self.max_vertices, inputs=[self.vertices, *args], device=self.device)

    def copy_into(self, rows, rotation, origin):
        import tyx

        capacity = 1 + 2 * self.max_vertices + self.max_triangles
        if (not isinstance(rows, tyx.Array) or rows.device != self.vertices.device
                or rows.dtype != tyx.vec3f or rows.shape != (capacity,) or not rows.is_contiguous):
            raise ValueError("expected a contiguous CUDA vec3f array of surface capacity on the solver device")
        r = np.eye(3, dtype=np.float32) if rotation is None else np.asarray(rotation, dtype=np.float32)
        t = np.asarray(origin, dtype=np.float32)
        if (t.shape != (3,) or r.shape != (3, 3) or not np.isfinite(t).all()
                or not np.allclose(r.T @ r, np.eye(3), atol=1.e-5) or np.linalg.det(r) < 0):
            raise ValueError("expected a finite translation and proper rotation")
        tx.launch(_pack_surface, capacity,
                  inputs=[self.counts, self.vertices, self.indices, tx.mat33(*r.flat), tx.vec3(*t), rows],
                  device=self.device)
        self._checked_counts()

    def _checked_counts(self):
        nv, ni, outside = map(int, self.counts.numpy())
        if outside:
            raise ValueError("particle outside surface reconstruction domain")
        if nv > self.max_vertices or ni > 3 * self.max_triangles:
            raise OverflowError(f"surface requires {nv} vertices and {ni // 3} triangles")
        return nv, ni

    def snapshot(self):
        nv, ni = self._checked_counts()
        if not nv:
            return np.empty((0, 2, 3), np.float32), np.empty((0, 3), np.int32)
        return self.vertices[:2 * nv].numpy().reshape(-1, 2, 3), self.indices[:ni].numpy().reshape(-1, 3)
