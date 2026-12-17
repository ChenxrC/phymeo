"""Signed field reinitialization and mirror extension at the actual MPM colliders."""

from tyx.compat import warp as tx

from mpm_tyx.rasterized_collisions import Collider, collision_sdf


@tx.func
def _upwind(f: tx.array(dtype=float), i: int, stride: int, sign: float):
    return tx.max(0.0, tx.max(sign * (f[i] - f[i - stride]), sign * (f[i] - f[i + stride])))


@tx.kernel
def _redistance(src: tx.array(dtype=float), dst: tx.array(dtype=float), dims: tx.vec3i,
                dx: float, iso: float):
    # Use positive inside throughout so the existing density mesh winding is unchanged.
    i = tx.tid()
    nx = dims[0]
    plane = nx * dims[1]
    x = i % nx
    y = (i // nx) % dims[1]
    z = i // plane
    value = src[i] - iso
    if x == 0 or y == 0 or z == 0 or x == nx-1 or y == dims[1]-1 or z == dims[2]-1:
        dst[i] = value
        return
    side = tx.sign(value)
    gradient = tx.vec3(_upwind(src, i, 1, side), _upwind(src, i, nx, side), _upwind(src, i, plane, side))
    smooth = value / tx.sqrt(value * value + tx.dot(gradient, gradient) + 1.e-20)
    dst[i] = value + 0.5 * smooth * (dx - tx.length(gradient))


@tx.func
def _sample(f: tx.array(dtype=float), p: tx.vec3, dims: tx.vec3i, exterior: float):
    x = int(tx.floor(p[0]))
    y = int(tx.floor(p[1]))
    z = int(tx.floor(p[2]))
    if x < 0 or y < 0 or z < 0 or x+1 >= dims[0] or y+1 >= dims[1] or z+1 >= dims[2]:
        return exterior
    a = p[0] - float(x)
    b = p[1] - float(y)
    c = p[2] - float(z)
    sy = dims[0]
    sz = sy * dims[1]
    i = z * sz + y * sy + x
    lo = (1.0 - b) * ((1.0 - a) * f[i] + a * f[i+1]) + b * ((1.0 - a) * f[i+sy] + a * f[i+sy+1])
    j = i + sz
    hi = (1.0 - b) * ((1.0 - a) * f[j] + a * f[j+1]) + b * ((1.0 - a) * f[j+sy] + a * f[j+sy+1])
    return (1.0 - c) * lo + c * hi


@tx.kernel
def _track_poses(poses: tx.array(dtype=tx.transform), previous: tx.array(dtype=tx.transform),
                 dirty: tx.array(dtype=int), first: int):
    # Geometry and margins are immutable over this binding. Poses may be updated
    # by a device-side rigid coupling, not just by the Python pose setter.
    changed = first
    for j in range(poses.shape[0]):
        if not first:
            a = poses[j]
            b = previous[j]
            for k in range(7):
                if a[k] != b[k]:
                    changed = 1
        previous[j] = poses[j]
    dirty[0] = changed


@tx.kernel
def _update_stencil(stencil: tx.array(dtype=tx.vec4), dirty: tx.array(dtype=int),
                    dims: tx.vec3i, start: tx.vec3, dx: float, limit: float, collider: Collider,
                    poses: tx.array(dtype=tx.transform), velocities: tx.array(dtype=tx.spatial_vector)):
    if dirty[0] == 0:
        return
    i = tx.tid()
    point = tx.vec3(float(i % dims[0]), float((i // dims[0]) % dims[1]), float(i // (dims[0] * dims[1])))
    position = start + dx * point
    distance, normal, velocity, shape_id, material = collision_sdf(position, collider, poses, velocities, poses, 1.0)
    depth = -distance
    sample = tx.vec4(0.0, 0.0, 0.0, -1.0)
    if depth > 0.0 and depth < limit:
        p = point + (2.0 * depth / dx) * normal
        t = tx.max(0.0, 2.0 * depth / limit - 1.0)
        sample = tx.vec4(p[0], p[1], p[2], t * t * (3.0 - 2.0 * t))
    stencil[i] = sample


@tx.kernel
def _mirror(src: tx.array(dtype=float), dst: tx.array(dtype=float), dims: tx.vec3i,
            stencil: tx.array(dtype=tx.vec4), exterior: float):
    i = tx.tid()
    sample = stencil[i]
    value = src[i]
    if sample[3] >= 0.0:
        other = _sample(src, tx.vec3(sample[0], sample[1], sample[2]), dims, exterior)
        value = other + sample[3] * (value - other)
    dst[i] = value


def extend(surface, src, dst, collider, state):
    n, device, size, dx = surface.nodes, surface.device, surface.size, surface.dx
    tx.launch(_redistance, n, inputs=[src, dst, size, dx, surface.iso], device=device)
    if collider.collider_mesh.size:
        query = Collider(**{name: getattr(collider, name) for name, _ in Collider.fields})
        query.query_max_dist = max(query.query_max_dist, surface.depth + dx)
        first = surface.stencil is None
        if first:
            surface.previous_poses = tx.empty_like(state.body_q)
            surface.dirty = tx.empty(1, dtype=int, device=device)
            surface.stencil = tx.empty(n, dtype=tx.vec4, device=device)
        tx.launch(_track_poses, 1, inputs=[state.body_q, surface.previous_poses, surface.dirty, int(first)],
                  device=device)
        tx.launch(_update_stencil, n, inputs=[surface.stencil, surface.dirty, size, surface.start,
                                              dx, surface.depth, query, state.body_q, state.body_qd], device=device)
        tx.launch(_mirror, n, inputs=[dst, src, size, surface.stencil, -surface.iso], device=device)
    else:
        src, dst = dst, src
    tx.launch(_redistance, n, inputs=[src, dst, size, dx, 0.0], device=device)
    return dst
