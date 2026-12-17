"""Selected rays against shared local geometry and borrowed endpoint poses."""

import tyx as tx
from tyx import intersect_ray_triangle

from ._tyx_raycast_kernels import cast_patches

_MISS = float("inf")


@tx.func
def rotate(q: tx.vec4f, v: tx.vec3f) -> tx.vec3f:
    axis = tx.vec3f(q[0], q[1], q[2])
    return v + 2.0 * tx.cross(axis, tx.cross(axis, v) + q[3] * v)


@tx.func(inline=True)
def mesh_query_cpu(
    origin: tx.vec3f, direction: tx.vec3f, geom: tx.ndarray(tx.f32, 2),
    begin: tx.i32, end: tx.i32,
):
    distance = 3.402823466e38
    normal = tx.vec3f(0.0, 0.0, 0.0)
    found = False
    for i in range(begin, end):
        a = tx.vec3f(geom[i, 0], geom[i, 1], geom[i, 2])
        b = tx.vec3f(geom[i, 3], geom[i, 4], geom[i, 5])
        c = tx.vec3f(geom[i, 6], geom[i, 7], geom[i, 8])
        hit = intersect_ray_triangle(origin, direction, a, b, c)
        if hit.result and hit.t < distance:
            distance = hit.t
            normal = hit.normal
            found = True
    return found, distance, normal


def _query_kernel(cpu):
    handle_dtype = tx.i32 if cpu else tx.u64

    @tx.kernel(gradient="unsupported")
    def cast_selected(
        selected: tx.Array[tx.i32],
        count: tx.Array[tx.i32],
        gate: tx.Array[tx.i32],
        native_error: tx.Array[tx.i32],
        bodies: tx.Array[tx.i32],
        local_pose: tx.ndarray(tx.f32, 2),
        ranges: tx.ndarray(tx.i32, 2),
        handles: tx.Array[handle_dtype],
        tags: tx.ndarray(tx.i32, 2),
        geom: tx.ndarray(tx.f32, 2),
        positions: tx.ndarray(tx.f32, 3),
        rotations: tx.ndarray(tx.f32, 3),
        origins: tx.ndarray(tx.f32, 3),
        directions: tx.ndarray(tx.f32, 3),
        labels: tx.Array[tx.i32],
        hits: tx.ndarray(tx.f32, 2),
        errors: tx.Array[tx.i32],
        rows: tx.i32,
        ray_count: tx.i32,
        near: tx.f32,
        far: tx.f32,
    ):
        for i in tx.range(rows * ray_count):
            if gate[0] == 0 and native_error[0] == 0:
                row, ray = i // ray_count, i % ray_count
                if row < count[0]:
                    world = selected[row]
                    if world < 0 or world >= positions.shape[0]:
                        tx.atomic_or(errors[0], 1)
                    else:
                        origin = tx.vec3f(
                            origins[row, ray, 0], origins[row, ray, 1], origins[row, ray, 2]
                        )
                        direction = tx.vec3f(
                            directions[row, ray, 0], directions[row, ray, 1], directions[row, ray, 2]
                        )
                        valid = True
                        for j in range(3):
                            if not tx.isfinite(origin[j]) or not tx.isfinite(direction[j]):
                                valid = False
                        if tx.abs(tx.dot(direction, direction) - 1.0) > 1.0e-5:
                            valid = False
                        if not valid:
                            tx.atomic_or(errors[0], 1)
                        else:
                            best, label = far, -1
                            normal = tx.vec3f(0.0, 0.0, 0.0)
                            for shape in range(bodies.shape[0]):
                                body = bodies[shape]
                                q = tx.vec4f(
                                    -rotations[world, body, 1],
                                    -rotations[world, body, 2],
                                    -rotations[world, body, 3],
                                    rotations[world, body, 0],
                                )
                                lq = tx.vec4f(
                                    -local_pose[shape, 3],
                                    -local_pose[shape, 4],
                                    -local_pose[shape, 5],
                                    local_pose[shape, 6],
                                )
                                offset = tx.vec3f(
                                    positions[world, body, 0],
                                    positions[world, body, 1],
                                    positions[world, body, 2],
                                )
                                lp = tx.vec3f(
                                    local_pose[shape, 0], local_pose[shape, 1], local_pose[shape, 2]
                                )
                                o = rotate(lq, rotate(q, origin - offset) - lp)
                                d = rotate(lq, rotate(q, direction))
                                found = -1
                                hit = tx.vec4f(0.0, 0.0, 0.0, 0.0)
                                clipped = o + near * d
                                safe = True
                                for j in range(3):
                                    if (
                                        not tx.isfinite(o[j])
                                        or not tx.isfinite(d[j])
                                        or not tx.isfinite(clipped[j])
                                    ):
                                        safe = False
                                if tx.static(cpu):
                                    has_mesh = handles[shape] != 0
                                else:
                                    has_mesh = handles[shape] != tx.u64(0)
                                if not safe:
                                    tx.atomic_or(errors[0], 1)
                                elif has_mesh:
                                    if tx.static(cpu):
                                        mesh_found, mesh_distance, n = mesh_query_cpu(
                                            clipped, d, geom, ranges[shape, 0], ranges[shape, 1]
                                        )
                                    else:
                                        mesh_hit = tx.mesh_query_ray(
                                            handles[shape], clipped, d, 3.402823466e38
                                        )
                                        mesh_found, mesh_distance, n = (
                                            mesh_hit.result, mesh_hit.t, mesh_hit.normal
                                        )
                                    if mesh_found and mesh_distance + near <= far:
                                        found = shape
                                        if tx.dot(n, d) > 0.0:
                                            n = -n
                                        hit = tx.vec4f(mesh_distance + near, n[0], n[1], n[2])
                                else:
                                    found, hit = cast_patches(
                                        o, d, near, far, tags, geom, ranges[shape, 0], ranges[shape, 1]
                                    )
                                if found == -2:
                                    tx.atomic_or(errors[0], 1)
                                elif found >= 0 and (label < 0 or hit[0] < best):
                                    best, label = hit[0], shape
                                    n = tx.vec3f(hit[1], hit[2], hit[3])
                                    q = tx.vec4f(-q[0], -q[1], -q[2], q[3])
                                    lq = tx.vec4f(-lq[0], -lq[1], -lq[2], lq[3])
                                    normal = rotate(q, rotate(lq, n))
                                    # Prepared observations use one ray-facing policy for every surface.
                                    if tx.dot(normal, direction) > 0.0:
                                        normal = -normal
                                    if not tx.isfinite(best):
                                        tx.atomic_or(errors[0], 1)
                                    for j in range(3):
                                        if not tx.isfinite(normal[j]):
                                            tx.atomic_or(errors[0], 1)
                            labels[i] = label
                            hits[i, 0] = best if label >= 0 else _MISS
                            for j in range(3):
                                hits[i, j + 1] = normal[j]
    return cast_selected


query = _query_kernel(cpu=False)
query_cpu = _query_kernel(cpu=True)
