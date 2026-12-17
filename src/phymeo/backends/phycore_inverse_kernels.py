"""Compact native RNE input and force projection on the simulation device."""

import tyx as tx


@tx.func
def _rotate(q: tx.vec4f, value: tx.vec3f) -> tx.vec3f:
    """Rotate a vector using the XYZW quaternion assembled by transform_free."""
    axis = tx.vec3f(q[0], q[1], q[2])
    return value + 2.0 * tx.cross(axis, tx.cross(axis, value) + q[3] * value)


@tx.kernel(gradient="unsupported")
def gather_rows(source: tx.Array[tx.f32], selected: tx.Array[tx.i32], error: tx.Array[tx.i32],
                target: tx.Array[tx.f32], width: tx.i32, rows: tx.i32):
    for i in tx.range(rows * width):
        row = i // width
        # The native RNE runs only over valid memory even for a rejected selector.
        world = 0
        if error[0] == 0:
            world = selected[row]
            if world < 0 or world >= source.shape[0] // width:
                tx.atomic_or(error[0], 8)
                world = 0
        target[i] = source[world * width + i % width]


@tx.kernel(gradient="unsupported")
def expand_acceleration(source: tx.Array[tx.f32], columns: tx.Array[tx.i32],
                        error: tx.Array[tx.i32], target: tx.Array[tx.f32],
                        nv: tx.i32, rows: tx.i32):
    for i in tx.range(rows * columns.shape[0]):
        lane = columns[i % columns.shape[0]]
        value = source[i]
        if not tx.isfinite(value) or (lane < 0 and value != 0.0):
            tx.atomic_or(error[0], 8)
        elif lane >= 0:
            target[(i // columns.shape[0]) * nv + lane] = value


@tx.func
def _vector(array: tx.Array[tx.f32], start: tx.i32) -> tx.vec3f:
    return tx.vec3f(array[start], array[start + 1], array[start + 2])


@tx.kernel(gradient="unsupported")
def transform_free(qpos: tx.Array[tx.f32], velocity: tx.Array[tx.f32],
                   com: tx.Array[tx.f32], free: tx.ndarray(tx.i32, 2),
                   values: tx.Array[tx.f32], nq: tx.i32, nv: tx.i32, rows: tx.i32,
                   force: tx.i32):
    for i in tx.range(rows * free.shape[0]):
        row, entry = i // free.shape[0], i % free.shape[0]
        qi = row * nq + free[entry, 0] + 3
        vi = row * nv + free[entry, 1]
        q = tx.vec4f(qpos[qi + 1], qpos[qi + 2], qpos[qi + 3], qpos[qi])
        r = _rotate(q, _vector(com, free[entry, 2] * 3))
        linear = _vector(values, vi)
        angular = _vector(values, vi + 3)
        if force == 0:
            omega = _rotate(q, _vector(velocity, vi + 3))
            linear = linear - tx.cross(angular, r) - tx.cross(omega, tx.cross(omega, r))
            angular = _rotate(tx.vec4f(-q[0], -q[1], -q[2], q[3]), angular)
        else:
            angular = _rotate(q, angular) - tx.cross(r, linear)
        for component in range(3):
            values[vi + component] = linear[component]
            values[vi + component + 3] = angular[component]


@tx.kernel(gradient="unsupported")
def add_armature(acceleration: tx.Array[tx.f32], armature: tx.Array[tx.f32],
                 force: tx.Array[tx.f32], nv: tx.i32, rows: tx.i32):
    for i in tx.range(rows * nv):
        force[i] = force[i] + acceleration[i] * armature[i % nv]


@tx.kernel(gradient="unsupported")
def stage_force(source: tx.Array[tx.f32], columns: tx.Array[tx.i32],
                target: tx.Array[tx.f32], error: tx.Array[tx.i32], nv: tx.i32, rows: tx.i32):
    for i in tx.range(rows * columns.shape[0]):
        lane = columns[i % columns.shape[0]]
        value = 0.0
        if lane >= 0:
            value = source[(i // columns.shape[0]) * nv + lane]
        if not tx.isfinite(value):
            tx.atomic_or(error[0], 8)
        target[i] = value


@tx.kernel(gradient="unsupported")
def publish_force(source: tx.Array[tx.f32], target: tx.Array[tx.f32],
                  error: tx.Array[tx.i32], native_error: tx.Array[tx.i32], count: tx.i32):
    for i in tx.range(count):
        if error[0] == 0 and native_error[0] == 0:
            target[i] = source[i]
