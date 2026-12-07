"""FP32 zero-restitution normal response to an admitted COM sphere contact packet."""

import tyx as tx

from ._tyx_numeric import _add, _div, _mul


@tx.kernel
def respond_com_spheres(
    count: tx.i32,
    dt: tx.f32,
    position: tx.ndarray(tx.f32, 2),
    velocity: tx.ndarray(tx.f32, 2),
    inverse_mass: tx.ndarray(tx.f32, 1),
    normal: tx.ndarray(tx.f32, 2),
    point: tx.ndarray(tx.f32, 2),
    stabilized: tx.ndarray(tx.f32, 2),
    next_position: tx.ndarray(tx.f32, 2),
    next_velocity: tx.ndarray(tx.f32, 2),
    impulse: tx.ndarray(tx.f32, 2),
    effort: tx.ndarray(tx.f32, 2),
    correction: tx.ndarray(tx.f32, 2),
    failed: tx.ndarray(tx.i32, 1),
):
    for i in tx.range(count):
        vn = 0.0
        norm2 = 0.0
        for axis in tx.static_range(3):
            vn = _add(vn, _mul(velocity[i, axis], normal[i, axis]))
            norm2 = _add(norm2, _mul(normal[i, axis], normal[i, axis]))
        scale = 0.0
        weight = _mul(inverse_mass[i], norm2)
        if weight <= 0.0 or not tx.isfinite(weight) or not tx.isfinite(vn):
            failed[i] = 1
        elif vn < 0.0:
            scale = _div(-vn, weight)
        for axis in tx.static_range(3):
            impulse[i, axis] = _mul(scale, normal[i, axis])
            next_velocity[i, axis] = _add(
                velocity[i, axis], _mul(inverse_mass[i], impulse[i, axis])
            )
            next_position[i, axis] = stabilized[i, axis]
            correction[i, axis] = _add(stabilized[i, axis], -position[i, axis])
            effort[i, axis] = _div(impulse[i, axis], dt)
        # Packet point is consumed directly; no shape intersection or second query.
        rx = _add(point[i, 0], -stabilized[i, 0])
        ry = _add(point[i, 1], -stabilized[i, 1])
        rz = _add(point[i, 2], -stabilized[i, 2])
        impulse[i, 3] = _add(_mul(ry, impulse[i, 2]), -_mul(rz, impulse[i, 1]))
        impulse[i, 4] = _add(_mul(rz, impulse[i, 0]), -_mul(rx, impulse[i, 2]))
        impulse[i, 5] = _add(_mul(rx, impulse[i, 1]), -_mul(ry, impulse[i, 0]))
        for axis in tx.static_range(3):
            effort[i, axis + 3] = _div(impulse[i, axis + 3], dt)
            # This bounded solver admits no spin or eccentric normal torque.
            if impulse[i, axis + 3] != 0.0:
                failed[i] = 1
            if (
                not tx.isfinite(next_position[i, axis])
                or not tx.isfinite(next_velocity[i, axis])
                or not tx.isfinite(correction[i, axis])
                or not tx.isfinite(impulse[i, axis])
                or not tx.isfinite(effort[i, axis])
                or not tx.isfinite(effort[i, axis + 3])
            ):
                failed[i] = 1
