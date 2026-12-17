"""Gather endpoint transforms directly into TYX MPM collider storage."""

import tyx as tx


@tx.kernel(gradient="unsupported")
def gather_colliders(
    position: tx.Array[tx.f32],
    rotation: tx.Array[tx.f32],
    indices: tx.Array[tx.i32],
    y_up: tx.i32,
    scale: tx.f64,
    poses: tx.Array[tx.f32],
):
    for i in tx.range(indices.shape[0]):
        b = indices[i]
        w = rotation[4 * b]
        x = rotation[4 * b + 1]
        y = rotation[4 * b + 2]
        z = rotation[4 * b + 3]
        poses[7 * i] = position[3 * b]
        if y_up != 0:
            # Left multiply by +90 degrees about X. Use the same rounding as
            # the FP32 sums and FP64 scale in the original host conversion.
            poses[7 * i + 1] = -position[3 * b + 2]
            poses[7 * i + 2] = position[3 * b + 1]
            poses[7 * i + 3] = tx.cast_f32((w + x) * scale)
            poses[7 * i + 4] = tx.cast_f32((y - z) * scale)
            poses[7 * i + 5] = tx.cast_f32((y + z) * scale)
            poses[7 * i + 6] = tx.cast_f32((w - x) * scale)
        else:
            poses[7 * i + 1] = position[3 * b + 1]
            poses[7 * i + 2] = position[3 * b + 2]
            poses[7 * i + 3] = x
            poses[7 * i + 4] = y
            poses[7 * i + 5] = z
            poses[7 * i + 6] = w
