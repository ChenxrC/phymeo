"""Uniform hash grid on the selected TYX backend. Bucket aliases are checked by cell."""

import tyx as tx


@tx.func
def bucket(x: tx.i32, y: tx.i32, z: tx.i32, mask: tx.i32) -> tx.i32:
    return (73*x + 307*y + 997*z) & mask


@tx.kernel
def clear(n: tx.i32, counts: tx.ndarray(tx.i32, 1)):
    for i in tx.range(n):
        counts[i] = 0


@tx.kernel
def bin_particles(n: tx.i32, mask: tx.i32, inv_width: tx.f32, x: tx.ndarray(tx.f32, 2),
                  cells: tx.ndarray(tx.i32, 2), ranks: tx.ndarray(tx.i32, 1),
                  counts: tx.ndarray(tx.i32, 1)):
    for i in tx.range(n):
        for axis in tx.static_range(3):
            # Saturating large coordinates only merges cells (more false positives).
            scaled = tx.max(-262144.0, tx.min(262144.0, x[i, axis] * inv_width))
            cells[i, axis] = tx.floor_i32(scaled)
        key = bucket(cells[i, 0], cells[i, 1], cells[i, 2], mask)
        slot = tx.atomic_add(counts[key], 1)
        ranks[i] = slot


@tx.kernel
def scatter(n: tx.i32, mask: tx.i32, cells: tx.ndarray(tx.i32, 2), starts: tx.ndarray(tx.i32, 1),
            ranks: tx.ndarray(tx.i32, 1), members: tx.ndarray(tx.i32, 1)):
    for i in tx.range(n):
        key = bucket(cells[i, 0], cells[i, 1], cells[i, 2], mask)
        members[starts[key] + ranks[i]] = i


@tx.kernel
def neighbors(n: tx.i32, mask: tx.i32, cells: tx.ndarray(tx.i32, 2), starts: tx.ndarray(tx.i32, 1),
              members: tx.ndarray(tx.i32, 1), radii: tx.ndarray(tx.f32, 1), emit: tx.i32,
              offsets: tx.ndarray(tx.i32, 1), sizes: tx.ndarray(tx.i32, 1),
              pairs: tx.ndarray(tx.i32, 2)):
    for i in tx.range(n):
        found = 0
        for direction in range(27):
            x = cells[i, 0] + direction % 3 - 1
            y = cells[i, 1] + (direction // 3) % 3 - 1
            z = cells[i, 2] + direction // 9 - 1
            key = bucket(x, y, z, mask)
            for k in range(starts[key], starts[key + 1]):
                j = members[k]
                if j > i and (radii[i] > 0.0 or radii[j] > 0.0):
                    if cells[j, 0] == x and cells[j, 1] == y and cells[j, 2] == z:
                        if emit != 0:
                            pairs[offsets[i] + found, 0] = i
                            pairs[offsets[i] + found, 1] = j
                        found = found + 1
        sizes[i] = found
