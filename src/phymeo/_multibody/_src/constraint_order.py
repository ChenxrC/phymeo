"""Cooperative, stable ordering of native dense rows before FP32 reductions."""

import tyx as tx
from tyx.compat import warp as wp

from .types import ConeType, ConstraintType

_WIDTH = 256
# Leave register headroom for the wide kernel's 16-column Jacobian tile.
_WIDE = 768
_Strip = tx.vector(16, tx.f32)
_PYRAMID = int(ConstraintType.CONTACT_PYRAMIDAL)
_CONTACT = int(ConstraintType.CONTACT_FRICTIONLESS)
_FRICTION = int(ConstraintType.FRICTION_DOF)
_LIMIT = int(ConstraintType.LIMIT_JOINT)


def _make_order(width):
    @tx.kernel(schedule=tx.GpuSchedule(block_dim=width, grid_stride=False), gradient="unsupported")
    def _order(
        nefc: tx.Array[tx.i32], kind: tx.ndarray(tx.i32, 2), ids: tx.ndarray(tx.i32, 2),
        geom: tx.Array[tx.i32], point: tx.Array[tx.f32], address: tx.ndarray(tx.i32, 2),
        jac: tx.ndarray(tx.f32, 3), pos: tx.ndarray(tx.f32, 2), margin: tx.ndarray(tx.f32, 2),
        diag: tx.ndarray(tx.f32, 2), vel: tx.ndarray(tx.f32, 2), aref: tx.ndarray(tx.f32, 2),
        loss: tx.ndarray(tx.f32, 2), jqvel: tx.ndarray(tx.f32, 2),
    ):
        # One block owns one world. All lanes, even inactive ones, reach each barrier.
        for thread in tx.range(nefc.shape[0] * tx.static(width)):
            w = thread // tx.static(width)
            lane = tx.block_lane()
            n = nefc[w]
            types = tx.block_local(tx.i32, tx.static(width))
            first = tx.block_local(tx.i32, tx.static(width))
            second = tx.block_local(tx.i32, tx.static(width))
            x = tx.block_local(tx.f32, tx.static(width))
            y = tx.block_local(tx.f32, tx.static(width))
            z = tx.block_local(tx.f32, tx.static(width))
            span = tx.block_local(tx.i32, tx.static(width))
            dest = tx.block_local(tx.i32, tx.static(width))
            if n > 1 and n <= tx.static(width) and n <= ids.shape[1]:
                t = 0
                idx = 0
                if lane < n:
                    t = kind[w, lane]
                    idx = ids[w, lane]
                    types[lane] = t
                    span[lane] = 1
                    if t == _PYRAMID and lane + 3 < n:
                        # Four equal pyramid rows have the same sort key. Other
                        # dimensions and trailing lanes are handled individually.
                        if (ids[w, lane + 1] == idx and ids[w, lane + 2] == idx
                                and ids[w, lane + 3] == idx and kind[w, lane + 3] == t):
                            span[lane] = 4
                    first[lane] = idx
                    if t == _PYRAMID or t == _CONTACT:
                        first[lane] = geom[2 * idx]
                        second[lane] = geom[2 * idx + 1]
                        x[lane] = point[3 * idx]
                        y[lane] = point[3 * idx + 1]
                        z[lane] = point[3 * idx + 2]
                tx.sync_threads()
                # Rank within the original contiguous type run. Original row breaks
                # ties, so the lanes of one pyramid retain their physical directions.
                target = lane
                contact = t == _PYRAMID or t == _CONTACT
                if lane < n and (contact or t == _FRICTION or t == _LIMIT):
                    j = 0
                    while j < n:
                        count = span[j]
                        if types[j] != t:
                            if j > lane:
                                break
                            target = lane
                        else:
                            before = j < lane
                            if first[j] != first[lane]:
                                before = first[j] < first[lane]
                            elif contact:
                                if second[j] != second[lane]:
                                    before = second[j] < second[lane]
                                elif x[j] != x[lane]:
                                    before = x[j] < x[lane]
                                elif y[j] != y[lane]:
                                    before = y[j] < y[lane]
                                elif z[j] != z[lane]:
                                    before = z[j] < z[lane]
                            if before and j > lane:
                                target += count
                            if not before and j < lane:
                                target -= count
                        j += count
                dest[lane] = target
                tx.sync_threads()

                # Only the first lane of each contact remaps the reverse indices.
                leader = contact
                if contact and lane > 0:
                    leader = types[lane - 1] != t or ids[w, lane - 1] != idx
                if leader:
                    for slot in range(address.shape[1]):
                        old = address[idx, slot]
                        if old >= 0 and old < n:
                            address[idx, slot] = dest[old]

                # No aliases between source and destination until the entire block
                # has loaded the original scalars. force and state are solver outputs.
                a = 0.0
                b = 0.0
                c = 0.0
                d = 0.0
                e = 0.0
                f = 0.0
                g = 0.0
                if target != lane:
                    a = pos[w, lane]
                    b = margin[w, lane]
                    c = diag[w, lane]
                    d = vel[w, lane]
                    e = aref[w, lane]
                    f = loss[w, lane]
                    g = jqvel[w, lane]
                tx.sync_threads()
                if target != lane:
                    ids[w, target] = idx
                    pos[w, target] = a
                    margin[w, target] = b
                    diag[w, target] = c
                    vel[w, target] = d
                    aref[w, target] = e
                    loss[w, target] = f
                    jqvel[w, target] = g

                if tx.static(width > 256):
                    # Coalesce adjacent columns, staging sixteen row strips in
                    # registers before the block starts scattering this tile.
                    strip = tx.static(width) // 16
                    start = lane // 16
                    for block in range((jac.shape[2] + 15) // 16):
                        col = block * 16 + lane % 16
                        values = _Strip(
                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        )
                        for part in tx.static_range(16):
                            r = start + part * strip
                            if r < n and col < jac.shape[2] and dest[r] != r:
                                values[part] = jac[w, r, col]
                        tx.sync_threads()
                        for part in tx.static_range(16):
                            r = start + part * strip
                            if r < n and col < jac.shape[2] and dest[r] != r:
                                jac[w, dest[r], col] = values[part]
                else:
                    # Each pass covers whole columns of J, including their permutations.
                    cols = tx.static(width) // n
                    row = lane // cols
                    for block in range((jac.shape[2] + cols - 1) // cols):
                        col = block * cols + lane % cols
                        value = 0.0
                        if row < n and col < jac.shape[2] and dest[row] != row:
                            value = jac[w, row, col]
                        tx.sync_threads()
                        if row < n and col < jac.shape[2] and dest[row] != row:
                            jac[w, dest[row], col] = value

    return _order


_small = _make_order(_WIDTH)
_medium = _make_order(512)
_wide = _make_order(_WIDE)


@tx.func(inline=True)
def _move(
    lane: tx.i32, w: tx.i32, n: tx.i32, dest: tx.ndarray(tx.i32, 2),
    tmp: tx.ndarray(tx.f32, 2), field: tx.ndarray(tx.f32, 2),
):
    i = lane
    while i < n:
        tmp[w, i] = field[w, i]
        i += _WIDTH
    tx.sync_threads()
    i = lane
    while i < n:
        field[w, dest[w, i]] = tmp[w, i]
        i += _WIDTH
    tx.sync_threads()


# Large worlds use global scratch for one permutation and one column at a
# time. No row-count readback, additional J matrix or change of graph shape.
@tx.kernel(schedule=tx.GpuSchedule(block_dim=_WIDTH, grid_stride=False), gradient="unsupported")
def _order_large(
    nefc: tx.Array[tx.i32], kind: tx.ndarray(tx.i32, 2), ids: tx.ndarray(tx.i32, 2),
    geom: tx.Array[tx.i32], point: tx.Array[tx.f32], address: tx.ndarray(tx.i32, 2),
    jac: tx.ndarray(tx.f32, 3), pos: tx.ndarray(tx.f32, 2), margin: tx.ndarray(tx.f32, 2),
    diag: tx.ndarray(tx.f32, 2), vel: tx.ndarray(tx.f32, 2), aref: tx.ndarray(tx.f32, 2),
    loss: tx.ndarray(tx.f32, 2), jqvel: tx.ndarray(tx.f32, 2),
    dest: tx.ndarray(tx.i32, 2), saved: tx.ndarray(tx.i32, 2), tmp: tx.ndarray(tx.f32, 2),
):
    for thread in tx.range(nefc.shape[0] * _WIDTH):
        w = thread // _WIDTH
        lane = tx.block_lane()
        n = nefc[w]
        if n > _WIDE and n <= ids.shape[1]:
            i = lane
            while i < n:
                t = kind[w, i]
                idx = ids[w, i]
                saved[w, i] = idx
                contact = t == _PYRAMID or t == _CONTACT
                target = i
                if contact or t == _FRICTION or t == _LIMIT:
                    for j in range(n):
                        if kind[w, j] != t:
                            if j > i:
                                break
                            target = i
                        else:
                            other = ids[w, j]
                            before = j < i
                            if contact:
                                if geom[2 * other] != geom[2 * idx]:
                                    before = geom[2 * other] < geom[2 * idx]
                                elif geom[2 * other + 1] != geom[2 * idx + 1]:
                                    before = geom[2 * other + 1] < geom[2 * idx + 1]
                                else:
                                    for k in range(3):
                                        if point[3 * other + k] != point[3 * idx + k]:
                                            before = point[3 * other + k] < point[3 * idx + k]
                                            break
                            elif other != idx:
                                before = other < idx
                            if before and j > i:
                                target += 1
                            if not before and j < i:
                                target -= 1
                dest[w, i] = target
                i += _WIDTH
            tx.sync_threads()
            i = lane
            while i < n:
                idx = saved[w, i]
                ids[w, dest[w, i]] = idx
                t = kind[w, i]
                leader = t == _PYRAMID or t == _CONTACT
                if leader and i > 0:
                    leader = kind[w, i - 1] != t or saved[w, i - 1] != idx
                if leader:
                    for slot in range(address.shape[1]):
                        old = address[idx, slot]
                        if old >= 0 and old < n:
                            address[idx, slot] = dest[w, old]
                i += _WIDTH
            _move(lane, w, n, dest, tmp, pos)
            _move(lane, w, n, dest, tmp, margin)
            _move(lane, w, n, dest, tmp, diag)
            _move(lane, w, n, dest, tmp, vel)
            _move(lane, w, n, dest, tmp, aref)
            _move(lane, w, n, dest, tmp, loss)
            _move(lane, w, n, dest, tmp, jqvel)
            for col in range(jac.shape[2]):
                i = lane
                while i < n:
                    tmp[w, i] = jac[w, i, col]
                    i += _WIDTH
                tx.sync_threads()
                i = lane
                while i < n:
                    jac[w, dest[w, i], col] = tmp[w, i]
                    i += _WIDTH
                tx.sync_threads()


def prepare_order(m, d):
    if m.is_sparse or m.opt.cone != ConeType.PYRAMIDAL:
        raise ValueError("sort_constraints requires a dense Jacobian and a pyramidal cone")
    if d.njmax < 2:
        return None
    e, c = d.efc, d.contact
    args = (
        d.nefc, e.type, e.id, c.geom.view(tx.i32).flatten(), c.pos.view(tx.f32).flatten(),
        c.efc_address, e.J, e.pos, e.margin, e.D, e.vel, e.aref, e.frictionloss, e.Jqvel,
    )
    kernel = _small if d.njmax <= _WIDTH else (_medium if d.njmax <= 512 else _wide)
    plan = kernel.prepare_cuda(*args)
    if d.njmax <= _WIDE:
        return (plan,)
    scratch = tuple(tx.empty(e.id.shape, dtype=t, device=e.id.device) for t in (tx.i32, tx.i32, tx.f32))
    return plan, _order_large.prepare_cuda(*args, *scratch)


def order_dense_rows(order, d):
    stream = wp.get_stream()
    for plan in order:
        plan.launch(stream=stream)
