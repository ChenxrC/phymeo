"""Device validation for a smooth fixed-tree step that defers host publication."""

import tyx as tx


@tx.func
def same_scalar_bits(left: tx.f32, right: tx.f32) -> tx.i32:
    # Paired transmission and activation receipts bind identical raw FP32 bytes.
    # atan2 at the negative x-axis distinguishes signed zero on both backends.
    return (
        1 if left == right and (left != 0.0 or tx.atan2(left, -1.0) == tx.atan2(right, -1.0)) else 0
    )


@tx.kernel
def validate_candidate(
    count: tx.i32,
    nq: tx.i32,
    nv: tx.i32,
    na: tx.i32,
    nu: tx.i32,
    nbody: tx.i32,
    transmission: tx.i32,
    h: tx.f32,
    q: tx.ndarray(tx.f32, 2),
    v: tx.ndarray(tx.f32, 2),
    act: tx.ndarray(tx.f32, 2),
    clock: tx.ndarray(tx.f32, 2),
    q1: tx.ndarray(tx.f32, 2),
    v1: tx.ndarray(tx.f32, 2),
    act1: tx.ndarray(tx.f32, 2),
    clock1: tx.ndarray(tx.f32, 2),
    old_meta: tx.ndarray(tx.i32, 2),
    meta: tx.ndarray(tx.i32, 2),
    eq: tx.ndarray(tx.f32, 2),
    ev: tx.ndarray(tx.f32, 2),
    ea: tx.ndarray(tx.f32, 2),
    ec: tx.ndarray(tx.f32, 2),
    acc: tx.ndarray(tx.f32, 2),
    integration: tx.ndarray(tx.f32, 2),
    actuator: tx.ndarray(tx.f32, 2),
    constraint: tx.ndarray(tx.f32, 2),
    bias: tx.ndarray(tx.f32, 2),
    passive: tx.ndarray(tx.f32, 2),
    applied: tx.ndarray(tx.f32, 2),
    mass: tx.ndarray(tx.f32, 3),
    motion: tx.ndarray(tx.f32, 4),
    rotation: tx.ndarray(tx.f32, 4),
    jacobian: tx.ndarray(tx.f32, 4),
    rows: tx.ndarray(tx.f32, 2),
    derivative: tx.ndarray(tx.f32, 2),
    integrated: tx.ndarray(tx.f32, 2),
    actors: tx.ndarray(tx.f32, 3),
    transmissions: tx.ndarray(tx.f32, 3),
    status: tx.ndarray(tx.i32, 1),
):
    for w in tx.range(count):
        if status[w] == 0:
            inputs_ok = 1
            finite = 1
            fields_match = 1
            for i in range(nq):
                if eq[w, i] != q[w, i]:
                    inputs_ok = 0
                if not tx.isfinite(q1[w, i]):
                    finite = 0
            for i in range(nv):
                if ev[w, i] != v[w, i]:
                    inputs_ok = 0
                if (
                    not tx.isfinite(v1[w, i])
                    or not tx.isfinite(acc[w, i])
                    or not tx.isfinite(integration[w, i])
                    or not tx.isfinite(actuator[w, i])
                    or not tx.isfinite(constraint[w, i])
                    or not tx.isfinite(bias[w, i])
                    or not tx.isfinite(passive[w, i])
                    or not tx.isfinite(applied[w, i])
                ):
                    finite = 0
                for j in range(nv):
                    if not tx.isfinite(mass[w, i, j]):
                        finite = 0
            for i in range(na):
                if ea[w, i] != act[w, i]:
                    inputs_ok = 0
                if (
                    not tx.isfinite(act1[w, i])
                    or not tx.isfinite(derivative[w, i])
                    or not tx.isfinite(integrated[w, i])
                ):
                    finite = 0
            for b in range(nbody):
                for i in range(3):
                    if not tx.isfinite(motion[w, b, 0, i]) or not tx.isfinite(motion[w, b, 5, i]):
                        finite = 0
                    for j in range(3):
                        if not tx.isfinite(rotation[w, b, i, j]):
                            finite = 0
                for i in range(6):
                    for j in range(nv):
                        if not tx.isfinite(jacobian[w, b, i, j]):
                            finite = 0
            for i in range(20):
                if not tx.isfinite(rows[w, i]):
                    finite = 0
            for a in range(nu):
                if na > 0:
                    for k in range(4):
                        if not tx.isfinite(actors[w, a, k]):
                            finite = 0
                if transmission != 0:
                    for k in range(3):
                        if not tx.isfinite(transmissions[w, a, k]):
                            finite = 0
                    if na > 0 and (
                        same_scalar_bits(transmissions[w, a, 0], actors[w, a, 0]) == 0
                        or same_scalar_bits(transmissions[w, a, 1], actors[w, a, 2]) == 0
                        or same_scalar_bits(transmissions[w, a, 2], actors[w, a, 3]) == 0
                    ):
                        fields_match = 0
            increment = h - clock[w, 1]
            total = clock[w, 0] + increment
            compensation = (total - clock[w, 0]) - increment
            tick = old_meta[w, 2]
            if inputs_ok == 0:
                status[w] = -1
            elif (
                ec[w, 0] != clock[w, 0]
                or ec[w, 1] != clock[w, 1]
                or ec[w, 2] != total
                or ec[w, 3] != compensation
                or clock1[w, 0] != total
                or clock1[w, 1] != compensation
                or total <= clock[w, 0]
            ):
                status[w] = -2
            elif finite == 0:
                status[w] = -3
            elif fields_match == 0:
                status[w] = -5
            elif (
                meta[w, 0] != 1
                or meta[w, 1] != tick
                or tick < 0
                or tick >= 2147483647
                or meta[w, 2] <= 0
                or meta[w, 2] - 1 != tick
                or meta[w, 3] != 0
                or meta[w, 4] != 0
                or meta[w, 5] != 0
                or rows[w, 0] != 0.0
            ):
                status[w] = -4
            # The maintenance backend performs FP32 arithmetic. When corrected
            # FP32 clocks compare equal, let the host resolve the rare tie using
            # the public FP64 clock rule. Carry any later publication diagnostic.
            if (
                status[w] != -1
                and status[w] != -2
                and total - compensation <= clock[w, 0] - clock[w, 1]
            ):
                status[w] = status[w] - 10
            if status[w] == 0:
                # One compact word proves both success and the accepted revision;
                # even the maximum signed tick is representable here.
                status[w] = meta[w, 2]
        else:
            # Separate producer errors from publication codes and valid ticks.
            status[w] = -100 - status[w]
