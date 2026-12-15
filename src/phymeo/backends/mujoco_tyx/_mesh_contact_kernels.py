# Copyright 2026 Phymeo contributors. Apache-2.0; see LICENSE and NOTICE.
# Frame, material and impedance semantics follow MuJoCo 3.3.7.
"""Device assembly for zero-margin single-point convex and native box contacts."""

import tyx as tx

from ._mesh_query_kernels import sum_error
from ._two_lane import add_hi, add_lo, div_hi, div_lo, mul_hi, mul_lo, sqrt_hi, sqrt_lo


@tx.kernel
def prepare_boxes(
    worlds: tx.i32,
    nb: tx.i32,
    capacity: tx.i32,
    box_map: tx.ndarray(tx.i32, 1),
    positions: tx.ndarray(tx.f32, 3),
    rotations: tx.ndarray(tx.f32, 4),
    motion: tx.ndarray(tx.f32, 4),
    box_rotation: tx.ndarray(tx.f32, 4),
    counts: tx.ndarray(tx.i32, 1),
    eligible: tx.ndarray(tx.i32, 1),
    status: tx.ndarray(tx.i32, 1),
):
    for w in tx.range(worlds):
        counts[w] = 0
        status[w] = 0
        for row in range(capacity):
            eligible[w * capacity + row] = 0
        for b in range(nb):
            g = box_map[b]
            for i in range(3):
                motion[w, b, 0, i] = positions[w, g, i]
                for j in range(3):
                    box_rotation[w, b, i, j] = rotations[w, g, i, j]


@tx.kernel
def compact_contacts(
    worlds: tx.i32,
    ngeom: tx.i32,
    qcap: tx.i32,
    cap: tx.i32,
    boxslots: tx.i32,
    kinds: tx.ndarray(tx.i32, 2),
    qcounts: tx.ndarray(tx.i32, 1),
    qpairs: tx.ndarray(tx.i32, 2),
    gap: tx.ndarray(tx.f32, 2),
    normal: tx.ndarray(tx.f32, 2),
    corrected: tx.ndarray(tx.i32, 1),
    feature_axis: tx.ndarray(tx.f32, 3),
    surface: tx.ndarray(tx.f32, 3),
    surface_low: tx.ndarray(tx.f32, 3),
    box_slot_pairs: tx.ndarray(tx.i32, 2),
    raw_boxes: tx.ndarray(tx.f32, 3),
    pairs: tx.ndarray(tx.i32, 2),
    geometry: tx.ndarray(tx.f32, 2),
    point_low: tx.ndarray(tx.f32, 2),
    contact_axis: tx.ndarray(tx.f32, 3),
    counts: tx.ndarray(tx.i32, 1),
    status: tx.ndarray(tx.i32, 1),
):
    for w in tx.range(worlds):
        n = 0
        for i in range(qcounts[w]):
            src = w * qcap + i
            a = qpairs[src, 0] % ngeom
            b = qpairs[src, 1] % ngeom
            if (kinds[a, 0] != 6 or kinds[b, 0] != 6) and gap[src, 0] < 0.0:
                if n < cap:
                    dst = w * cap + n
                    pairs[dst, 0] = a
                    pairs[dst, 1] = b
                    geometry[dst, 0] = gap[src, 0]
                    for k in range(3):
                        a_hi = 0.5 * surface[src, 0, k]
                        b_hi = 0.5 * surface[src, 1, k]
                        total = tx.add_rn(a_hi, b_hi)
                        low = sum_error(a_hi, b_hi, total) + 0.5 * (
                            surface_low[src, 0, k] + surface_low[src, 1, k]
                        )
                        hi = tx.add_rn(total, low)
                        geometry[dst, 1 + k] = hi
                        point_low[dst, k] = sum_error(total, low, hi)
                        geometry[dst, 4 + k] = normal[src, k]
                        contact_axis[dst, k, 0] = normal[src, k]
                        contact_axis[dst, k, 1] = 0.0
                        if corrected[src] == 2:
                            contact_axis[dst, k, 0] = feature_axis[src, k, 0]
                            contact_axis[dst, k, 1] = feature_axis[src, k, 1]
                n = n + 1
        for i in range(boxslots):
            if raw_boxes[w, i, 0] == 1.0 and raw_boxes[w, i, 1] < 0.0:
                if n < cap:
                    dst = w * cap + n
                    pairs[dst, 0] = box_slot_pairs[i, 0]
                    pairs[dst, 1] = box_slot_pairs[i, 1]
                    for k in range(7):
                        geometry[dst, k] = raw_boxes[w, i, 1 + k]
                    for k in range(3):
                        point_low[dst, k] = 0.0
                        contact_axis[dst, k, 0] = raw_boxes[w, i, 5 + k]
                        contact_axis[dst, k, 1] = 0.0
                n = n + 1
        counts[w] = tx.min(n, cap)
        if n > cap:
            status[w] = 1


@tx.kernel
def check_motion(
    worlds: tx.i32,
    nb: tx.i32,
    nv: tx.i32,
    precision: tx.i32,
    com: tx.ndarray(tx.f32, 3),
    com_low: tx.ndarray(tx.f32, 3),
    bj: tx.ndarray(tx.f32, 4),
    bj_low: tx.ndarray(tx.f32, 4),
    qvel: tx.ndarray(tx.f32, 2),
    status: tx.ndarray(tx.i32, 1),
):
    for w in tx.range(worlds):
        for b in range(nb):
            for i in range(3):
                if not tx.isfinite(com[w, b, i]):
                    status[w] = 2
                if precision == 1 and not tx.isfinite(com_low[w, b, i]):
                    status[w] = 2
            for i in range(6):
                for j in range(nv):
                    if not tx.isfinite(bj[w, b, i, j]):
                        status[w] = 2
                    if precision == 1 and not tx.isfinite(bj_low[w, b, i, j]):
                        status[w] = 2
        for j in range(nv):
            if not tx.isfinite(qvel[w, j]):
                status[w] = 2


@tx.kernel
def assemble_contacts(
    total: tx.i32,
    cap: tx.i32,
    nv: tx.i32,
    precision: tx.i32,
    h: tx.f32,
    impratio: tx.f32,
    minimum: tx.f32,
    minimp: tx.f32,
    maximp: tx.f32,
    minmu: tx.f32,
    counts: tx.ndarray(tx.i32, 1),
    kinds: tx.ndarray(tx.i32, 2),
    material_ids: tx.ndarray(tx.i32, 1),
    materials: tx.ndarray(tx.f32, 3),
    material_count: tx.i32,
    pairs: tx.ndarray(tx.i32, 2),
    geometry: tx.ndarray(tx.f32, 2),
    point_low: tx.ndarray(tx.f32, 2),
    com: tx.ndarray(tx.f32, 3),
    com_low: tx.ndarray(tx.f32, 3),
    bj: tx.ndarray(tx.f32, 4),
    bj_low: tx.ndarray(tx.f32, 4),
    qvel: tx.ndarray(tx.f32, 2),
    frame: tx.ndarray(tx.f32, 3),
    frame_low: tx.ndarray(tx.f32, 3),
    contact_axis: tx.ndarray(tx.f32, 3),
    jac: tx.ndarray(tx.f32, 3),
    aref: tx.ndarray(tx.f32, 2),
    D: tx.ndarray(tx.f32, 2),
    R: tx.ndarray(tx.f32, 2),
    friction: tx.ndarray(tx.f32, 2),
    mu: tx.ndarray(tx.f32, 1),
    eligible: tx.ndarray(tx.i32, 1),
    law: tx.ndarray(tx.f32, 2),
    law_low: tx.ndarray(tx.f32, 2),
    status: tx.ndarray(tx.i32, 1),
):
    for r in tx.range(total):
        w = r // cap
        if r % cap < counts[w] and status[w] == 0:
            a = pairs[r, 0]
            b = pairs[r, 1]
            ba = kinds[a, 2]
            bb = kinds[b, 2]
            length = 0.0
            length_low = 0.0
            for k in range(3):
                ah = contact_axis[r, k, 0]
                al = contact_axis[r, k, 1]
                ph = mul_hi(ah, al, ah, al)
                pl = mul_lo(ah, al, ah, al)
                nh = add_hi(length, length_low, ph, pl)
                length_low = add_lo(length, length_low, ph, pl)
                length = nh
            lh = sqrt_hi(length, length_low)
            ll = sqrt_lo(length, length_low)
            for k in range(3):
                frame[r, 0, k] = div_hi(contact_axis[r, k, 0], contact_axis[r, k, 1], lh, ll)
                frame_low[r, 0, k] = div_lo(contact_axis[r, k, 0], contact_axis[r, k, 1], lh, ll)
            axis = 2
            if (
                frame[r, 0, 1] > -0.5 or (frame[r, 0, 1] == -0.5 and frame_low[r, 0, 1] > 0.0)
            ) and (frame[r, 0, 1] < 0.5 or (frame[r, 0, 1] == 0.5 and frame_low[r, 0, 1] < 0.0)):
                axis = 1
            length = 0.0
            length_low = 0.0
            for k in range(3):
                seed = 0.0
                if k == axis:
                    seed = 1.0
                ph = mul_hi(
                    frame[r, 0, k], frame_low[r, 0, k], frame[r, 0, axis], frame_low[r, 0, axis]
                )
                pl = mul_lo(
                    frame[r, 0, k], frame_low[r, 0, k], frame[r, 0, axis], frame_low[r, 0, axis]
                )
                vh = add_hi(seed, 0.0, -ph, -pl)
                vl = add_lo(seed, 0.0, -ph, -pl)
                frame[r, 1, k] = vh
                frame_low[r, 1, k] = vl
                ph = mul_hi(vh, vl, vh, vl)
                pl = mul_lo(vh, vl, vh, vl)
                nh = add_hi(length, length_low, ph, pl)
                length_low = add_lo(length, length_low, ph, pl)
                length = nh
            lh = sqrt_hi(length, length_low)
            ll = sqrt_lo(length, length_low)
            for k in range(3):
                nh = div_hi(frame[r, 1, k], frame_low[r, 1, k], lh, ll)
                nl = div_lo(frame[r, 1, k], frame_low[r, 1, k], lh, ll)
                frame[r, 1, k] = nh
                frame_low[r, 1, k] = nl
            for k in range(3):
                j = (k + 1) % 3
                axis2 = (k + 2) % 3
                ph = mul_hi(
                    frame[r, 0, j], frame_low[r, 0, j], frame[r, 1, axis2], frame_low[r, 1, axis2]
                )
                pl = mul_lo(
                    frame[r, 0, j], frame_low[r, 0, j], frame[r, 1, axis2], frame_low[r, 1, axis2]
                )
                qh = mul_hi(
                    frame[r, 0, axis2], frame_low[r, 0, axis2], frame[r, 1, j], frame_low[r, 1, j]
                )
                ql = mul_lo(
                    frame[r, 0, axis2], frame_low[r, 0, axis2], frame[r, 1, j], frame_low[r, 1, j]
                )
                frame[r, 2, k] = add_hi(ph, pl, -qh, -ql)
                frame_low[r, 2, k] = add_lo(ph, pl, -qh, -ql)
            mat = material_ids[a] * material_count + material_ids[b]
            for j in range(7):
                law[r, j] = materials[mat, j, 0]
                law_low[r, j] = materials[mat, j, 1]
            lo = materials[mat, 7, 0]
            lol = materials[mat, 7, 1]
            hi = materials[mat, 8, 0]
            hil = materials[mat, 8, 1]
            width = materials[mat, 9, 0]
            widthl = materials[mat, 9, 1]
            mid = materials[mat, 10, 0]
            midl = materials[mat, 10, 1]
            power = materials[mat, 11, 0]
            imp = mul_hi(0.5, 0.0, add_hi(lo, lol, hi, hil), add_lo(lo, lol, hi, hil))
            impl = mul_lo(0.5, 0.0, add_hi(lo, lol, hi, hil), add_lo(lo, lol, hi, hil))
            if (lo != hi or lol != hil) and width > minimum:
                x = div_hi(tx.abs(geometry[r, 0]), 0.0, width, widthl)
                xl = div_lo(tx.abs(geometry[r, 0]), 0.0, width, widthl)
                y = x
                yl = xl
                if x > 1.0 or (x == 1.0 and xl >= 0.0):
                    y = 1.0
                    yl = 0.0
                elif x < 0.0 or (x == 0.0 and xl <= 0.0):
                    y = 0.0
                    yl = 0.0
                elif power != 1.0 or materials[mat, 11, 1] != 0.0:
                    left = x < mid or (x == mid and xl <= midl)
                    numer = x
                    numerl = xl
                    denom = mid
                    denoml = midl
                    if not left:
                        numer = add_hi(1.0, 0.0, -x, -xl)
                        numerl = add_lo(1.0, 0.0, -x, -xl)
                        denom = add_hi(1.0, 0.0, -mid, -midl)
                        denoml = add_lo(1.0, 0.0, -mid, -midl)
                    z = div_hi(numer, numerl, denom, denoml)
                    zl = div_lo(numer, numerl, denom, denoml)
                    ph = tx.pow(z, power)
                    pl = 0.0
                    # Preserve precision for integer impedance exponents 1..16.
                    # Other powers retain the existing FP32 transcendental path.
                    if power <= 16.0 and power == tx.ceil(power) and materials[mat, 11, 1] == 0.0:
                        ph = 1.0
                        for exponent in range(16):
                            if exponent < power:
                                nh = mul_hi(ph, pl, z, zl)
                                pl = mul_lo(ph, pl, z, zl)
                                ph = nh
                    y = mul_hi(denom, denoml, ph, pl)
                    yl = mul_lo(denom, denoml, ph, pl)
                    if not left:
                        nh = add_hi(1.0, 0.0, -y, -yl)
                        yl = add_lo(1.0, 0.0, -y, -yl)
                        y = nh
                dh = add_hi(hi, hil, -lo, -lol)
                dl = add_lo(hi, hil, -lo, -lol)
                ph = mul_hi(y, yl, dh, dl)
                pl = mul_lo(y, yl, dh, dl)
                imp = add_hi(lo, lol, ph, pl)
                impl = add_lo(lo, lol, ph, pl)
            K = materials[mat, 12, 0]
            Kl = materials[mat, 12, 1]
            B = materials[mat, 13, 0]
            Bl = materials[mat, 13, 1]
            fri = materials[mat, 14, 0]
            fril = materials[mat, 14, 1]
            friction[r, 0] = fri
            friction[r, 1] = fri
            dh = add_hi(1.0, 0.0, -imp, -impl)
            dl = add_lo(1.0, 0.0, -imp, -impl)
            ph = mul_hi(dh, dl, materials[mat, 15, 0], materials[mat, 15, 1])
            pl = mul_lo(dh, dl, materials[mat, 15, 0], materials[mat, 15, 1])
            r0 = div_hi(ph, pl, imp, impl)
            r0l = div_lo(ph, pl, imp, impl)
            if r0 < materials[mat, 17, 0] or (
                r0 == materials[mat, 17, 0] and r0l < materials[mat, 17, 1]
            ):
                r0 = materials[mat, 17, 0]
                r0l = materials[mat, 17, 1]
            rt = div_hi(r0, r0l, materials[mat, 16, 0], materials[mat, 16, 1])
            rtl = div_lo(r0, r0l, materials[mat, 16, 0], materials[mat, 16, 1])
            ratio = div_hi(rt, rtl, r0, r0l)
            ratiol = div_lo(rt, rtl, r0, r0l)
            mu[r] = mul_hi(fri, fril, sqrt_hi(ratio, ratiol), sqrt_lo(ratio, ratiol))
            law[r, 7] = imp
            law_low[r, 7] = impl
            law[r, 8] = K
            law_low[r, 8] = Kl
            law[r, 9] = B
            law_low[r, 9] = Bl
            for row in range(3):
                vel = 0.0
                vel_low = 0.0
                for col in range(nv):
                    value = 0.0
                    value_low = 0.0
                    for k in range(3):
                        j = (k + 1) % 3
                        axis2 = (k + 2) % 3
                        relative = 0.0
                        relative_low = 0.0
                        for side in tx.static_range(2):
                            body = ba
                            sign = -1.0
                            if side == 1:
                                body = bb
                                sign = 1.0
                            velocity = bj[w, body, k, col]
                            velocity_low = 0.0
                            if precision == 1:
                                velocity_low = bj_low[w, body, k, col]
                            for term in tx.static_range(2):
                                angular = j
                                offset = axis2
                                direction = 1.0
                                if term == 1:
                                    angular = axis2
                                    offset = j
                                    direction = -1.0
                                cl = 0.0
                                jl = 0.0
                                if precision == 1:
                                    cl = com_low[w, body, offset]
                                    jl = bj_low[w, body, 3 + angular, col]
                                dh = add_hi(
                                    geometry[r, 1 + offset],
                                    point_low[r, offset],
                                    -com[w, body, offset],
                                    -cl,
                                )
                                dl = add_lo(
                                    geometry[r, 1 + offset],
                                    point_low[r, offset],
                                    -com[w, body, offset],
                                    -cl,
                                )
                                ph = mul_hi(bj[w, body, 3 + angular, col], jl, dh, dl)
                                pl = mul_lo(bj[w, body, 3 + angular, col], jl, dh, dl)
                                nh = add_hi(velocity, velocity_low, direction * ph, direction * pl)
                                nl = add_lo(velocity, velocity_low, direction * ph, direction * pl)
                                velocity = nh
                                velocity_low = nl
                            nh = add_hi(
                                relative, relative_low, sign * velocity, sign * velocity_low
                            )
                            nl = add_lo(
                                relative, relative_low, sign * velocity, sign * velocity_low
                            )
                            relative = nh
                            relative_low = nl
                        ph = mul_hi(frame[r, row, k], frame_low[r, row, k], relative, relative_low)
                        pl = mul_lo(frame[r, row, k], frame_low[r, row, k], relative, relative_low)
                        nh = add_hi(value, value_low, ph, pl)
                        nl = add_lo(value, value_low, ph, pl)
                        value = nh
                        value_low = nl
                    jac[r, row, col] = value
                    # Use the published Jacobian consistently in J*v and in
                    # the solver; retaining extra J bits only here changes law.
                    ph = mul_hi(value, 0.0, qvel[w, col], 0.0)
                    pl = mul_lo(value, 0.0, qvel[w, col], 0.0)
                    nh = add_hi(vel, vel_low, ph, pl)
                    nl = add_lo(vel, vel_low, ph, pl)
                    vel = nh
                    vel_low = nl
                rr = rt
                rrl = rtl
                ref = mul_hi(-B, -Bl, vel, vel_low)
                refl = mul_lo(-B, -Bl, vel, vel_low)
                if row == 0:
                    rr = r0
                    rrl = r0l
                    ph = mul_hi(K, Kl, imp, impl)
                    pl = mul_lo(K, Kl, imp, impl)
                    qh = mul_hi(ph, pl, geometry[r, 0], 0.0)
                    ql = mul_lo(ph, pl, geometry[r, 0], 0.0)
                    ref = add_hi(ref, refl, -qh, -ql)
                R[r, row] = rr
                D[r, row] = div_hi(1.0, 0.0, rr, rrl)
                aref[r, row] = ref
                if not tx.isfinite(ref) or not tx.isfinite(D[r, row]):
                    tx.atomic_add(status[w], 2)
            eligible[r] = 1
