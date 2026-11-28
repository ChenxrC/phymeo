"""Transport-only padding and finite guards; no dynamics or action clipping."""

import tyx as tx


def pack(
    count: tx.i32,
    nu: tx.i32,
    nv: tx.i32,
    nbody: tx.i32,
    width: tx.i32,
    controls: tx.ndarray(tx.f32, 2),
    forces: tx.ndarray(tx.f32, 2),
    body_force: tx.ndarray(tx.f32, 3),
    padded_force: tx.ndarray(tx.f32, 2),
    status: tx.ndarray(tx.i32, 1),
):
    for w in tx.range(count):
        status[w] = 0
        for i in range(nu):
            if not tx.isfinite(controls[w, i]):
                status[w] = 1
        for i in range(width):
            padded_force[w, i] = 0.0
            if i < nv:
                value = forces[w, i]
                padded_force[w, i] = value
                if not tx.isfinite(value):
                    status[w] = 1
        for b in range(nbody):
            for i in range(6):
                if not tx.isfinite(body_force[w, b, i]):
                    status[w] = 1


pack = tx.kernel(pack)


@tx.kernel
def check_resident_ctrl(
    count: tx.i32, nu: tx.i32, controls: tx.ndarray(tx.f32, 2), status: tx.ndarray(tx.i32, 1)
):
    for w in tx.range(count):
        if status[w] == 0:
            for i in range(nu):
                # Clipping at an actuator limit can otherwise hide a NaN/Inf
                # supplied by an external policy. Preserve solver error codes.
                if not tx.isfinite(controls[w, i]):
                    status[w] = 9


@tx.kernel
def stage_resident_qfrc(
    count: tx.i32, nv: tx.i32, width: tx.i32, supplied: tx.i32, masked: tx.i32,
    active: tx.ndarray(tx.i32, 1), source: tx.ndarray(tx.f32, 2),
    applied: tx.ndarray(tx.f32, 2), invalid: tx.ndarray(tx.i32, 1),
):
    for w in tx.range(count):
        take = supplied
        if masked == 1:
            if active[w] == 0:
                take = 0
        invalid[w] = 0
        for j in range(width):
            value = 0.0
            if take == 1 and j < nv:
                value = source[w, j]
                if not tx.isfinite(value):
                    invalid[w] = 1
                    value = 0.0
            applied[w, j] = value


@tx.kernel
def reject_invalid_qfrc(
    count: tx.i32, invalid: tx.ndarray(tx.i32, 1), status: tx.ndarray(tx.i32, 1),
):
    for w in tx.range(count):
        # The physical solve owns and initializes status. A corrupt external
        # force must remain fatal even when that row also exhausted its KKT budget.
        if invalid[w] == 1:
            status[w] = 10
