"""Per-world publication gates for an explicitly masked mixed-constraint MUSA session."""
import tyx as tx


@tx.kernel
def prepare(
    worlds: tx.i32, nu: tx.i32, has_history: tx.i32, active: tx.ndarray(tx.i32, 1),
    retired: tx.ndarray(tx.i32, 1), ctrl: tx.ndarray(tx.f32, 2), saved_ctrl: tx.ndarray(tx.f32, 2),
):
    for w in tx.range(worlds):
        if has_history == 1:
            if retired[w] == 1:
                active[w] = 0
        for j in range(nu):
            saved_ctrl[w, j] = ctrl[w, j]
            if active[w] == 0:
                ctrl[w, j] = 0.0


@tx.kernel
def finish(
    worlds: tx.i32, nu: tx.i32, qwidth: tx.i32, vwidth: tx.i32,
    capacity: tx.i32, slots: tx.i32, has_history: tx.i32,
    active: tx.ndarray(tx.i32, 1), retired: tx.ndarray(tx.i32, 1),
    next_retired: tx.ndarray(tx.i32, 1), status: tx.ndarray(tx.i32, 1),
    ctrl: tx.ndarray(tx.f32, 2), q: tx.ndarray(tx.f32, 2), v: tx.ndarray(tx.f32, 2),
    clock: tx.ndarray(tx.f32, 2), next_q: tx.ndarray(tx.f32, 2), next_v: tx.ndarray(tx.f32, 2),
    next_clock: tx.ndarray(tx.f32, 2), bias: tx.ndarray(tx.f32, 2), counts: tx.ndarray(tx.i32, 2),
    cmap: tx.ndarray(tx.i32, 3), wrench: tx.ndarray(tx.f32, 3), rows: tx.ndarray(tx.f32, 3),
):
    for w in tx.range(worlds):
        code = status[w]
        # -1 is reserved for a pause chosen by this gate, never solver output.
        if code == -1:
            code = -2
        # Invalid external controls must never be hidden behind a KKT failure.
        if active[w] == 1:
            for j in range(nu):
                if not tx.isfinite(ctrl[w, j]):
                    code = 9
        elif code == 0 or code == 5 or code == 7:
            code = -1
        next_retired[w] = 0
        if has_history == 1:
            next_retired[w] = retired[w]
        if code == 5 or code == 7:
            next_retired[w] = 1
        status[w] = code
        if code == -1 or code == 5 or code == 7:
            # This row's speculative integration and co-timed force report
            # are discarded. Preserve the complete compensated clock pair.
            for j in range(qwidth):
                next_q[w,j] = q[w,j]
            for j in range(vwidth):
                next_v[w,j] = v[w,j]
                bias[w,j] = 0.0
            for j in range(2):
                next_clock[w,j] = clock[w,j]
            for j in range(nu):
                ctrl[w,j] = 0.0
            for j in range(3):
                counts[w,j] = 0
            for i in range(capacity):
                for j in range(3):
                    cmap[w,i,j] = 0
                for j in range(6):
                    wrench[w,i,j] = 0.0
            for i in range(slots):
                for j in range(32):
                    rows[w,i,j] = 0.0

