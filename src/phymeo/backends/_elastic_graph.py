"""Single-stream CUDA step for fixed sweeps or a conditional mesh graph."""

import numpy as np
import tyx as tx

from ._elastic_frames import finite_rows


@tx.kernel(gradient="unsupported")
def _start(n: tx.i32, flags: tx.ndarray(tx.i32, 1), active: tx.ndarray(tx.i32, 1),
           report: tx.ndarray(tx.f64, 1)):
    for i in tx.range(1):
        ok = 1
        for j in range(n):
            if flags[j] != 0:
                ok = 0
        active[i] = ok
        report[0] = tx.f64(0)
        report[1] = tx.f64(-4)
        report[2] = tx.f64(0)


@tx.kernel(gradient="unsupported")
def _decide(n: tx.i32, summary: tx.ndarray(tx.f64, 2), params: tx.ndarray(tx.f64, 1),
            active: tx.ndarray(tx.i32, 1), report: tx.ndarray(tx.f64, 1)):
    for i in tx.range(1):
        worst = tx.f64(0)
        depth = tx.f64(0)
        for j in range(n):
            value = summary[j, 0]
            if value < tx.f64(0):
                if value < worst:
                    worst = value
            elif worst >= tx.f64(0) and value > worst:
                worst = value
            if summary[j, 1] > depth:
                depth = summary[j, 1]
        if worst >= tx.f64(0) and depth / params[1] > worst:
            worst = depth / params[1]
        count = report[0] + params[3]
        if active[i] == 0:
            worst = tx.f64(-4)
            count = tx.f64(0)
        report[0] = count
        report[1] = worst
        report[2] = depth
        active[i] = 0
        if worst >= tx.f64(0) and worst > params[0] and count < params[2] and tx.isfinite(worst):
            active[i] = 1


@tx.kernel(gradient="unsupported")
def _floor_mask(n: tx.i32, geometry: tx.ndarray(tx.f32, 2), touched: tx.ndarray(tx.i32, 1),
                gap_limit: tx.f32, active: tx.ndarray(tx.i32, 1)):
    for i in tx.range(n):
        gap = geometry[i, 3]
        active[i] = 0
        if gap <= 0.0 or (touched[i] != 0 and gap <= gap_limit):
            active[i] = 1


@tx.kernel(gradient="unsupported")
def _floor_packet(n: tx.i32, geometry: tx.ndarray(tx.f32, 2), active: tx.ndarray(tx.i32, 1),
                  impulses: tx.ndarray(tx.f32, 2), rows: tx.ndarray(tx.f32, 2), invalid: tx.ndarray(tx.i32, 1)):
    # A fixed horizontal floor has a constant +Z normal and one row per vertex.
    for i in tx.range(n):
        rows[i, 0] = 0.0
        if active[i] != 0:
            rows[i, 0] = 1.0
        rows[i, 1] = geometry[i, 3]
        for j in tx.static_range(4):
            rows[i, j+2] = impulses[i, j]
            if not tx.isfinite(impulses[i, j]):
                tx.atomic_or(invalid[0], 1)


@tx.kernel(gradient="unsupported")
def _finish(n: tx.i32, flags: tx.ndarray(tx.i32, 1), invalid: tx.ndarray(tx.i32, 1), report: tx.ndarray(tx.f64, 1)):
    for i in tx.range(1):
        for j in range(n):
            if flags[j] != 0 and report[i+1] >= tx.f64(0):
                report[i+1] = tx.f64(-5)
        if invalid[i] != 0 and report[i+1] >= tx.f64(0):
            report[i+1] = tx.f64(-6)


def prepare_step(work, config):
    # All solver kernels use stable scratch addresses. A resident graph may
    # surround them with bank copies, but acceptance stays outside the graph.
    active = work.buffer(np.zeros(1, np.int32))
    if work.sweeps_per_check == 1:
        condition = tx.cuda.while_condition(tx.Array.from_storage(active, tx.i32))
    report = work.buffer(np.zeros(3, np.float64))
    work.step_report = report
    stop = -1. if work.fixed_iterations else config.tolerance
    params = work.buffer(np.array([stop, config.reference_length, config.iterations, work.sweeps_per_check], np.float64))
    n = len(work.weights)
    width = min(256, n)
    flags = work.buffer(np.empty(width, np.int32))
    finite = work.bind(finite_rows, [(n, work.position, work.velocity, flags, width)])
    # Keep the offending world available on rejection even after reconstruction.
    prediction = work.buffer(np.empty(width, np.int32)) if work.keys else flags
    check_prediction = (work.bind(finite_rows, [(n, work.position, work.velocity, prediction, width)])
                        if work.keys else finite)
    start = work.bind(_start, [(width, prediction, active, report)])
    decide = work.bind(_decide, [(len(work._summary), work._summary, params, active, report)])
    invalid = work.buffer(np.zeros(1, np.int32))
    finish = work.bind(_finish, [(width, flags, invalid, report)])
    floor = work.contact
    if floor:
        response = floor._floor_response
        response.packet = work.buffer(np.empty((n, 6), np.float32))
        pack = work.bind(_floor_packet, [(n, floor.geometry, response.active, response.impulses, response.packet, invalid)])
        mask = work.bind(_floor_mask, [(n, floor.geometry, floor.touched,
                                       np.float32(config.tolerance * config.reference_length), response.active)])

    def record(stream):
        if work.keys:
            work.zero(work.frozen, stream)
        if work.contact:
            work.zero(work.contact.touched, stream)
            work.zero(work.contact.correction, stream)
        work.predict(stream)
        check_prediction(stream)
        start(stream)
        work.reset(None, stream)

        def body():
            work._project(stream)
            work._evaluate(stream)
            decide(stream)

        if work.sweeps_per_check > 1:
            body()
        else:
            tx.capture_while(body, condition, owners=(condition,))
        work.reconstruct(stream)
        if floor:
            work.zero(invalid, stream)
            work.detect(stream)
            mask(stream)
            response.remove_bias(stream)
            work.zero(response.impulses, stream)
            response.solve(stream)
            pack(stream)
        finite(stream)
        finish(stream)

    def solve(graph):
        if graph is None:
            record(work._direct_stream)
            stream = work._direct_stream
        else:
            graph.replay()
            stream = work._stream
        # The small acceptance report fences the producer on its own stream.
        count, residual, depth = report.to_numpy(stream=stream)
        prefix = ""
        if work.keys:
            # Successful packed steps still transfer only three scalars.
            if residual in (-4, -5):
                row = int(work.read(prediction if residual == -4 else flags).max())
                prefix = f"world {work.keys[(row-1)//work.stride]}: "
            elif residual < 0 or residual > config.tolerance:
                values = work.read(work._summary)[:, 0]
                if residual < 0:
                    slot = np.flatnonzero(values < 0)[0]
                    prefix = f"world {work.keys[slot]}: "
                    residual = values[slot]
                else:
                    work.failed_slot = int(np.argmax(values > config.tolerance))
        reason = {-6: "non-finite contact impulse", -5: "non-finite reconstructed velocity",
                  -4: "non-finite prediction", -3: "non-finite elastic residual",
                  -2: "collapsed membrane", -1: "inverted tetrahedron"}.get(residual)
        if not np.isfinite(residual):
            reason = "non-finite particle residual"
        return int(count), float(residual), float(depth), prefix + reason if reason else None

    return record, solve
