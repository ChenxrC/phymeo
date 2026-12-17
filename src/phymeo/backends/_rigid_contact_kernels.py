"""FP64 contact-space Gauss-Seidel for articulated mesh contact sets."""

import tyx as tx


@tx.func(inline=True)
def _read3(values: tx.ndarray(tx.f64, 1), i: tx.i32) -> tx.vec3d:
    return tx.vec3d(values[i], values[i+1], values[i+2])


@tx.func(inline=True)
def _column(a: tx.ndarray(tx.f64, 2), i: tx.i32, j: tx.i32) -> tx.vec3d:
    return tx.vec3d(a[i, j], a[i+1, j], a[i+2, j])


@tx.func(inline=True)
def _apply(a: tx.ndarray(tx.f64, 2), i: tx.i32, base: tx.i32, v: tx.vec3d) -> tx.vec3d:
    result = _column(a, i, base) * v[0]
    result = result + _column(a, i, base+1) * v[1]
    return result + _column(a, i, base+2) * v[2]


@tx.func(inline=True)
def _relative(a: tx.ndarray(tx.f64, 2), i: tx.i32, d: tx.i32,
              x: tx.ndarray(tx.f64, 1)) -> tx.vec3d:
    v = _column(a, i, 1)
    for j in range(d):
        v = v + _column(a, i, j+6) * x[j]
    return v


@tx.func(inline=True)
def _increment(a: tx.ndarray(tx.f64, 2), i: tx.i32, base: tx.i32, n: tx.vec3d,
               denom: tx.f64, v: tx.vec3d, old: tx.vec3d, friction: tx.i32) -> tx.vec3d:
    prev = tx.dot(n, old)
    normal = prev + (a[i, 4]-tx.dot(v, n))/denom
    if normal < tx.f64(0):
        normal = tx.f64(0)
    impulse = n * normal
    if friction >= 0 and a[i, 3] > tx.f64(0) and normal > tx.f64(0):
        slip = v + _apply(a, i, base, n * (normal-prev))
        trial = old - slip / a[i, 5]
        tangent = trial - n * tx.dot(trial, n)
        length = tx.sqrt(tx.dot(tangent, tangent))
        if length < tx.f64(1.e-30):
            length = tx.f64(1.e-30)
        scale = a[i, 3]*normal / length
        if scale > tx.f64(1):
            scale = tx.f64(1)
        impulse = impulse + tangent * scale
    delta = impulse - old
    return delta


@tx.kernel(gradient="unsupported")
def project(rows: tx.ndarray(tx.i32, 1), iterations: tx.i32, warmup: tx.i32,
            a: tx.ndarray(tx.f64, 2), x: tx.ndarray(tx.f64, 1)):
    # One ordered chain: contacts can share both vertices and joint axes.
    # Each row sees all preceding updates within the current sweep.
    for lane in tx.range(1):
        count = rows[0]
        delay = warmup
        if count <= 1:
            delay = 0
        d = count*3
        for j in range(d):
            x[j] = a[j, 2]
        sweep = 0
        worst = tx.f64(0)
        while sweep < iterations:
            worst = tx.f64(0)
            for row in range(count):
                i = 3*row
                n = _column(a, i, 0)
                denom = tx.dot(n, _apply(a, i, i+6, n))
                if denom > tx.f64(1.e-15):
                    v = _relative(a, i, d, x)
                    old = _read3(x, i)
                    delta = _increment(a, i, i+6, n, denom, v, old, sweep-delay)
                    diff = _apply(a, i, i+6, delta)
                    if tx.dot(diff, diff) > worst:
                        worst = tx.dot(diff, diff)
                    for k in tx.static_range(3):
                        x[i+k] = old[k] + delta[k]
            if sweep >= delay and worst < tx.f64(1.e-16):
                sweep = iterations
            else:
                sweep += 1
        x[d+lane] = tx.sqrt(worst)


@tx.kernel(gradient="unsupported")
def project_sparse(count: tx.i32, iterations: tx.i32, warmup: tx.i32, nv: tx.i32,
                   a: tx.ndarray(tx.f64, 2), x: tx.ndarray(tx.f64, 1),
                   dv: tx.ndarray(tx.f64, 1), indices: tx.ndarray(tx.i32, 1)):
    # Accumulate velocity increments instead of a quadratic matrix. Each
    # witness touches at most three flexible vertices and the joint columns.
    for lane in tx.range(1):
        for k in range(nv+9*count):
            dv[k] = tx.f64(0)
        for k in range(3*count):
            x[k] = tx.f64(0)
        sweep = 0
        worst = tx.f64(0)
        while sweep < iterations:
            worst = tx.f64(0)
            for row in range(count):
                i = 3*row
                n = _column(a, i, 0)
                denom = tx.dot(n, _apply(a, i, 6, n))
                if denom > tx.f64(1.e-15):
                    v = _column(a, i, 1)
                    for j in range(nv):
                        v = v + _column(a, i, 11+j)*dv[j]
                    for j in tx.static_range(3):
                        idx = nv + 3*indices[i+j]
                        v = v - _read3(dv, idx)*a[i+j, 9]
                    old = _read3(x, i)
                    delta = _increment(a, i, 6, n, denom, v, old, sweep-warmup)
                    diff = _apply(a, i, 6, delta)
                    if tx.dot(diff, diff) > worst:
                        worst = tx.dot(diff, diff)
                    for j in range(nv):
                        dv[j] += tx.dot(_column(a, i, 11+nv+j), delta)
                    for j in tx.static_range(3):
                        x[i+j] = old[j]+delta[j]
                        idx = nv + 3*indices[i+j]
                        for k in tx.static_range(3):
                            dv[idx+k] -= a[i+j, 10]*delta[k]
            if sweep >= warmup and worst < tx.f64(1.e-16):
                sweep = iterations
            else:
                sweep += 1
        x[3*count+lane] = tx.sqrt(worst)


@tx.func(inline=True)
def _residual(count: tx.i32, a: tx.ndarray(tx.f64, 2), x: tx.ndarray(tx.f64, 1),
              scale: tx.f64, eps: tx.f64, matrix: tx.ndarray(tx.f64, 2), build: tx.i32, lane: tx.i32) -> tx.f64:
    # Fixed point of the unilateral normal projection and the Coulomb disk.
    # Linearize the smoothed projection only for directions, never acceptance.
    error = tx.f64(0)
    d = count*3
    for row in range(count):
        i = 3*row
        n = _column(a, i, 0)
        p = _read3(x, i)
        trial = p - (_relative(a, i, d, x) - n*a[i, 4])/scale
        h = tx.dot(trial, n)
        t = trial - n*h
        root = tx.sqrt(h*h + eps*eps)
        normal = (h+root)*tx.f64(.5)
        limit = normal*a[i, 3]
        length = tx.sqrt(tx.dot(t, t))
        diff = length-limit
        radius = tx.sqrt(diff*diff + eps*eps)
        denom = (length+limit+radius)*tx.f64(.5)
        if denom < tx.f64(1.e-30):
            denom = tx.f64(1.e-30)
        ratio = limit/denom
        f = p - n*normal - t*ratio
        error += tx.dot(f, f)
        if build != 0:
            if lane < 0 or lane == d:
                for axis in tx.static_range(3):
                    matrix[i+axis, d] = f[axis]
            if length < tx.f64(1.e-30):
                length = tx.f64(1.e-30)
            dn = n*(tx.f64(.5)*(tx.f64(1)+h/root))
            dc = dn*a[i, 3]
            dl = (t-n*tx.dot(n, t))/length
            dd = (dc+dl+(dl-dc)*(diff/radius))*tx.f64(.5)
            dr = (dc-dd*ratio)/denom
            first = 0
            end = d
            if lane >= 0:
                first = lane
                if lane < d:
                    end = lane+1
            for j in range(first, end):
                entry = _column(a, i, 6+j) * (tx.f64(-1)/scale)
                if j >= i and j < i+3:
                    entry[j-i] += tx.f64(1)
                projected = n*tx.dot(dn, entry) + (entry-n*tx.dot(n, entry))*ratio + t*tx.dot(dr, entry)
                for k in tx.static_range(3):
                    matrix[i+k, j] = -projected[k]
                if j >= i and j < i+3:
                    matrix[j, j] += tx.f64(1)
    return tx.sqrt(error)


@tx.func(inline=True)
def _pivot(d: tx.i32, m: tx.ndarray(tx.f64, 2), step: tx.ndarray(tx.f64, 1)) -> tx.i32:
    # A nearly singular active set can have many impulse distributions.
    # Never publish a partial solve or regularize the physical constraints.
    ok = 1
    k = 0
    while k < d and ok != 0:
        pivot = k
        largest = m[k, k]*m[k, k]
        for j in range(k+1, d):
            if (m[j, k]*m[j, k]) > largest:
                largest = (m[j, k]*m[j, k])
                pivot = j
        if largest < tx.f64(1.e-26) or largest != largest:
            ok = 0
        else:
            if pivot != k:
                for j in range(k, d+1):
                    value = m[k, j]
                    m[k, j] = m[pivot, j]
                    m[pivot, j] = value
            for i in range(k+1, d):
                q = m[i, k]/m[k, k]
                for j in range(k+1, d+1):
                    m[i, j] -= q*m[k, j]
        k += 1
    if ok != 0:
        for r in range(d):
            i = d-r-1
            rhs = m[i, d]
            for j in range(i+1, d):
                rhs -= m[i, j]*step[j]
            step[i] = rhs/m[i, i]
    return ok


@tx.func(inline=True)
def _column_pivot(d: tx.i32, lane: tx.i32, m: tx.ndarray(tx.f64, 2), step: tx.ndarray(tx.f64, 1)) -> tx.i32:
    # One thread owns each trailing column, including the RHS. Leave the
    # pivot column intact so every lane can read its multipliers concurrently.
    running = 1
    tx.sync_threads()
    col = 0
    while col < d and running != 0:
        pivot = col
        largest = m[col, col]*m[col, col]
        for row in range(col+1, d):
            if m[row, col]*m[row, col] > largest:
                largest = m[row, col]*m[row, col]
                pivot = row
        if largest < tx.f64(1.e-26) or largest != largest:
            running = 0
        elif lane > col and lane <= d:
            diag = m[pivot, col]
            top = m[col, lane]
            value = m[pivot, lane]
            m[col, lane] = value
            for row in range(col+1, d):
                old = m[row, lane]
                if row == pivot:
                    old = top
                factor = m[row, col]
                if row == pivot:
                    factor = m[col, col]
                m[row, lane] = old - (factor / diag)*value
        tx.sync_threads()
        col += 1
    if running != 0:
        for r in range(d):
            i = d-r-1
            rhs = m[i, d]
            for j in range(i+1, d):
                rhs -= m[i, j]*step[j]
            diag = m[i, i]
            for j in range(i+1, d):
                if m[j, i]*m[j, i] > diag*diag:
                    diag = m[j, i]
            step[i] = rhs/diag
    return running


def _refinement(parallel):
    # Exactly one block. All lanes follow the same descent decisions. Only
    # matrix columns and independent line search candidates are distributed.
    # 8 contacts x 3 components, with one extra column for the RHS.
    @tx.kernel(schedule=tx.GpuSchedule(block_dim=32, grid_stride=False), gradient="unsupported")
    def refine(width: tx.i32, rows: tx.ndarray(tx.i32, 1), budget: tx.i32,
               a: tx.ndarray(tx.f64, 2), result: tx.ndarray(tx.f64, 1)):
        for lane in tx.range(width):
            count = rows[0]
            column = -1
            if tx.static(parallel):
                column = lane
                scratch = tx.block_local(tx.f64, 600)
                costs = tx.block_local(tx.f64, 32)
            else:
                scratch = tx.local_array(tx.f64, 600)
            m = tx.array_from_ptr(scratch.ptr, tx.f64, (24,25))
            x = tx.local_array(tx.f64, 24)
            trial = tx.local_array(tx.f64, 24)
            d = count*3
            if lane == 0:
                result[d+1] = tx.f64(0)
            residual = result[d]
            if tx.static(parallel):
                tx.sync_threads()
            if count > 1 and residual >= tx.f64(1.e-8):
                mobility = tx.f64(0)
                for j in range(d):
                    mobility += a[j, 6+j]
                mobility = mobility/tx.f64(d)
                accepted = 0
                used = 0
                attempt = 0
                while attempt < 8 and accepted == 0 and used < budget and mobility > tx.f64(0):
                    scale = mobility*tx.f64(1.e-4)
                    fraction = tx.f64(.03)
                    if attempt == 0:
                        scale = mobility*tx.f64(.001)
                    if attempt == 3:
                        fraction = tx.f64(.3)
                    if attempt == 5:
                        fraction = tx.f64(.1)
                    if attempt == 2 or attempt == 5:
                        scale = mobility*tx.f64(1.e-5)
                    if attempt == 2 or attempt == 4:
                        fraction = tx.f64(3)
                    if attempt == 6:
                        scale = mobility*tx.f64(3.e-5)
                    if attempt == 7:
                        fraction = tx.f64(.1)
                    for j in range(d):
                        x[j] = result[j]
                    err = _residual(count, a, x, scale, tx.f64(0), m, 0, column)
                    eps = err*fraction
                    # Almost dependent contacts may have large normal loads
                    # but a small projected defect. Restart continuation from
                    # the impulse norm, within the original shared budget.
                    if attempt == 6:
                        norm2 = tx.f64(0)
                        for j in range(d):
                            norm2 += x[j]*x[j]
                        if norm2 > tx.f64(0):
                            eps = tx.sqrt(norm2)
                    running = 1
                    while running != 0 and used < budget:
                        used += 1
                        if err < tx.f64(1.e-11):
                            if lane == 0:
                                for j in range(d):
                                    result[j] = x[j]
                            accepted = 1
                            running = 0
                            if lane == 0:
                                result[d] = tx.f64(0)
                        else:
                            best = _residual(count, a, x, scale, eps, m, 1, column)
                            step = tx.local_array(tx.f64, 24)
                            if tx.static(parallel):
                                running = _column_pivot(d, lane, m, step)
                            else:
                                running = _pivot(d, m, step)
                            if running != 0:
                                if tx.static(parallel):
                                    length = tx.f64(1)
                                    for t in range(lane):
                                        length *= tx.f64(.5)
                                    for j in range(d):
                                        trial[j] = x[j] - length*step[j]
                                    costs[lane] = _residual(count, a, trial, scale, eps, m, 0, column)
                                    tx.sync_threads()
                                length = tx.f64(1)
                                chosen = tx.f64(0)
                                initial = best
                                k = 0
                                while k < 12 and (best > initial*tx.f64(.1) or attempt >= 2):
                                    if tx.static(parallel):
                                        cost = costs[k]
                                    else:
                                        for j in range(d):
                                            trial[j] = x[j] - length*step[j]
                                        cost = _residual(count, a, trial, scale, eps, m, 0, column)
                                    k += 1
                                    if cost < best:
                                        best = cost
                                        chosen = length
                                    length *= tx.f64(.5)
                                if tx.static(parallel):
                                    tx.sync_threads()
                                if chosen == tx.f64(0):
                                    running = 0
                                else:
                                    for j in range(d):
                                        x[j] -= chosen*step[j]
                                    if best < eps*tx.f64(.03):
                                        eps *= tx.f64(.25)
                                    err = _residual(count, a, x, scale, tx.f64(0), m, 0, column)
                    attempt += 1
                if accepted == 0 and lane == 0:
                    result[d+1] = tx.f64(budget-used)

    return refine


refine = _refinement(False)
refine_cuda = _refinement(True)


@tx.kernel(gradient="unsupported")
def seed_normals(rows: tx.ndarray(tx.i32, 1), budget: tx.i32, a: tx.ndarray(tx.f64, 2),
                 g: tx.ndarray(tx.f64, 2), m: tx.ndarray(tx.f64, 2),
                 active: tx.ndarray(tx.i32, 1), x: tx.ndarray(tx.f64, 1), trial: tx.ndarray(tx.f64, 1)):
    # Active set on the normal block for nearly parallel frictionless witnesses.
    # On a singular pivot keep the zero seed. The subsequent unregularized
    # sweeps and the physical acceptance checks are mandatory in either case.
    for lane in tx.range(1):
        count = rows[0]
        limit = tx.min(budget, 4*count)
        if count <= 1:
            limit = 0
        for i in range(count):
            active[i] = 0
            x[i] = tx.f64(0)
            n = _column(a, 3*i, 0)
            g[i, count] = a[3*i, 4] - tx.dot(n, _column(a, 3*i, 1))
            for j in range(count):
                g[i, j] = tx.dot(n, _apply(a, 3*i, 6+3*j, _column(a, 3*j, 0)))
        outer = 0
        valid = 1
        solved = 0
        while outer < limit and valid != 0 and solved == 0:
            outer += 1
            add = -1
            worst = tx.f64(1.e-9)
            for i in range(count):
                deficit = g[i, count]
                for j in range(count):
                    deficit -= g[i, j]*x[j]
                if deficit > worst:
                    worst = deficit
                    add = i
            if add < 0:
                solved = 1
            else:
                active[add] = 1
                searching = 1
                while searching != 0 and valid != 0:
                    scale = tx.f64(0)
                    for i in range(count):
                        if active[i] != 0 and g[i, i] > scale:
                            scale = g[i, i]
                    for i in range(count):
                        for j in range(count+1):
                            m[i, j] = tx.f64(0)
                            if active[i] != 0:
                                if j == count:
                                    m[i, j] = g[i, j]
                                elif active[j] != 0:
                                    m[i, j] = g[i, j]
                        if active[i] == 0:
                            m[i, i] = tx.f64(1)
                        else:
                            m[i, i] += scale*tx.f64(1.e-12)
                    valid = _pivot(count, m, trial)
                    if valid != 0:
                        alpha = tx.f64(1)
                        searching = 0
                        for i in range(count):
                            if active[i] != 0 and trial[i] <= tx.f64(0):
                                searching = 1
                                t = tx.f64(0)
                                if x[i] > trial[i]:
                                    t = x[i]/(x[i]-trial[i])
                                if t < alpha:
                                    alpha = t
                        dropped = 0
                        for i in range(count):
                            if active[i] != 0:
                                if searching == 0:
                                    x[i] = trial[i]
                                else:
                                    x[i] += alpha*(trial[i]-x[i])
                                    if x[i] <= tx.f64(1.e-15):
                                        x[i] = tx.f64(0)
                                        active[i] = 0
                                        dropped += 1
                        if searching != 0 and dropped == 0:
                            valid = 0
        if solved != 0:
            for i in range(count):
                for k in tx.static_range(3):
                    a[3*i+k, 2] = x[i]*a[3*i+k, 0]
