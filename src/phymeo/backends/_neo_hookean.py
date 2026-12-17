"""Two-constraint tetrahedral XPBD. Only per-step multipliers live in the workspace."""

import numpy as np
import tyx as tx

from ._elastic_elements import ElementGeometry
from ._elastic_residual import _point as _point64


class NeoHookean(ElementGeometry):
    """Jacobi over cells, with either a 2x2 block or two scalar updates.

    Stable energy density up to a constant:
    mu/2 * ||F||^2 + (lambda+mu)/2 * (J - 1 - mu/(lambda+mu))^2.
    The volume coefficient restores the specified small-strain Lame constants.
    The split comparison instead squares ||F||^2 - 3 and J - 1 independently.
    """

    method = "xpbd"
    solves_floor = False

    def __init__(self, meshes, local_ids, material, fixed_iterations):
        self.fixed_iterations = fixed_iterations
        self.stable = int(material == "neo_hookean")
        self.ids = np.concatenate([local_ids[m.elements] for m in meshes]).astype(np.int32)
        self.solid = np.ones(len(self.ids), bool)
        self.membrane = np.zeros(len(self.ids), bool)
        # Dm^-1, inverse integrated stiffnesses and the stable volume shift.
        self.rest = np.empty((12, len(self.ids)), np.float64)
        offset = 0
        for mesh in meshes:
            end = offset + len(mesh.elements)
            nu = mesh.poisson_ratio
            mu = mesh.young_modulus / (2 * (1 + nu))
            lam = 2 * mu * nu / (1 - 2 * nu)
            volume_stiffness = lam + mu if self.stable else lam
            self.rest[:9, offset:end] = mesh.gradients.reshape(-1, 9).T
            self.rest[9, offset:end] = 1. / (mesh.measure * mu)
            self.rest[10, offset:end] = 1. / (mesh.measure * volume_stiffness)
            self.rest[11, offset:end] = mu / volume_stiffness if self.stable else 0.
            offset = end

    def prepare(self, work):
        count = len(self.ids)
        n = len(work.weights)
        ids = work.buffer(self.ids)
        coeff = self.rest.copy()
        coeff[9:11] /= float(work.h)**2
        with np.errstate(over="ignore"):
            packed = coeff.astype(np.float32)
        if not np.isfinite(packed).all() or np.any(packed[9:11] <= 0):
            raise FloatingPointError("Neo-Hookean coefficients outside FP32 range")
        multipliers = work.buffer(np.zeros((2, count), np.float32))
        # Adjacent lanes write adjacent corrections for each corner and axis.
        correction = work.buffer(np.empty((4, 3, count), np.float32))
        # Stable order for nodes shared by many tetrahedra. No atomic sum races.
        flat = self.ids.ravel()
        order = np.argsort(flat, kind="stable").astype(np.int32)
        offsets = np.cumsum(np.r_[0, np.bincount(flat, minlength=n)], dtype=np.int32)
        # At sweep k+1 the input is exactly the published-to-scratch result
        # of sweep k. A sticky per-cell counter preserves the first bad sweep.
        guarded = int(work.sweeps_per_check > 1)
        history = work.buffer(np.zeros(count if guarded else 1, np.int32))
        if guarded:
            def intermediate_error(iteration, reason):
                codes = work.read(history)
                bad = codes[codes < 0]
                if len(bad):
                    first = -int(bad.max())
                    return first // 2, ("non-finite elastic residual" if first % 2 else "inverted tetrahedron")
                return iteration, reason

            work.intermediate_error = intermediate_error
        solve = work.bind(_solve, [(count, self.stable, ids, work.buffer(packed), work.position,
                                   work.weights, multipliers, correction, work.frozen, work.stride,
                                   guarded, history)],
                          specialize=("stable", "guarded"))
        gather = work.bind(_apply, [(n, work.buffer(offsets), work.buffer(order), correction,
                                     work.position, work.frozen, work.stride)])
        errors = work.buffer(np.empty(count, np.float64))
        check = work.bind(_residual, [(count, self.stable, ids, work.buffer(coeff), work.position,
                                       multipliers, errors, guarded, history)], specialize=("stable", "guarded"))

        def reset(_prediction, stream=None):
            work.zero(multipliers, stream)
            if guarded:
                work.zero(history, stream)

        def sweep(stream=None):
            solve(stream)
            gather(stream)

        return reset, sweep, work.bind_summary(errors, check)


@tx.func
def _position(x: tx.ndarray(tx.f32, 2), i: tx.i32) -> tx.vec3f:
    return tx.vec3f(x[i, 0], x[i, 1], x[i, 2])


@tx.func
def _column(q: tx.ndarray(tx.f32, 2), i: tx.i32, k: tx.i32,
            u: tx.vec3f, v: tx.vec3f, w: tx.vec3f) -> tx.vec3f:
    return u*q[k, i] + v*q[k+3, i] + w*q[k+6, i]


@tx.func
def _gradient(q: tx.ndarray(tx.f32, 2), i: tx.i32, k: tx.i32,
              a: tx.vec3f, b: tx.vec3f, c: tx.vec3f) -> tx.vec3f:
    return a*q[k, i] + b*q[k+1, i] + c*q[k+2, i]


@tx.func
def _corner(j: tx.i32, a: tx.vec3f, b: tx.vec3f, c: tx.vec3f, d: tx.vec3f) -> tx.vec3f:
    result = a
    if j == 1:
        result = b
    elif j == 2:
        result = c
    elif j == 3:
        result = d
    return result


@tx.kernel(gradient="unsupported")
def _solve(n: tx.i32, stable: tx.i32, ids: tx.ndarray(tx.i32, 2), q: tx.ndarray(tx.f32, 2),
           x: tx.ndarray(tx.f32, 2), weights: tx.ndarray(tx.f32, 1), lm: tx.ndarray(tx.f32, 2),
           correction: tx.ndarray(tx.f32, 3), frozen: tx.ndarray(tx.i32, 1), stride: tx.i32,
           guarded: tx.i32, history: tx.ndarray(tx.i32, 1)):
    for i in tx.range(n):
        if frozen[ids[i, 0] // stride] == 0:
            p = _position(x, ids[i, 0])
            u = _position(x, ids[i, 1]) - p
            v = _position(x, ids[i, 2]) - p
            w = _position(x, ids[i, 3]) - p
            if guarded != 0:
                kprev = history[i]
                if kprev >= 0:
                    history[i] = kprev + 1
                    if kprev > 0:
                        # Certify only well separated positive determinants in FP32.
                        # Six signed triple products, each bounded by ||Ds||_F^3.
                        # 1e-5 exceeds 6*gamma(12) for FP32. With extreme
                        # scales or cancellation use the original FP64 predicate.
                        size2 = tx.dot(u, u) + tx.dot(v, v) + tx.dot(w, w)
                        volume = tx.dot(u, tx.cross(v, w))
                        if not tx.isfinite(lm[0, i]) or not tx.isfinite(lm[1, i]):
                            history[i] = -2*kprev-1
                        if not (size2 > 1.e-18 and size2 < 1.e18 and volume > 1.e-5*size2*tx.sqrt(size2)):
                            base = _point64(x, ids[i, 0])
                            e1 = _point64(x, ids[i, 1]) - base
                            e2 = _point64(x, ids[i, 2]) - base
                            e3 = _point64(x, ids[i, 3]) - base
                            det = tx.dot(e1, tx.cross(e2, e3))
                            if det <= tx.f64(0):
                                history[i] = -2*kprev
                            elif det-det != tx.f64(0):
                                history[i] = -2*kprev-1
            a = _column(q, i, 0, u, v, w)
            b = _column(q, i, 1, u, v, w)
            c = _column(q, i, 2, u, v, w)
            norm2 = tx.dot(a, a) + tx.dot(b, b) + tx.dot(c, c)
            ca = tx.cross(b, c)
            cb = tx.cross(c, a)
            cc = tx.cross(a, b)
            jacobian = tx.dot(a, ca)
            cd = norm2 - 3.0
            factor = 2.0
            if stable != 0:
                cd = tx.sqrt(norm2)
                factor = 0.0
                if cd > 0.0:
                    factor = 1.0 / cd
            ch = jacobian - 1.0 - q[11, i]
            g1 = _gradient(q, i, 0, a, b, c) * factor
            g2 = _gradient(q, i, 3, a, b, c) * factor
            g3 = _gradient(q, i, 6, a, b, c) * factor
            g0 = (g1 + g2 + g3) * -1.0
            h1 = _gradient(q, i, 0, ca, cb, cc)
            h2 = _gradient(q, i, 3, ca, cb, cc)
            h3 = _gradient(q, i, 6, ca, cb, cc)
            h0 = (h1 + h2 + h3) * -1.0
            aa = q[9, i]
            bb = q[10, i]
            ab = 0.0
            for j in tx.static_range(4):
                g = _corner(j, g0, g1, g2, g3)
                h = _corner(j, h0, h1, h2, h3)
                inv_mass = weights[ids[i, j]]
                aa += inv_mass * tx.dot(g, g)
                bb += inv_mass * tx.dot(h, h)
                if stable != 0:
                    ab += inv_mass * tx.dot(g, h)
            rd = -(cd + q[9, i]*lm[0, i])
            rh = -(ch + q[10, i]*lm[1, i])
            # Solve the coupled local block for the stable energy. The split
            # variant uses two independent scalar Jacobi updates at the same x.
            dh = (rh - ab/aa*rd) / (bb - ab/aa*ab)
            dd = (rd - ab*dh) / aa
            dd *= 0.9
            dh *= 0.9
            lm[0, i] += dd
            lm[1, i] += dh
            for j in tx.static_range(4):
                g = _corner(j, g0, g1, g2, g3)
                h = _corner(j, h0, h1, h2, h3)
                inv_mass = weights[ids[i, j]]
                delta = g*(inv_mass*dd) + h*(inv_mass*dh)
                for k in tx.static_range(3):
                    correction[j, k, i] = delta[k]


@tx.kernel(gradient="unsupported")
def _apply(n: tx.i32, offsets: tx.ndarray(tx.i32, 1), order: tx.ndarray(tx.i32, 1),
           correction: tx.ndarray(tx.f32, 3), x: tx.ndarray(tx.f32, 2),
           frozen: tx.ndarray(tx.i32, 1), stride: tx.i32):
    for i in tx.range(n):
        if frozen[i // stride] == 0:
            delta = tx.vec3f(0., 0., 0.)
            for j in range(offsets[i], offsets[i+1]):
                r = order[j]
                cell = r // 4
                corner = r % 4
                delta = delta + tx.vec3f(correction[corner, 0, cell], correction[corner, 1, cell],
                                         correction[corner, 2, cell])
            for axis in tx.static_range(3):
                x[i, axis] += delta[axis]


@tx.kernel(gradient="unsupported")
def _residual(n: tx.i32, stable: tx.i32, ids: tx.ndarray(tx.i32, 2), q: tx.ndarray(tx.f64, 2),
              x: tx.ndarray(tx.f32, 2), lm: tx.ndarray(tx.f32, 2), errors: tx.ndarray(tx.f64, 1),
              guarded: tx.i32, history: tx.ndarray(tx.i32, 1)):
    for i in tx.range(n):
        p = _point64(x, ids[i, 0])
        u = _point64(x, ids[i, 1]) - p
        v = _point64(x, ids[i, 2]) - p
        w = _point64(x, ids[i, 3]) - p
        a = u*q[0, i] + v*q[3, i] + w*q[6, i]
        b = u*q[1, i] + v*q[4, i] + w*q[7, i]
        c = u*q[2, i] + v*q[5, i] + w*q[8, i]
        norm2 = tx.dot(a, a) + tx.dot(b, b) + tx.dot(c, c)
        cd = norm2 - tx.f64(3)
        if stable != 0:
            cd = tx.sqrt(norm2)
        jacobian = tx.dot(a, tx.cross(b, c))
        rd = cd + q[9, i]*tx.f64(lm[0, i])
        rh = jacobian - tx.f64(1) - q[11, i] + q[10, i]*tx.f64(lm[1, i])
        worst = rd
        if rd < tx.f64(0):
            worst = -rd
        if rh < tx.f64(0):
            rh = -rh
        if rh > worst:
            worst = rh
        # LLVM lacks an f64 isfinite intrinsic. Non-finite minus itself is NaN.
        if rd - rd != tx.f64(0) or rh - rh != tx.f64(0):
            worst = tx.f64(-3)
        if tx.dot(u, tx.cross(v, w)) <= tx.f64(0):
            worst = tx.f64(-1)
        if guarded != 0:
            if history[i] < 0:
                worst = tx.f64(-1)
        errors[i] = worst
