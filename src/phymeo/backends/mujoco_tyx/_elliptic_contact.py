# Copyright 2021 DeepMind Technologies Limited
# Copyright 2026 Phymeo contributors
# Apache-2.0; see LICENSE and NOTICE in this package.
# Contact objective follows MuJoCo 3.3.7 engine_core_constraint.c::mj_constraintUpdate_impl.
"""Device constitutive operator for condim=3 elliptic contact.

Inputs are constraint residual acceleration J*qacc-aref and original impedance
parameters. This computes contact-space force, cost and Hessian; it does not
invent a penalty spring, integrate motion or claim a converged coupled solve.
"""

from dataclasses import dataclass
from threading import RLock

import numpy as np
import tyx as tx

from ._elliptic_precision import tangent_force
from ._two_lane import add_hi, add_lo, div_hi, div_lo, mul_hi, mul_lo, sqrt_hi, sqrt_lo


@tx.kernel
def evaluate(
    count: tx.i32,
    precision: tx.i32,
    residual_low: tx.ndarray(tx.f32, 2),
    residual: tx.ndarray(tx.f32, 2),
    inverse_regularization: tx.ndarray(tx.f32, 2),
    friction: tx.ndarray(tx.f32, 2),
    mu: tx.ndarray(tx.f32, 1),
    eligible: tx.ndarray(tx.i32, 1),
    force: tx.ndarray(tx.f32, 2),
    hessian: tx.ndarray(tx.f32, 3),
    cost: tx.ndarray(tx.f32, 1),
    state: tx.ndarray(tx.i32, 1),
    status: tx.ndarray(tx.i32, 1),
):
    for row in tx.range(count):
        status[row] = 0
        state[row] = -1
        cost[row] = 0.0
        for i in tx.static_range(3):
            force[row, i] = 0.0
            for j in tx.static_range(3):
                hessian[row, i, j] = 0.0
        if eligible[row] != 1:
            status[row] = 2
        m = mu[row]
        if not tx.isfinite(m) or m <= 0.0:
            status[row] = 1
        for i in tx.static_range(3):
            if (
                not tx.isfinite(residual[row, i])
                or (precision == 1 and not tx.isfinite(residual_low[row, i]))
                or not tx.isfinite(inverse_regularization[row, i])
                or inverse_regularization[row, i] <= 0.0
            ):
                status[row] = 1
        for i in tx.static_range(2):
            if not tx.isfinite(friction[row, i]) or friction[row, i] <= 0.0:
                status[row] = 1
        if status[row] == 0:
            # Native cone regularization has D_t = D_n * friction_t^2 / mu^2.
            # Reject incompatible supplied parameters rather than changing law.
            for i in tx.static_range(2):
                expected = (
                    inverse_regularization[row, 0] * (friction[row, i] / m) * (friction[row, i] / m)
                )
                if not tx.isfinite(expected) or tx.abs(
                    expected - inverse_regularization[row, i + 1]
                ) > 2e-5 * tx.max(expected, inverse_regularization[row, i + 1]):
                    status[row] = 3
        if status[row] == 0:
            cf_r0 = residual[row, 0]
            cf_r1 = residual[row, 1]
            cf_r2 = residual[row, 2]
            cf_l0 = 0.0
            cf_l1 = 0.0
            cf_l2 = 0.0
            if precision == 1:
                cf_l0 = residual_low[row, 0]
                cf_l1 = residual_low[row, 1]
                cf_l2 = residual_low[row, 2]

            cf_u1 = mul_hi(cf_r1, cf_l1, friction[row, 0], 0.0)
            cf_ul1 = mul_lo(cf_r1, cf_l1, friction[row, 0], 0.0)
            cf_u2 = mul_hi(cf_r2, cf_l2, friction[row, 1], 0.0)
            cf_ul2 = mul_lo(cf_r2, cf_l2, friction[row, 1], 0.0)
            cf_s1 = mul_hi(cf_u1, cf_ul1, cf_u1, cf_ul1)
            cf_sl1 = mul_lo(cf_u1, cf_ul1, cf_u1, cf_ul1)
            cf_s2 = mul_hi(cf_u2, cf_ul2, cf_u2, cf_ul2)
            cf_sl2 = mul_lo(cf_u2, cf_ul2, cf_u2, cf_ul2)
            cf_sq = add_hi(cf_s1, cf_sl1, cf_s2, cf_sl2)
            cf_sql = add_lo(cf_s1, cf_sl1, cf_s2, cf_sl2)
            cf_t = 0.0
            cf_tl = 0.0
            if cf_sq > 0.0:
                cf_t = sqrt_hi(cf_sq, cf_sql)
                cf_tl = sqrt_lo(cf_sq, cf_sql)
            cf_delta = add_hi(cf_r0, cf_l0, -cf_t, -cf_tl)
            cf_dl = add_lo(cf_r0, cf_l0, -cf_t, -cf_tl)
            cf_m2 = mul_hi(mu[row], 0.0, mu[row], 0.0)
            cf_m2l = mul_lo(mu[row], 0.0, mu[row], 0.0)
            cf_ph = mul_hi(cf_m2, cf_m2l, cf_r0, cf_l0)
            cf_pl = mul_lo(cf_m2, cf_m2l, cf_r0, cf_l0)
            cf_bottom = add_hi(cf_ph, cf_pl, cf_t, cf_tl)
            cf_bl = add_lo(cf_ph, cf_pl, cf_t, cf_tl)
            cf_region = 4
            if cf_delta > 0.0 or (cf_delta == 0.0 and cf_dl >= 0.0):
                cf_region = 0
            elif cf_bottom < 0.0 or (cf_bottom == 0.0 and cf_bl <= 0.0):
                cf_region = 1
            cf_den = add_hi(1.0, 0.0, cf_m2, cf_m2l)
            cf_denl = add_lo(1.0, 0.0, cf_m2, cf_m2l)
            cf_alpha = div_hi(inverse_regularization[row, 0], 0.0, cf_den, cf_denl)
            cf_al = div_lo(inverse_regularization[row, 0], 0.0, cf_den, cf_denl)
            cf_f0 = 0.0
            cf_f0l = 0.0
            cf_f1 = 0.0
            cf_f2 = 0.0
            if cf_region == 1:
                cf_f0 = mul_hi(-inverse_regularization[row, 0], 0.0, cf_r0, cf_l0)
                cf_f1 = mul_hi(-inverse_regularization[row, 1], 0.0, cf_r1, cf_l1)
                cf_f2 = mul_hi(-inverse_regularization[row, 2], 0.0, cf_r2, cf_l2)
            elif cf_region == 4:
                cf_f0 = mul_hi(-cf_alpha, -cf_al, cf_delta, cf_dl)
                cf_f0l = mul_lo(-cf_alpha, -cf_al, cf_delta, cf_dl)
                cf_f1 = tangent_force(cf_f0, cf_f0l, cf_u1, cf_ul1, cf_t, cf_tl, friction[row, 0])
                cf_f2 = tangent_force(cf_f0, cf_f0l, cf_u2, cf_ul2, cf_t, cf_tl, friction[row, 1])

            state[row] = cf_region
            force[row, 0] = cf_f0
            force[row, 1] = cf_f1
            force[row, 2] = cf_f2
            if cf_region == 1:
                value = 0.0
                value_low = 0.0
                for i in tx.static_range(3):
                    rl = 0.0
                    if precision == 1:
                        rl = residual_low[row, i]
                    ph = mul_hi(residual[row, i], rl, residual[row, i], rl)
                    pl = mul_lo(residual[row, i], rl, residual[row, i], rl)
                    qh = mul_hi(0.5 * inverse_regularization[row, i], 0.0, ph, pl)
                    ql = mul_lo(0.5 * inverse_regularization[row, i], 0.0, ph, pl)
                    nh = add_hi(value, value_low, qh, ql)
                    value_low = add_lo(value, value_low, qh, ql)
                    value = nh
                    hessian[row, i, i] = inverse_regularization[row, i]
                cost[row] = value
            elif cf_region == 4:
                ph = mul_hi(cf_delta, cf_dl, cf_delta, cf_dl)
                pl = mul_lo(cf_delta, cf_dl, cf_delta, cf_dl)
                cost[row] = mul_hi(0.5 * cf_alpha, 0.5 * cf_al, ph, pl)
                hessian[row, 0, 0] = cf_alpha
                ratio = div_hi(cf_r0, cf_l0, cf_t, cf_tl)
                ratio_low = div_lo(cf_r0, cf_l0, cf_t, cf_tl)
                diagonal = div_hi(-cf_delta, -cf_dl, cf_t, cf_tl)
                diagonal_low = div_lo(-cf_delta, -cf_dl, cf_t, cf_tl)
                for i in tx.static_range(2):
                    ui = cf_u1
                    uil = cf_ul1
                    if i == 1:
                        ui = cf_u2
                        uil = cf_ul2
                    unit_i = div_hi(ui, uil, cf_t, cf_tl)
                    unit_il = div_lo(ui, uil, cf_t, cf_tl)
                    ph = mul_hi(-cf_alpha, -cf_al, unit_i, unit_il)
                    pl = mul_lo(-cf_alpha, -cf_al, unit_i, unit_il)
                    cross = mul_hi(ph, pl, friction[row, i], 0.0)
                    hessian[row, 0, i + 1] = cross
                    hessian[row, i + 1, 0] = cross
                    for j in tx.static_range(2):
                        uj = cf_u1
                        ujl = cf_ul1
                        if j == 1:
                            uj = cf_u2
                            ujl = cf_ul2
                        unit_j = div_hi(uj, ujl, cf_t, cf_tl)
                        unit_jl = div_lo(uj, ujl, cf_t, cf_tl)
                        ph = mul_hi(unit_i, unit_il, unit_j, unit_jl)
                        pl = mul_lo(unit_i, unit_il, unit_j, unit_jl)
                        vh = mul_hi(ph, pl, ratio, ratio_low)
                        vl = mul_lo(ph, pl, ratio, ratio_low)
                        if i == j:
                            nh = add_hi(vh, vl, diagonal, diagonal_low)
                            vl = add_lo(vh, vl, diagonal, diagonal_low)
                            vh = nh
                        ph = mul_hi(vh, vl, cf_alpha, cf_al)
                        pl = mul_lo(vh, vl, cf_alpha, cf_al)
                        fh = mul_hi(friction[row, i], 0.0, friction[row, j], 0.0)
                        fl = mul_lo(friction[row, i], 0.0, friction[row, j], 0.0)
                        hessian[row, i + 1, j + 1] = mul_hi(ph, pl, fh, fl)
            if not tx.isfinite(cost[row]):
                status[row] = 4
            for i in tx.static_range(3):
                if not tx.isfinite(force[row, i]):
                    status[row] = 4
                for j in tx.static_range(3):
                    if not tx.isfinite(hessian[row, i, j]):
                        status[row] = 4
        if status[row] != 0:
            state[row] = -1
            cost[row] = 0.0
            for i in tx.static_range(3):
                force[row, i] = 0.0
                for j in tx.static_range(3):
                    hessian[row, i, j] = 0.0


@dataclass(frozen=True)
class ContactResponse:
    workspace: object
    generation: int

    def read(self):
        """Explicit diagnostic download; invalid rows remain marked invalid."""
        return self.workspace._read(self)


class EllipticContactWorkspace:
    """Reusable device-only evaluation with explicit host convenience boundary.

    A solver supplies residuals, parameters and geometrically eligible rows on
    the same device. This operator alone is not a friction/dynamics solver.
    """

    def __init__(
        self, count, *, mode="cuda", cache_root=None, memory_limit_bytes=256 * 1024 * 1024
    ):
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 1048576:
            raise ValueError("contact count must be in 1..1048576")
        if mode not in ("cuda", "interpret"):
            raise ValueError("explicit cuda or interpret mode required")
        self.count, self.mode = count, mode
        self._lock, self._generation, self.closed = RLock(), 0, False
        self._buffers = {}
        self.layouts = {
            "residual": ((count, 3), np.float32),
            "inverse_regularization": ((count, 3), np.float32),
            "friction": ((count, 2), np.float32),
            "mu": ((count,), np.float32),
            "eligible": ((count,), np.int32),
            "residual_low": ((count, 3), np.float32),
            "force": ((count, 3), np.float32),
            "hessian": ((count, 3, 3), np.float32),
            "cost": ((count,), np.float32),
            "state": ((count,), np.int32),
            "status": ((count,), np.int32),
        }
        self.owned_bytes = sum(
            int(np.prod(shape)) * np.dtype(dtype).itemsize for shape, dtype in self.layouts.values()
        )
        if self.owned_bytes > memory_limit_bytes:
            raise MemoryError("contact response allocation exceeds budget")
        self.runtime = tx.Runtime(
            backend="cuda" if mode == "cuda" else "cpu", cache_root=cache_root
        )
        try:
            with self.runtime.activate():
                for name, (shape, dtype) in self.layouts.items():
                    value = np.zeros(shape, dtype)
                    self._buffers[name] = tx.cuda.array(value) if mode == "cuda" else value
        except BaseException:
            self.close()
            raise

    def _check(self):
        if self.closed:
            raise RuntimeError("contact workspace closed")

    def evaluate_device(
        self, residual, inverse_regularization, friction, mu, eligible, *, residual_low=None
    ):
        """Borrow device arrays; caller retains and synchronizes external producers."""
        with self._lock:
            self._check()
            self._generation += 1
            values = (residual, inverse_regularization, friction, mu, eligible)
            for name, value in zip(tuple(self.layouts)[:5], values, strict=True):
                shape, dtype = self.layouts[name]
                if self.mode == "cuda" and (
                    not isinstance(value, tx.cuda.Array) or value.device_ordinal != 0
                ):
                    raise ValueError("same-device TYX CUDA arrays required")
                if tuple(value.shape) != shape or np.dtype(value.dtype) != np.dtype(dtype):
                    raise ValueError("contact input shape/dtype mismatch")
            low = self._buffers["residual_low"] if residual_low is None else residual_low
            if residual_low is not None:
                if self.mode == "cuda" and (
                    not isinstance(low, tx.cuda.Array) or low.device_ordinal != 0
                ):
                    raise ValueError("same-device TYX CUDA residual low array required")
                if tuple(low.shape) != (self.count, 3) or np.dtype(low.dtype) != np.dtype(
                    np.float32
                ):
                    raise ValueError("residual low shape/dtype mismatch")
            with self.runtime.activate():
                evaluate(
                    self.count,
                    int(residual_low is not None),
                    low,
                    *values,
                    *(self._buffers[k] for k in ("force", "hessian", "cost", "state", "status")),
                    mode=self.mode,
                )
                self.runtime.sync()
            return ContactResponse(self, self._generation)

    def evaluate(
        self, residual, inverse_regularization, friction, mu, eligible, *, residual_low=None
    ):
        with self._lock:
            self._check()
            self._generation += 1
            for name, value in zip(
                tuple(self.layouts)[:5],
                (residual, inverse_regularization, friction, mu, eligible),
                strict=True,
            ):
                shape, dtype = self.layouts[name]
                array = np.asarray(value)
                if array.shape != shape or array.dtype != np.dtype(dtype):
                    raise ValueError("contact input shape/dtype mismatch")
                if self.mode == "cuda":
                    self._buffers[name].copy_from(array)
                else:
                    self._buffers[name][...] = array
            low = None
            if residual_low is not None:
                low = np.asarray(residual_low)
                if low.shape != (self.count, 3) or low.dtype != np.dtype(np.float32):
                    raise ValueError("residual low shape/dtype mismatch")
                if self.mode == "cuda":
                    self._buffers["residual_low"].copy_from(low)
                else:
                    self._buffers["residual_low"][...] = low
                low = self._buffers["residual_low"]
            return self.evaluate_device(
                *(self._buffers[k] for k in tuple(self.layouts)[:5]), residual_low=low
            )

    def _read(self, result):
        with self._lock:
            self._check()
            if result.workspace is not self or result.generation != self._generation:
                raise RuntimeError("contact response expired")
            data = {}
            for name in ("force", "hessian", "cost", "state", "status"):
                value = self._buffers[name]
                data[name] = value.to_numpy() if self.mode == "cuda" else value.copy()
                data[name].setflags(write=False)
            return data

    def close(self):
        with self._lock:
            if not self.closed:
                self.closed = True
                try:
                    self.runtime.close()
                finally:
                    for value in self._buffers.values():
                        if hasattr(value, "free"):
                            value.free()

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()
