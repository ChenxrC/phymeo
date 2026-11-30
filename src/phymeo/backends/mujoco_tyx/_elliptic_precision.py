# Copyright 2026 Phymeo contributors. Apache-2.0; see LICENSE and NOTICE.
"""Compensated scalar helpers shared by response and line search."""

import tyx as tx

from ._two_lane import div_hi, div_lo, mul_hi, mul_lo


@tx.func
def scalar_saturated(r: tx.f32, rl: tx.f32, d: tx.f32, loss: tx.f32) -> tx.i32:
    return (
        1
        if (
            mul_hi(d, 0.0, r, rl) > loss
            or mul_hi(d, 0.0, r, rl) < -loss
            or (mul_hi(d, 0.0, r, rl) == loss and mul_lo(d, 0.0, r, rl) > 0.0)
            or (mul_hi(d, 0.0, r, rl) == -loss and mul_lo(d, 0.0, r, rl) < 0.0)
        )
        else 0
    )


@tx.func
def tangent_force(
    f: tx.f32, fl: tx.f32, u: tx.f32, ul: tx.f32, t: tx.f32, tl: tx.f32, friction: tx.f32
) -> tx.f32:
    return mul_hi(
        div_hi(-f, -fl, t, tl),
        div_lo(-f, -fl, t, tl),
        mul_hi(u, ul, friction, 0.0),
        mul_lo(u, ul, friction, 0.0),
    )


@tx.func
def scalar_force_precise(r: tx.f32, rl: tx.f32, d: tx.f32, loss: tx.f32, kind: tx.i32) -> tx.f32:
    return (
        tx.max(-loss, tx.min(loss, mul_hi(-d, 0.0, r, rl)))
        if kind == 1
        else (
            tx.max(0.0, mul_hi(-d, 0.0, r, rl))
            if kind == 3 or kind == 4
            else mul_hi(-d, 0.0, r, rl)
        )
    )
