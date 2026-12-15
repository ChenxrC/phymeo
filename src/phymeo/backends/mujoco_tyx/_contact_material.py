# Copyright 2021 DeepMind Technologies Limited
# Copyright 2026 Phymeo contributors. Apache-2.0; see LICENSE and NOTICE.
# Material semantics follow MuJoCo 3.3.7.
"""Compile immutable contact materials; no state or contact response on CPU."""

import numpy as np


def compile_materials(kinds, params, h, impratio, constants, memory_limit_bytes):
    """Deduplicate original binary64 materials, retain high/low FP32 coefficients.

    Table fields: seven original mixed solref/solimp values, clamped lo/hi,
    width/mid/power, K/B, isotropic friction, inverse weight, impratio, minimum.
    Body identity is excluded from deduplication; its inverse weight is included.
    """
    params = np.asarray(params, dtype=np.float64)
    if (
        params.shape != (len(kinds), 12)
        or not np.isfinite(params).all()
        or np.any(params[:, [0, 11]] < 0)
    ):
        raise ValueError("invalid static contact parameters")
    minimum, minimp, maximp, minmu = constants
    signatures = np.column_stack((kinds[:, 1], params))
    unique, ids = np.unique(signatures, axis=0, return_inverse=True)
    n = len(unique)
    # Check both device storage and bounded binary64 compilation scratch first.
    if n * n * 18 * 16 + ids.size * 4 > memory_limit_bytes:
        raise MemoryError("contact material table exceeds memory budget")
    table = np.empty((n * n, 18), dtype=np.float64)
    for a in range(n):
        for b in range(n):
            pa, pb = unique[a, 1:], unique[b, 1:]
            s1, s2 = pa[0], pb[0]
            mix = 0.5
            if s1 >= minimum or s2 >= minimum:
                mix = s1 / max(minimum, s1 + s2)
                if s1 < minimum:
                    mix = 0.0
                elif s2 < minimum:
                    mix = 1.0
            priority = unique[a, 0] - unique[b, 0]
            if priority:
                mix = float(priority > 0)
            raw = mix * pa[1:8] + (1 - mix) * pb[1:8]
            if priority == 0 and (pa[1] <= 0 or pb[1] <= 0):
                raw[:2] = np.minimum(pa[1:3], pb[1:3])
            tc, dr = raw[:2]
            if (tc > 0 and dr <= 0) or (tc <= 0 and dr > 0):
                tc, dr = 0.02, 1.0
            if tc > 0:
                tc = max(tc, 2 * h)
            lo, hi = np.clip(raw[2:4], minimp, maximp)
            width, mid, power = max(0.0, raw[4]), np.clip(raw[5], minimp, maximp), max(1.0, raw[6])
            K = (
                1 / max(minimum, hi * hi * tc * tc * dr * dr)
                if tc > 0
                else -tc / max(minimum, hi * hi)
            )
            B = 2 / max(minimum, hi * tc) if dr > 0 else -dr / max(minimum, hi)
            friction = max(pa[8], pb[8]) if priority == 0 else (pa[8] if priority > 0 else pb[8])
            table[a * n + b] = np.r_[
                raw,
                lo,
                hi,
                width,
                mid,
                power,
                K,
                B,
                max(minmu, friction),
                pa[11] + pb[11],
                max(minimum, impratio),
                minimum,
            ]
    high = table.astype(np.float32)
    low = (table - high).astype(np.float32)
    if not np.isfinite(high).all() or not np.isfinite(low).all():
        raise ValueError("contact material exceeds finite two-lane range")
    return ids.astype(np.int32), np.stack((high, low), axis=-1)
