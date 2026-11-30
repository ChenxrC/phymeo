"""TYX sample kernels for collision query tests."""

import tyx as tx

from phymeo.backends._tyx_convex_query_kernels import (
    affine_simplex_coordinate,
    retained_candidate_fixed,
)
from phymeo.backends._tyx_convex_support_family import (
    curved_support_x,
    curved_support_y,
    curved_support_z,
)


def _support_samples(
    count: tx.i32,
    kind: tx.i32,
    dims: tx.ndarray(tx.f32, 1),
    directions: tx.ndarray(tx.f32, 2),
    output: tx.ndarray(tx.f32, 2),
):
    for i in tx.range(count):
        output[i, 0] = curved_support_x(
            kind, directions[i, 0], directions[i, 1], directions[i, 2], dims[0], dims[1], dims[2]
        )
        output[i, 1] = curved_support_y(
            kind, directions[i, 0], directions[i, 1], directions[i, 2], dims[0], dims[1], dims[2]
        )
        output[i, 2] = curved_support_z(
            kind, directions[i, 0], directions[i, 1], directions[i, 2], dims[0], dims[1], dims[2]
        )


def _samples(
    count: tx.i32,
    sizes: tx.ndarray(tx.i32, 1),
    points: tx.ndarray(tx.f32, 3),
    raw_weights: tx.ndarray(tx.f32, 2),
    poison: tx.ndarray(tx.f32, 1),
    output: tx.ndarray(tx.f32, 2),
    normalized: tx.ndarray(tx.f32, 2),
):
    for row in tx.range(count):
        n = sizes[row]
        total = raw_weights[row, 0]
        if n > 1:
            total = total + raw_weights[row, 1]
        if n > 2:
            total = total + raw_weights[row, 2]
        if n > 3:
            total = total + raw_weights[row, 3]
        w1 = poison[row]
        w2 = poison[row]
        w3 = poison[row]
        for k in tx.static_range(4):
            normalized[row, k] = 0.0
            if k < n:
                normalized[row, k] = raw_weights[row, k] / total
        if n > 1:
            w1 = raw_weights[row, 1] / total
        if n > 2:
            w2 = raw_weights[row, 2] / total
        if n > 3:
            w3 = raw_weights[row, 3] / total
        for axis in tx.static_range(3):
            pivot = points[row, 0, axis]
            e1 = poison[row]
            e2 = poison[row]
            e3 = poison[row]
            if n > 1:
                e1 = points[row, 1, axis] - pivot
            if n > 2:
                e2 = points[row, 2, axis] - pivot
            if n > 3:
                e3 = points[row, 3, axis] - pivot
            output[row, axis] = affine_simplex_coordinate(n, pivot, e1, e2, e3, w1, w2, w3)


def _predicate_samples(
    count: tx.i32,
    integers: tx.ndarray(tx.i32, 2),
    floats: tx.ndarray(tx.f32, 2),
    actual: tx.ndarray(tx.i32, 1),
):
    for row in tx.range(count):
        actual[row] = retained_candidate_fixed(
            integers[row, 0],
            integers[row, 1],
            integers[row, 2],
            integers[row, 3],
            floats[row, 0],
            floats[row, 1],
            floats[row, 2],
            floats[row, 3],
            floats[row, 4],
            floats[row, 5],
            floats[row, 6],
            floats[row, 7],
            floats[row, 8],
            floats[row, 9],
            floats[row, 10],
            floats[row, 11],
            floats[row, 12],
            floats[row, 13],
            floats[row, 14],
            floats[row, 15],
            integers[row, 4],
            integers[row, 5],
            integers[row, 6],
            integers[row, 7],
        )
