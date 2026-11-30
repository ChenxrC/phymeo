"""TYX kernels exercised by the native task and device-control tests."""

import tyx as tx


def consume(
    count: tx.i32,
    width: tx.i32,
    observation: tx.ndarray(tx.f32, 2),
    reward: tx.ndarray(tx.f32, 1),
    terminated: tx.ndarray(tx.i32, 1),
    output: tx.ndarray(tx.f32, 1),
):
    for w in tx.range(count):
        value = reward[w] + 100.0 * terminated[w]
        for feature in range(width):
            value = value + observation[w, feature] * (feature + 1)
        output[w] = value


consume = tx.kernel(consume)


def policy(
    count: tx.i32,
    nu: tx.i32,
    nv: tx.i32,
    nbody: tx.i32,
    observation: tx.ndarray(tx.f32, 2),
    ctrl: tx.ndarray(tx.f32, 2),
    force: tx.ndarray(tx.f32, 2),
    wrench: tx.ndarray(tx.f32, 3),
):
    for w in tx.range(count):
        for i in range(nu):
            ctrl[w, i] = 0.02 + 0.1 * observation[w, 0]
        for i in range(nv):
            force[w, i] = 0.01 * (i + 1) * observation[w, 1]
        for b in range(nbody):
            for i in range(6):
                wrench[w, b, i] = 0.0
                if b == nbody - 1:
                    wrench[w, b, i] = 0.002 * (i + 1) * observation[w, 0]


policy = tx.kernel(policy)
