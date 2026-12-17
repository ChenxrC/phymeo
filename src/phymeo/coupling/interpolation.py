"""Interpolate predicted joint endpoints, leaving the accepted frame untouched."""


class Linear:
    def __call__(self, start, end, *, time, dt):
        t = time / dt
        result = start.snapshot()
        result.joint_q[:] = (1 - t) * start.joint_q + t * end.joint_q
        result.joint_qd[:] = (1 - t) * start.joint_qd + t * end.joint_qd
        return result


class Hermite:
    """Cubic position interpolation with the derivative as velocity."""

    def __call__(self, start, end, *, time, dt):
        if start.joint_q.shape != start.joint_qd.shape:
            raise ValueError("Hermite requires scalar joint coordinates")
        t = time / dt
        delta = end.joint_q - start.joint_q
        v0, v1 = start.joint_qd, end.joint_qd
        result = start.snapshot()
        result.joint_q[:] += t**2 * (3 - 2 * t) * delta + dt * t * (1 - t) * ((1 - t) * v0 - t * v1)
        result.joint_qd[:] = (
            6 * t * (1 - t) * delta / dt + (1 - t) * (1 - 3 * t) * v0 + t * (3 * t - 2) * v1
        )
        return result
