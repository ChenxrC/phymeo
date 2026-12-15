"""Resolve and expand the independent position, velocity and drive layouts."""

from dataclasses import dataclass

import numpy as np

from ...core.validation import finite_real


@dataclass(frozen=True, slots=True)
class Coordinate:
    q: int
    v: int
    drive: int


def resolve_joint(scene, joint):
    """Resolve a source through its asset, including floating root and drive reordering."""
    if scene.lookup(joint.asset, "joint", joint.source_name) != joint:
        raise ValueError("joint source does not match the model")
    row = scene.instance(joint.asset)
    record = row.record
    count = len(record.names["joint"])
    q0, v0 = record.nq - count, record.nv - count
    if (q0, v0) not in ((0, 0), (7, 6)):
        raise ValueError("actuation requires scalar joint coordinates")
    qi, vi = q0 + joint.local_index, v0 + joint.local_index
    channels = [
        i
        for i, pair in enumerate(zip(record.drive_q_indices, record.drive_v_indices))
        if pair == (qi, vi)
    ]
    if len(channels) != 1:
        raise ValueError(f"{joint.source_name} requires one configured drive channel")
    d = channels[0]
    if row.kp[d] or row.kd[d]:
        raise ValueError("explicit actuators require zero legacy drive gains on the same joint")
    return Coordinate(
        scene.q_slice(joint.asset).start + qi,
        scene.v_slice(joint.asset).start + vi,
        scene.drive_slice(joint.asset).start + d,
    )


def expand_gains(row, size, *, v_offset=0):
    """Expand drive-order gains and caps to the backend's scalar velocity order."""
    indices = [i - v_offset for i in row.record.drive_v_indices]
    kp, kd, cap = np.zeros(size), np.zeros(size), np.zeros(size)
    kp[indices], kd[indices], cap[indices] = row.kp, row.kd, row.effort_limit
    return kp, kd, cap


def expand_command(row, target, rate, effort, limits, *, q_offset=0, v_offset=0):
    """Preserve passive coordinates and explicitly disable their drive channels."""
    qi = [i - q_offset for i in row.record.drive_q_indices]
    vi = [i - v_offset for i in row.record.drive_v_indices]
    n = row.record.nv - v_offset
    q, qd, ff, cap = row.q[q_offset:].copy(), np.zeros(n), np.zeros(n), np.zeros(n)
    q[qi], qd[vi], ff[vi], cap[vi] = target, rate, effort, limits
    return q, qd, ff, cap


def sample_motion(transmission, coords, q, qd):
    local = tuple(float(q[c.q]) for c in coords)
    position, jacobian = transmission.position_jacobian(local)
    row = tuple(finite_real(r, "transmission Jacobian") for r in jacobian)
    if len(row) != len(coords):
        raise ValueError("transmission Jacobian requires one entry per joint")
    velocity = sum(r * float(qd[c.v]) for r, c in zip(row, coords, strict=True))
    return (
        finite_real(position, "actuator position"),
        finite_real(velocity, "actuator velocity"),
        row,
    )
