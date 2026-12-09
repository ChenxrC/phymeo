"""Prepare the single owner of PhyCore's world-frame gravity rows."""

import numpy as np


def compile_world_gravity(rows):
    if rows is None:
        return ()
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray(rows, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 3 or not len(values) or not np.isfinite(values).all():
        raise ValueError("world gravity requires nonempty finite float32 vec3 rows")
    return tuple(tuple(row) for row in values.tolist())
