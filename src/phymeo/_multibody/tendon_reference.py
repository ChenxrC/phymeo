"""Evaluate reference wrap geometry with the frontend's native wrap routine."""

import numpy as np
from tyx.compat import warp as wp

from mujoco_tyx._src.util_misc import wrap

from ._src.types import MJ_MAXVAL, WrapType


@wp.kernel
def _wrap_reference(first: wp.array[wp.vec3], last: wp.array[wp.vec3],
                    center: wp.array[wp.vec3], orientation: wp.array[wp.mat33],
                    radius: wp.array[float], kind: wp.array[int], side: wp.array[wp.vec3],
                    length: wp.array[float], entry: wp.array[wp.vec3], exit: wp.array[wp.vec3]):
    i = wp.tid()
    arc, a, b = wrap(first[i], last[i], center[i], orientation[i], radius[i], kind[i], side[i])
    length[i] = arc
    entry[i] = a
    exit[i] = b


def reference_wraps(paths):
    """Return arc length and two tangent points for each cold input row."""
    first, last, center, orientation, radius, kind, side = zip(*paths, strict=True)
    side = [point if point is not None else (MJ_MAXVAL,) * 3 for point in side]
    with wp.ScopedDevice("cpu"), wp.use_cpu_mode("cpu_llvm"):
        arc = wp.empty(len(paths), dtype=float)
        entry = wp.empty(len(paths), dtype=wp.vec3)
        exit = wp.empty(len(paths), dtype=wp.vec3)
        wp.launch(_wrap_reference, dim=len(paths), inputs=[
            wp.array(np.asarray(first), dtype=wp.vec3), wp.array(np.asarray(last), dtype=wp.vec3),
            wp.array(np.asarray(center), dtype=wp.vec3), wp.array(np.asarray(orientation), dtype=wp.mat33),
            wp.array(np.asarray(radius), dtype=float),
            wp.array([int(WrapType.SPHERE if k == "sphere" else WrapType.CYLINDER) for k in kind],
                     dtype=int),
            wp.array(np.asarray(side), dtype=wp.vec3),
        ], outputs=[arc, entry, exit])
        return tuple(zip(arc.numpy(), entry.numpy(), exit.numpy(), strict=True))
