"""Private, autonomous PHYMEO multibody preparation and CUDA Host peripherals."""
from contextlib import contextmanager

from mujoco_tyx._src.support import contact_force

from .postconstraint import PostConstraintWorkspace
from .workspace import prepare_workspace

__all__ = ["contact_force", "PostConstraintWorkspace", "prepare_workspace"]


@contextmanager
def cpu_execution_scope():
    """Run host-side model operations on CPU independently of the solver device."""
    from tyx.compat import warp as wp

    with wp.ScopedDevice("cpu"), wp.use_cpu_mode("cpu_llvm"):
        yield
