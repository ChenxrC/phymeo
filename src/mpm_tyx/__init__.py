"""Implicit MPM on TYX, with Newton model and state interoperability."""

from ._compute import wp as _compute_wp
from ._storage import wp as model_wp
from .solver_implicit_mpm import SolverImplicitMPM

if model_wp is not _compute_wp:
    from ._interop import solver_for_warp_model

    SolverImplicitMPM = solver_for_warp_model(SolverImplicitMPM)

__all__ = ["SolverImplicitMPM", "model_wp"]
