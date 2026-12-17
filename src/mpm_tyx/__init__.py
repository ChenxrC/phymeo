"""Implicit MPM with TYX particle storage and compute."""

from ._compute import wp as model_wp
from ._particles import ParticleBinding
from .solver_implicit_mpm import SolverImplicitMPM as _Solver


class SolverImplicitMPM(_Solver):
    """Bind native particle storage, or adapt a caller-supplied Newton model."""

    def __new__(cls, model, *args, **kwargs):
        if not isinstance(model, ParticleBinding):
            from ._storage import wp as external_wp

            if external_wp is not model_wp:
                from ._interop import solver_for_warp_model

                return solver_for_warp_model(_Solver)(model, *args, **kwargs)
        return super().__new__(cls)

    @staticmethod
    def register_custom_attributes(builder):
        from newton.solvers import SolverImplicitMPM as NewtonMPM

        NewtonMPM.register_custom_attributes(builder)


__all__ = ["SolverImplicitMPM", "model_wp"]
