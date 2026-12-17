"""Colored FP32 XPBD on TYX."""

from ..solvers.xpbd import XPBDSolver
from ._particle_iteration import _TyxParticleIteration


class TyxXPBDSolver(_TyxParticleIteration):
    """Colored distance, elastic strain and contact projections."""

    _settings = XPBDSolver

    @staticmethod
    def prepare_elements(meshes, local_ids, plan, *, tet_material="stvk", fixed_iterations=False):
        if tet_material != "stvk":
            from ._neo_hookean import NeoHookean
            return NeoHookean(meshes, local_ids, tet_material, fixed_iterations)

        from ._elastic_elements import StrainProjection
        return StrainProjection(meshes, local_ids)
