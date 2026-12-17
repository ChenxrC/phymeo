"""Vertex block descent on TYX, bound through the public mesh model."""

from ._particle_iteration import _TyxParticleIteration


class TyxVBDSolver(_TyxParticleIteration):
    """Share prediction, ground contacts and publication. Iterate only vertex blocks."""

    def __init__(self, constraints, *, _elastic, **options):
        from ._vertex_blocks import VertexBlocks

        if not isinstance(_elastic, VertexBlocks):
            raise ValueError("VBD requires prepared vertex blocks")
        super().__init__(constraints, _elastic=_elastic, **options)

    @staticmethod
    def prepare_elements(meshes, local_ids, plan):
        from ._vertex_blocks import VertexBlocks
        heights = plan.height + plan.radii if plan.has_floor else None
        return VertexBlocks(meshes, local_ids, len(plan.ids), heights)

    @staticmethod
    def _settings(constraints, iterations, tolerance, plane, reference_length):
        from ._vertex_blocks import BlockSettings

        if constraints is None or len(constraints.indices) or plane is not None:
            raise ValueError("vertex blocks do not implement distance or legacy plane constraints")
        return BlockSettings(iterations, tolerance)
