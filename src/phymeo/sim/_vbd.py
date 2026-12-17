"""Mesh-bound implicit vertex block solver."""

from math import ceil

import numpy as np

from ..backends.tyx_vbd import TyxVBDSolver
from ..core.validation import validate_dt
from ._model import Model
from ._particle_batch import ParticleBatch
from ._particle_solver import _ParticleBinding
from ._particle_worlds import ParticleWorlds


class _VBDBatch(ParticleBatch):
    solver_name = "vbd"


class SolverVBD(_ParticleBinding):
    """Implicit vertex blocks on TYX for elastic membrane and tetrahedral meshes.

    Tolerance bounds the mass-scaled stationarity error in metres. Distance
    constraints, joint trees and independent particle contacts are not solved by this binding.
    """

    solver_name = "vbd"
    _batch_type = _VBDBatch

    def __init__(self, model, *, iterations=20, tolerance=1.e-7, cache_root=None, cuda_graph=False):
        if not isinstance(model, Model) or not getattr(model.particles, "meshes", ()):
            raise ValueError("SolverVBD requires an elastic mesh in a finalized particle model")
        layout = model.particles
        if len(layout.constraints.indices) or np.any(layout.radii):
            raise ValueError("VBD cannot discard distance constraints or sphere contacts")
        if sum(len(m.rest) for m in layout.meshes) + len(layout.rigid_spheres) != layout.model.particle_count:
            raise ValueError("VBD requires every particle to belong to an elastic mesh")
        self._initialize(model)
        self._scene = model
        self._model = layout.model
        self._backend = ParticleWorlds(
            model, layout, backend_type=TyxVBDSolver,
            iterations=iterations, tolerance=tolerance, cache_root=cache_root, cuda_graph=cuda_graph)
        self._rest_frequency = None

    def recommended_substeps(self, dt):
        """Suggest a fixed subdivision without advancing time or changing the solver.

        Aim for h² K_ii / m_i <= I at rest. The estimate excludes contact and
        large strain. It does not guarantee acceptance. Use dt / n as the
        batch timestep and enqueue n physical steps for each interval dt.
        """
        interval = float(validate_dt(dt, np.float32))
        with self._lock:
            if self._closed:
                raise RuntimeError("solver is closed")
            if self._rest_frequency is None:
                self._rest_frequency = self._backend.rest_frequency(self._scene.particles.position)
            return max(1, ceil(interval * self._rest_frequency))
