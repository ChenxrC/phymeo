"""Model-bound TYX XPBD for particles and fixed-base scalar joint trees."""

import numpy as np

from ..backends.tyx_xpbd import TyxXPBDSolver
from ..core.model import ParticleModel
from ..core.validation import finite_real
from ._model import Model
from ._particle_solver import _ParticleBinding
from ._particle_worlds import ParticleWorlds
from ._xpbd_batch import ParticleBatch


class SolverXPBD(_ParticleBinding):
    """Bind particles on TYX CPU/CUDA, or one bounded scalar robot on TYX CPU LLVM/CUDA.

    step(a, out, control, dt=...) publishes into out on acceptance. Constraints
    and state use FP32 for particles and FP64 for joints. TYX reduces mesh residuals in FP64.
    Single-world mesh graphs can check convergence on CUDA.
    tet_material selects stvk (default), neo_hookean (stable coupled
    constraints), or neo_hookean_split (trace and volume comparison).
    fixed_iterations runs the full budget for either Neo-Hookean variant
    without relaxing the final tolerance or invalid geometry checks.
    Use as a context manager or call close(). CPU requires the TYX LLVM extra.
    """

    solver_name = "xpbd"
    _batch_type = ParticleBatch

    def __init__(
        self, model, *, constraints=None, device=None, iterations=20,
        tolerance=1e-5, plane=None, reference_length=1.0, cache_root=None, joint_limit_compliance=0.0,
        cuda_graph=False, tet_material="stvk", fixed_iterations=False,
    ):
        if not isinstance(tet_material, str) or tet_material not in ("stvk", "neo_hookean", "neo_hookean_split"):
            raise ValueError("expected tet_material stvk, neo_hookean or neo_hookean_split")
        if not isinstance(fixed_iterations, bool) or (fixed_iterations and tet_material == "stvk"):
            raise ValueError("fixed_iterations requires a Neo-Hookean tetrahedral model")
        if tet_material != "stvk":
            meshes = getattr(getattr(model, "particles", None), "meshes", ())
            if not meshes or any(mesh.elements.shape[1] != 4 for mesh in meshes):
                raise ValueError("Neo-Hookean XPBD requires a finalized scene with only tetrahedral meshes")
            if tet_material == "neo_hookean_split" and any(mesh.poisson_ratio == 0 for mesh in meshes):
                raise ValueError("neo_hookean_split requires a positive Poisson ratio")

        if cuda_graph and (not isinstance(model, Model) or not getattr(model.particles, "meshes", ())):
            raise ValueError("cuda_graph requires a finalized elastic mesh")
        self._initialize(model)
        options = dict(iterations=iterations, tolerance=tolerance, reference_length=reference_length,
                       cache_root=cache_root)
        compliance = finite_real(joint_limit_compliance, "joint_limit_compliance")
        if compliance < 0:
            raise ValueError("joint_limit_compliance must be nonnegative")
        if isinstance(model, Model) and model.particles is None:
            if constraints is not None or plane is not None or device is not None or reference_length != 1.0:
                raise ValueError("a joint model owns its constraints and device")
            if model.rigid_pairs or model.coupled_pairs:
                raise ValueError("joint XPBD does not solve rigid contacts or coupled pairs")
            from ._xpbd_joints import JointWorldXPBD

            self._joints = JointWorldXPBD(model, iterations, tolerance, compliance, cache_root)
            self._backend = self._joints.backend
            return
        if compliance:
            raise ValueError("joint_limit_compliance requires a joint model")
        if isinstance(model, Model):
            layout = model.particles
            if getattr(layout, "mpm_parameters", ()):
                raise ValueError("XPBD cannot discard explicit MPM material parameters")
            if constraints is not None or device is not None or plane is not None:
                raise ValueError("a finalized scene owns its constraints, ground planes and device")
            self._scene = model
            self._model = layout.model
            self._backend = ParticleWorlds(
                model, layout, backend_type=TyxXPBDSolver, cuda_graph=cuda_graph,
                element_options=dict(tet_material=tet_material, fixed_iterations=fixed_iterations), **options
            )
            return
        if device is None:
            device = "cpu"
        if not isinstance(model, ParticleModel):
            raise TypeError("SolverXPBD requires a ParticleModel")
        if model.inverse_mass.dtype != np.float32:
            raise ValueError("SolverXPBD requires an FP32 ParticleModel")
        if device not in ("cpu", "cuda", "cuda:0"):
            raise ValueError("SolverXPBD device must be cpu, cuda or cuda:0")
        self._model = model
        self._backend = TyxXPBDSolver(
            constraints, mode="cpu_llvm" if device == "cpu" else "cuda",
            plane=plane, **options,
        )
