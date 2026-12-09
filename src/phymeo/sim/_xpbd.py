"""Model-bound TYX solver for FP32 particles and distance constraints."""

import numpy as np

from ..backends.tyx_xpbd import TyxXPBDSolver
from ..core.model import ParticleModel
from ..core.particle_contact import ParticleStepResult
from ..core.state import ParticleState, StepInputs
from ._model import Model
from ._solver import StepResult
from ._xpbd_worlds import ParticleWorldsXPBD


class SolverXPBD:
    """Bind a finalized particle scene or ParticleModel to TYX CPU or CUDA.

    step(state, control, dt=...) publishes an owned state on acceptance. Constraints
    and state use FP32. Residual checks run on the host on both devices.
    Use as a context manager or call close(). CPU requires the TYX LLVM extra.
    """

    def __init__(
        self, model, *, constraints=None, device=None, iterations=20,
        tolerance=1e-5, plane=None, reference_length=1.0, cache_root=None,
    ):
        options = dict(iterations=iterations, tolerance=tolerance, reference_length=reference_length,
                       cache_root=cache_root)
        if isinstance(model, Model):
            layout = model.particles
            if layout is None:
                raise ValueError("SolverXPBD requires a finalized particle scene")
            if constraints is not None or device is not None or plane is not None:
                raise ValueError("a finalized scene owns its constraints, ground planes and device")
            device = model.device
            self._model = layout.model
            self._backend = ParticleWorldsXPBD(
                model, layout, mode="cpu_llvm" if device == "cpu" else "cuda", **options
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

    @property
    def capabilities(self):
        return self._backend.capabilities

    def problem_signature(self):
        return self._backend.problem_signature()

    def step(self, state: ParticleState, control: StepInputs, *, dt: float) -> StepResult[ParticleState]:
        result = self._backend.step(self._model, state, control, dt)
        if not result.report.accepted:
            return StepResult(None, result.report)
        contacts = result.contacts if isinstance(result, ParticleStepResult) else ()
        return StepResult(result.state, result.report, contacts)

    def close(self):
        self._backend.close()

    def __enter__(self):
        self._backend.__enter__()
        return self

    def __exit__(self, *_):
        self.close()
