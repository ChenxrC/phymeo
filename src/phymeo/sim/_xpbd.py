"""Model-bound TYX XPBD for particles and fixed-base scalar joint trees."""

from threading import RLock
from uuid import uuid4

import numpy as np

from ..backends.tyx_xpbd import TyxXPBDSolver
from ..core.model import ParticleModel
from ..core.particle_contact import ParticleStepResult
from ..core.state import ParticleState, StepInputs
from ..core.validation import finite_real
from ._buffers import Control, State
from ._model import Model
from ._receipt import CommitStamp, StepReceipt, WorldProgress, WorldStatus
from ._xpbd_worlds import ParticleWorldsXPBD


class SolverXPBD:
    """Bind particles on TYX CPU/CUDA, or one bounded scalar robot on TYX CPU LLVM/CUDA.

    step(a, out, control, dt=...) publishes into out on acceptance. Constraints
    and state use FP32 for particles and FP64 for joints. Residual checks run on the host on both devices.
    Use as a context manager or call close(). CPU requires the TYX LLVM extra.
    """

    def __init__(
        self, model, *, constraints=None, device=None, iterations=20,
        tolerance=1e-5, plane=None, reference_length=1.0, cache_root=None, joint_limit_compliance=0.0,
    ):
        self._runtime_id = uuid4().hex
        self._world_keys = model.world_keys if isinstance(model, Model) else (0,)
        self._tick = 0
        self._current = None
        self._lock = RLock()
        self._closed = False
        options = dict(iterations=iterations, tolerance=tolerance, reference_length=reference_length,
                       cache_root=cache_root)
        compliance = finite_real(joint_limit_compliance, "joint_limit_compliance")
        if compliance < 0:
            raise ValueError("joint_limit_compliance must be nonnegative")
        self._joints = None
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

    def step(
        self, a: ParticleState | State, out: ParticleState | State,
        control: StepInputs | Control, contacts=None, *, dt: float,
    ) -> StepReceipt:
        with self._lock:
            if self._closed:
                raise RuntimeError("solver is closed")
            if contacts is not None:
                raise ValueError("SolverXPBD does not accept external contacts")
            if self._joints is not None:
                return self._joints.step(a, out, control, dt)
            if not isinstance(a, ParticleState) or not isinstance(out, ParticleState) or not isinstance(control, StepInputs):
                raise TypeError("expected particle input/output states and force inputs")
            if self._current is not None and self._current is not a:
                raise ValueError("input must be the current accepted particle state")
            arrays = (out.position, out.velocity)
            for dest in arrays:
                if (type(dest) is not np.ndarray or dest.dtype != np.float32
                        or dest.shape != (self._model.particle_count, 3)
                        or not dest.flags.writeable or not dest.flags.c_contiguous):
                    raise ValueError("output requires writable contiguous FP32 particle buffers")
                if any(np.shares_memory(dest, src) for src in (a.position, a.velocity, control.force)):
                    raise ValueError("output must be distinct from input buffers")
            if np.shares_memory(*arrays) or a is out:
                raise ValueError("particle output buffers must be distinct")
            result = self._backend.step(self._model, a, control, dt)
            accepted = result.report.accepted
            start = self._tick
            end = start + int(accepted)
            progress = tuple(
                WorldProgress(CommitStamp(self._runtime_id, key, 0, end, end), start,
                              int(accepted), WorldStatus.FULL_FRAME if accepted else WorldStatus.REJECTED,
                              float(dt) if accepted else 0.0)
                for key in self._world_keys
            )
            records = result.contacts if accepted and isinstance(result, ParticleStepResult) else ()
            receipt = StepReceipt(progress, result.report.reason, {"report": result.report, "contacts": records})
            if accepted:
                np.copyto(out.position, result.state.position)
                np.copyto(out.velocity, result.state.velocity)
                self._tick, self._current = end, out
            return receipt

    def close(self):
        with self._lock:
            if not self._closed:
                self._backend.close()
                self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("solver is closed")
        if self._joints is None:
            self._backend.__enter__()
        return self

    def __exit__(self, *_):
        self.close()
