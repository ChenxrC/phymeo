"""Synchronous Phymeo particle publication over the resident TYX implicit MPM solver."""

from dataclasses import replace
from numbers import Integral
from threading import RLock
from uuid import uuid4

import numpy as np

from ..backends.implicit_mpm_tyx import ImplicitMPMTyxSession, _solver_type
from ..core.state import ParticleState, StepInputs
from ..core.validation import finite_real, validate_dt
from ._model import Model
from ._receipt import CommitStamp, StepReceipt, WorldProgress, WorldStatus


def _bind_particles(model, config):
    layout = model.particles
    if len(layout.constraints.indices):
        raise ValueError("implicit MPM cannot enforce XPBD distance constraints")
    friction, restitution = layout.contact_materials[0]
    if restitution:
        raise ValueError("implicit MPM does not implement impact restitution")
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        masses = np.reciprocal(layout.model.inverse_mass)
        volume = (8 * layout.radii) * layout.radii * layout.radii
        density = masses / volume
    if not np.all(np.isfinite(density) & (density > 0)):
        raise ValueError("MPM particles require positive mass, radius and representable FP32 density")

    solver_type = _solver_type()
    import newton

    settings = solver_type.Config(**config)
    size = finite_real(settings.voxel_size, "voxel_size")
    with np.errstate(over="ignore", under="ignore"):
        fp32_size = np.float32(size)
    if not np.isfinite(fp32_size) or fp32_size <= 0:
        raise ValueError("voxel_size must be positive and representable in FP32")
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    solver_type.register_custom_attributes(builder)
    parameters = dict(getattr(layout, "mpm_parameters", ()))
    if parameters:
        for i, mass in enumerate(masses):
            material = {f"mpm:{k}": v for k, v in parameters.get(i, ())}
            builder.add_particle(layout.position[i], layout.velocity[i], mass,
                                 radius=layout.radii[i], custom_attributes=material)
    else:
        builder.add_particles(layout.position, layout.velocity, masses, radius=layout.radii)
    height = layout.ground_heights[0]
    if height is not None:
        builder.add_ground_plane(height=float(height), cfg=builder.ShapeConfig(mu=float(friction)))
    native = builder.finalize(device=model.device)
    native.set_gravity(layout.world_gravity[0])
    return ImplicitMPMTyxSession(native, settings)


class SolverImplicitMPM:
    """Bind a single FP32 CUDA particle world. Grid options use Newton MPM Config names."""

    def __init__(self, model, *, grid_type="dense", substeps=1, project_outside=False, **options):
        if not isinstance(model, Model) or model.particles is None:
            raise TypeError("SolverImplicitMPM requires a frozen particle model")
        if model.device not in ("cuda", "cuda:0") or model.precision != "float32":
            raise ValueError("SolverImplicitMPM requires an FP32 CUDA particle model")
        if len(model.world_keys) != 1:
            raise ValueError("SolverImplicitMPM requires one particle world per binding")
        if grid_type not in ("dense", "fixed"):
            raise ValueError("implicit MPM grid_type must be dense or fixed")
        if isinstance(substeps, bool) or not isinstance(substeps, Integral) or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        if not isinstance(project_outside, bool):
            raise TypeError("project_outside must be a boolean")
        self._substeps = int(substeps)
        self._project = project_outside
        self._lock = RLock()
        self._closed = self._failed = False
        self._current = None
        self._confirmed = model.state()
        self._stamp = CommitStamp(uuid4().hex, model.world_keys[0], 0, 0, 0)
        self._session = _bind_particles(model, {"grid_type": grid_type, **options})

    def step(self, a, out, control, contacts=None, *, dt):
        """Advance material history once and publish only a complete finite frame."""
        with self._lock:
            if self._closed or self._failed:
                raise RuntimeError("MPM solver is closed or requires a fresh binding after failure")
            if contacts is not None:
                raise ValueError("MPM uses internal contacts; external contacts are unsupported")
            if not isinstance(a, ParticleState) or not isinstance(out, ParticleState) or not isinstance(control, StepInputs):
                raise TypeError("expected two ParticleState buffers and particle StepInputs")
            dt = finite_real(dt, "dt")
            validate_dt(dt / self._substeps, np.float32)
            if self._current is not None and a is not self._current:
                raise ValueError("input must be the current accepted MPM state")
            shape = self._confirmed.position.shape
            arrays = (a.position, a.velocity, control.force)
            targets = (out.position, out.velocity)
            for array in (*arrays, *targets):
                if type(array) is not np.ndarray or array.shape != shape or array.dtype != np.float32:
                    raise ValueError("MPM state and force buffers must match the model's FP32 shape")
            if not all(x.flags.writeable and x.flags.c_contiguous for x in targets):
                raise ValueError("MPM output requires writable contiguous buffers")
            if a is out or np.shares_memory(*targets) or any(
                np.shares_memory(dst, src) for dst in targets for src in arrays
            ):
                raise ValueError("MPM output must be distinct from the input and control")
            if not (np.array_equal(a.position, self._confirmed.position)
                    and np.array_equal(a.velocity, self._confirmed.velocity)):
                raise ValueError("input differs from the particle frame owning the MPM material history")
            if np.any(control.force):
                raise ValueError("implicit MPM supports gravity but not an external particle force")
            try:
                state = self._session.step(float(dt), substeps=self._substeps, project_outside=self._project)
                # The public synchronous particle ABI publishes host arrays; both reads
                # complete on the owning device before either output field is changed.
                candidate = ParticleState(state.particle_q.numpy(), state.particle_qd.numpy())
                if candidate.position.shape != shape or candidate.position.dtype != np.float32:
                    raise ValueError("MPM returned an incompatible particle frame")
            except Exception as exc:
                self._failed = True
                progress = WorldProgress(self._stamp, self._stamp.tick, None, WorldStatus.UNKNOWN, None, True)
                return StepReceipt((progress,), reason=str(exc))
            start = self._stamp.tick
            stamp = replace(self._stamp, epoch=self._stamp.epoch + 1, tick=start + 1)
            progress = WorldProgress(stamp, start, self._substeps, WorldStatus.FULL_FRAME, float(dt))
            np.copyto(out.position, candidate.position)
            np.copyto(out.velocity, candidate.velocity)
            self._confirmed, self._current, self._stamp = candidate, out, stamp
            return StepReceipt((progress,))

    def close(self):
        with self._lock:
            if not self._closed:
                self._session.close()
                self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("MPM solver is closed")
        return self

    def __exit__(self, *_):
        self.close()
