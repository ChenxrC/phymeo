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
from ._rigid_boundary import _RigidBoundary


def _bind_particles(model, config, kinematic_meshes):
    layout = model.particles
    if len(layout.constraints.indices):
        raise ValueError("implicit MPM cannot enforce XPBD distance constraints")
    _, restitution = layout.contact_materials[0]
    if restitution:
        raise ValueError("implicit MPM does not implement impact restitution")
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        masses = np.reciprocal(layout.model.inverse_mass)
        volume = (8 * layout.radii) * layout.radii * layout.radii
        density = masses / volume
    if not np.all(np.isfinite(density) & (density > 0)):
        raise ValueError("MPM particles require positive mass, radius and representable FP32 density")

    solver_type = _solver_type()
    from mpm_tyx._particles import ParticleBinding

    config = dict(config)
    capture_dense = config.pop("capture_dense", False)
    settings = solver_type.Config(**config)
    size = finite_real(settings.voxel_size, "voxel_size")
    with np.errstate(over="ignore", under="ignore"):
        fp32_size = np.float32(size)
    if not np.isfinite(fp32_size) or fp32_size <= 0:
        raise ValueError("voxel_size must be positive and representable in FP32")
    boundary = kinematic_meshes if isinstance(kinematic_meshes, _RigidBoundary) else None
    native = ParticleBinding(layout, masses, model.device, boundary.meshes if boundary else kinematic_meshes)
    if boundary is not None:
        boundary.initialize(native.body_q)
    return ImplicitMPMTyxSession(native, settings, capture_dense=capture_dense)


class SolverImplicitMPM:
    """Bind a single FP32 CUDA particle world. Grid options use Newton MPM Config names."""

    def __init__(self, model, *, grid_type="dense", substeps=1, project_outside=False, kinematic_meshes=(),
                 surface=None, **options):
        if not isinstance(model, Model) or model.particles is None:
            raise TypeError("SolverImplicitMPM requires a frozen particle model")
        if model.device not in ("cuda", "cuda:0") or model.precision != "float32":
            raise ValueError("SolverImplicitMPM requires an FP32 CUDA particle model")
        if getattr(model.particles, "meshes", ()):
            raise ValueError("implicit MPM cannot discard an elastic mesh")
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
        self._resident = False
        self._stamp = CommitStamp(uuid4().hex, model.world_keys[0], 0, 0, 0)
        self._surface = None
        if surface is not None:
            from ._particle_surface import ParticleSurface

            self._surface = ParticleSurface(model.device, len(model.particles.radii), **surface)
        self._session = _bind_particles(model, {"grid_type": grid_type, **options}, kinematic_meshes)

    def set_kinematic_poses(self, poses):
        """Set world-space xyz/xyzw poses before the next particle step."""
        poses = np.ascontiguousarray(poses, dtype=np.float32)
        with self._lock:
            if self._closed or self._failed:
                raise RuntimeError("MPM solver requires an active binding")
            target = self._session.model.body_q
            if (poses.shape != (target.size, 7) or not np.isfinite(poses).all()
                    or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-5)):
                raise ValueError("expected one finite xyz/unit-xyzw pose per kinematic mesh")
            target.assign(poses)

    def step(self, a, out, control, contacts=None, *, dt):
        """Advance material history once and publish only a complete finite frame."""
        with self._lock:
            if self._closed or self._failed:
                raise RuntimeError("MPM solver is closed or requires a fresh binding after failure")
            if self._resident:
                raise ValueError("this binding owns a resident particle history")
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
                return self._unknown(exc)
            np.copyto(out.position, candidate.position)
            np.copyto(out.velocity, candidate.velocity)
            self._confirmed, self._current = candidate, out
            return self._accept(dt)

    def _accept(self, dt):
        start = self._stamp.tick
        self._stamp = replace(self._stamp, epoch=self._stamp.epoch + 1, tick=start + 1)
        return StepReceipt((WorldProgress(self._stamp, start, self._substeps, WorldStatus.FULL_FRAME, float(dt)),))

    def _unknown(self, exc):
        self._failed = True
        progress = WorldProgress(self._stamp, self._stamp.tick, None, WorldStatus.UNKNOWN, None, True)
        return StepReceipt((progress,), reason=str(exc))

    def step_resident(self, *, dt):
        """Advance the binding-owned history, synchronously accepting both particle fields."""
        with self._lock:
            if self._closed or self._failed:
                raise RuntimeError("MPM solver is closed or requires a fresh binding after failure")
            if self._current is not None:
                raise ValueError("this binding publishes to caller-owned particle buffers")
            dt = finite_real(dt, "dt")
            validate_dt(dt / self._substeps, np.float32)
            try:
                self._session.step(float(dt), substeps=self._substeps, project_outside=self._project)
                self._session.validate_particle_frame()
            except Exception as exc:
                return self._unknown(exc)
            self._resident = True
            self._confirmed = None
            return self._accept(dt)

    def _accepted_field(self, field):
        if self._closed or self._failed:
            raise RuntimeError("MPM solver is closed or requires a fresh binding after failure")
        state = self._session.state
        if field == "particle_position":
            return state.particle_q
        if field == "particle_velocity":
            return state.particle_qd
        raise ValueError(f"unknown particle field {field!r}")

    @property
    def surface_capacity(self):
        """Return (vertex, triangle) capacities, or None when extraction is disabled."""
        with self._lock:
            if self._surface is not None:
                return self._surface.max_vertices, self._surface.max_triangles
            return None

    def read_particle_surface(self):
        """Owned world-space float32 positions, unit normals and int32 triangle indices."""
        with self._lock:
            positions = self._accepted_field("particle_position")
            if self._surface is None:
                raise ValueError("configure surface bounds and resolution when creating the solver")
            self._session.extract_surface(self._surface, positions)
            vertices, triangles = self._surface.snapshot()
            return vertices[:, 0], vertices[:, 1], triangles

    def copy_particle_surface_into(self, destination, *, rotation=None, origin=(0., 0., 0.)):
        """Fill CUDA vec3f rows with [V,T,0], V position/normal pairs, T index triples and zero padding.

        Apply the optional rigid transform to the output only. The caller may
        unmap the destination when this method returns.
        """
        with self._lock:
            positions = self._accepted_field("particle_position")
            if self._surface is None:
                raise ValueError("configure surface bounds and resolution when creating the solver")
            self._session.extract_surface(self._surface, positions)
            self._surface.copy_into(destination, rotation, origin)

    def read_particle_field(self, field):
        """Return an owned host snapshot of one field of the latest accepted frame."""
        with self._lock:
            return self._accepted_field(field).numpy()

    def copy_particle_field_into(self, field, destination):
        """Synchronously copy an accepted field into caller-owned CUDA vec3f storage."""
        with self._lock:
            source = self._accepted_field(field)
            self._session.copy_particle_vector(source, destination)

    def close(self):
        with self._lock:
            if not self._closed:
                self._session.close()
                self._surface = None
                self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("MPM solver is closed")
        return self

    def __exit__(self, *_):
        self.close()
