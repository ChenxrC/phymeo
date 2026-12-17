"""One-way rigid endpoint sampling for resident implicit MPM."""

from numbers import Integral
from threading import RLock

from ..backends.phycore_runtime import PhyCoreInputError
from ._implicit_mpm import SolverImplicitMPM
from ._model import Model
from ._phycore import SolverPhyCore
from ._receipt import StepStatus
from ._rigid_boundary import _RigidBoundary


class RigidMPMCoupling:
    """Advance a borrowed SolverPhyCore and owned MPM solver in one CUDA world.

    Author particles in Z-up metres. up_axis describes the rigid model.
    Stage drive commands on rigid.batch_execution() before calling step().
    Let this object alone advance/reset that batch. Close it before rigid.
    Omit rigid_steps_per_mpm for one exchange per call. With a fixed interval,
    reads between boundaries return the last complete particle sample.
    """

    def __init__(self, rigid, particle_model, *, collider_bodies, up_axis="z",
                 rigid_steps_per_mpm=None, mpm_options=None):
        if not isinstance(rigid, SolverPhyCore):
            raise TypeError("rigid must be a SolverPhyCore")
        if not isinstance(particle_model, Model) or particle_model.particles is None:
            raise TypeError("particle_model must be a finalized particle model")
        if rigid_steps_per_mpm is not None and (
                isinstance(rigid_steps_per_mpm, bool) or not isinstance(rigid_steps_per_mpm, Integral)
                or rigid_steps_per_mpm < 1):
            raise ValueError("rigid_steps_per_mpm must be a positive integer")
        self._interval = None if rigid_steps_per_mpm is None else int(rigid_steps_per_mpm)
        self._lock = RLock()
        self._rigid = rigid
        self._model = particle_model
        self._options = dict(mpm_options or {})
        if "kinematic_meshes" in self._options or self._options.get("collider_velocity_mode", "backward") != "backward":
            raise ValueError("rigid coupling owns the moving boundaries and their backward velocities")
        self._options["collider_velocity_mode"] = "backward"
        with rigid._bind_coupling(particle_model.device) as (self._batch, template, self._dt):
            self._boundary = _RigidBoundary(template, self._batch, collider_bodies, up_axis)
            self._particles = self._bind()
        self._collider_count = len(self._boundary.meshes)
        self._closed = self._failed = False
        self._tick = self._sample = self._frames = 0

    def _bind(self):
        return SolverImplicitMPM(self._model, kinematic_meshes=self._boundary, **self._options)

    @property
    def collider_count(self):
        return self._collider_count

    @property
    def progress(self):
        """Accepted rigid steps, rigid tick of latest particle sample, and MPM frames."""
        with self._lock:
            self._ready()
            return dict(rigid_steps=self._tick, particle_sample_step=self._sample, particle_frames=self._frames)

    def _ready(self):
        if self._closed or self._failed:
            raise RuntimeError("coupled simulation is closed or requires reset")

    def step(self, steps=1):
        """Accept one chunk at a time. Only a discarded first input rejection is retryable."""
        with self._lock:
            self._ready()
            if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0:
                raise ValueError("steps must be a nonnegative integer")
            remaining = int(steps)
            while remaining:
                boundary = self._sample + self._interval if self._interval else self._tick + remaining
                chunk = min(remaining, boundary - self._tick)
                following = self._tick + chunk
                validating = False
                try:
                    self._batch.enqueue_steps(chunk)
                    ticket = self._batch.pending_execution
                    validating = True
                    self._batch.complete_execution(ticket)
                    validating = False
                    if following == boundary:
                        self._boundary.transfer(self._batch.observation_bank)
                        receipt = self._particles.step_resident(dt=(following - self._sample) * self._dt)
                        if receipt.status is not StepStatus.ACCEPTED:
                            raise RuntimeError(receipt.reason or "MPM rejected the coupled frame")
                    self._batch.accept_execution(ticket)
                except Exception as error:
                    self._failed = True
                    try:
                        discarded = self._batch.discard_pending()
                    except Exception as cleanup:
                        raise RuntimeError(f"{error}; rigid candidate cleanup failed: {cleanup}") from error
                    if isinstance(error, PhyCoreInputError):
                        # Only the first rigid validation can reject the entire call
                        # without touching particle history or publishing a prefix.
                        if not (validating and discarded and remaining == steps):
                            raise RuntimeError("coupled step requires reset after partial execution") from error
                        self._failed = False
                    raise
                self._tick = following
                if following == boundary:
                    self._sample = following
                    self._frames += 1
                remaining -= chunk

    def reset(self):
        """Recreate material and collider history, including after an unpublishable frame."""
        with self._lock:
            if self._closed:
                raise RuntimeError("coupling is closed")
            self._failed = True
            self._batch.discard_pending()
            self._batch.reset()
            self._particles.close()
            self._particles = self._bind()
            self._tick = self._sample = self._frames = 0
            self._failed = False

    def read_particle_field(self, field):
        with self._lock:
            self._ready()
            return self._particles.read_particle_field(field)

    def copy_particle_field_into(self, field, destination):
        with self._lock:
            self._ready()
            self._particles.copy_particle_field_into(field, destination)

    def close(self):
        with self._lock:
            if not self._closed:
                self._particles.close()
                self._rigid._release_coupling()
                self._boundary = self._batch = self._particles = self._rigid = None
                self._closed = True

    def __enter__(self):
        self._ready()
        return self

    def __exit__(self, *_):
        self.close()
