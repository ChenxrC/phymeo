"""Bind public scene declarations to a physical state owner."""

from dataclasses import dataclass, replace
from threading import RLock
from types import MappingProxyType

from ..core.capabilities import Capabilities
from ._actuation import consume_actuation
from ._buffers import _locked_states
from ._host_worlds import SolverHostWorlds
from ._implicit_mpm import SolverImplicitMPM
from ._interval import duration, interval_steps
from ._model import Model
from ._mujoco_model_runtime import SolverMuJoCo
from ._phycore import SolverPhyCore
from ._publication import FramePublisher, KnownRejection
from ._receipt import StepReceipt, WorldProgress, WorldStatus
from ._solver_coupled import SolverCoupled
from ._solver_external import SolverExternal
from ._vbd import SolverVBD
from ._xpbd import SolverXPBD

__all__ = [
    "SOLVER_REGISTRY", "SolverArticulation", "SolverHostWorlds", "SolverImplicitMPM",
    "SolverCoupled", "SolverExternal",
    "SolverMuJoCo", "SolverOptions", "SolverPhyCore", "SolverXPBD", "SolverVBD", "create_solver",
]


@dataclass(frozen=True, slots=True)
class SolverOptions:
    contact_mode: str = "none"
    precision: str = "float64"
    require_all: bool = False

    def __post_init__(self):
        if self.contact_mode not in ("none", "internal", "external"):
            raise ValueError("contact_mode must be none, internal, or external")
        if type(self.require_all) is not bool:
            raise TypeError("require_all must be boolean")


class SolverArticulation:
    """Advance one fixed-base robot through the direct or compiled HOST entry point."""

    capabilities = Capabilities(variable_dt=True, reset=True)

    def __init__(self, model, *, adapter="host_robot", options=None, timestep=None):
        if not isinstance(model, Model):
            raise TypeError("bind requires a frozen Model")
        options = SolverOptions() if options is None else options
        if not isinstance(options, SolverOptions):
            raise TypeError("options requires SolverOptions")
        if adapter not in ("host_robot", "host_batch", "host_floating"):
            raise ValueError(f"E_ADAPTER: unsupported articulation adapter {adapter!r}")
        if model.device != "cpu" or model.precision != options.precision:
            raise ValueError(f"E_PRECISION: {adapter} requires a CPU float64 model and solver")
        if options.contact_mode != "none":
            raise ValueError(f"E_CONTACT_MODE: {adapter} supports contact_mode='none'")
        if options.require_all:
            raise ValueError(f"E_REQUIRE_ALL: {adapter} has no all-world atomic step")
        if len(model.world_keys) != 1 or len(model.instances) != 1:
            raise ValueError(f"E_SCENE: {adapter} requires exactly one world and one robot")
        if model.rigid_pairs or model.coupled_pairs:
            raise ValueError(f"E_CONTACT_MODE: {adapter} cannot discard registered contact pairs")
        if adapter == "host_robot":
            from ._host_robot import HostRobot as owner
        elif adapter == "host_batch":
            from ._host_batch import HostBatch as owner
        else:
            from ._floating_host import FloatingHost as owner

        self._model = model
        self._owner = owner
        self._timestep = None if timestep is None else duration(timestep, None)
        self.capabilities = replace(type(self).capabilities, trial_step=adapter == "host_robot",
                                    substepping=adapter == "host_robot")
        self._publisher = FramePublisher(model, supports_site_loads=adapter == "host_robot")
        self._lock = RLock()
        self._closed = False
        self._backend = owner(model)
        try:
            self._publisher.bind_initial(self._backend.read_frame())
        except BaseException:
            self._backend.close()
            raise

    def _check_open(self):
        if self._closed:
            raise RuntimeError("solver is closed")

    @property
    def timestep(self):
        return self._timestep

    def _interval_advance(self, count, *, trial=False):
        if count == 1 and not trial:
            return self._backend.advance
        return lambda packet, seconds: self._backend.advance(
            packet, seconds, trial=trial, substeps=count, timestep=self.timestep
        )

    def step(self, a, out, control, contacts=None, *, dt=None):
        with self._lock:
            self._check_open()
            if contacts is not None:
                raise ValueError("E_CONTACT_MODE: this articulation binding requires contacts=None")
            dt = duration(dt, self.timestep)
            count = interval_steps(self, dt)
            return self._publisher.apply(a, out, control, dt, self._interval_advance(count),
                                         substeps=count if count > 1 else None)

    def trial_step(self, a, out, control, contacts=None, *, dt=None):
        """Preview a HOST solve without consuming loads, publishing or advancing the scene.

        Return a detached snapshot carrying the starting stamps, or a rejected receipt.
        Discard the snapshot to retry. A regular step is the sole publishing operation.
        """
        if not self.capabilities.trial_step:
            raise NotImplementedError("trial_step requires the host_robot adapter")
        if contacts is not None:
            raise ValueError("this articulation binding requires contacts=None")
        dt = duration(dt, self.timestep)
        advance = self._interval_advance(interval_steps(self, dt), trial=True)
        with self._lock, self._publisher._lock, _locked_states(a, out), control._lock:
            self._check_open()
            self._publisher._preflight(a, out, control)
            packet, samples = consume_actuation(control, a, out, consume=False)
            if packet.external_joint_efforts:
                raise ValueError("this solver does not support external joint effort")
            stamp = self._publisher._stamp
            try:
                frame = advance(packet, dt)
            except KnownRejection as exc:
                row = WorldProgress(stamp, stamp.tick, 0, WorldStatus.REJECTED, 0.0)
                return StepReceipt((row,), reason=str(exc))
            return replace(
                a.snapshot(), joint_q=frame.q, joint_qd=frame.qd, time=(frame.time_s,),
                stamps=(stamp,), drive_effort=frame.drive_effort, contact_effort=frame.contact_effort,
                actuation=samples, _origin=None,
            )

    def observe(self):
        """Read one owned, confirmed frame for training, sensors or a viewer."""
        with self._lock:
            self._check_open()
            return self._publisher.snapshot()

    def reset(self):
        """Recreate the backend from frozen inputs and return the authorized initial state."""
        def rebuild():
            self._backend.close()
            self._backend = self._owner(self._model)
            return self._backend.read_frame()

        with self._lock:
            self._check_open()
            return self._publisher.reset(rebuild)

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._backend.close()

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *_):
        self.close()


# Constructors have no device or runtime side effects until a model is bound.
SOLVER_REGISTRY = MappingProxyType({
    "articulation": SolverArticulation,
    "external": SolverExternal,
    "host_worlds": SolverHostWorlds,
    "mpm_tyx": SolverImplicitMPM,
    "mujoco": SolverMuJoCo,
    "phycore": SolverPhyCore,
    "xpbd": SolverXPBD,
    "vbd": SolverVBD,
})


def create_solver(name, model, **options):
    """Bind a registered solver using the same options as direct construction."""
    try:
        factory = SOLVER_REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown solver {name!r}; available: {', '.join(SOLVER_REGISTRY)}") from None
    return factory(model, **options)
