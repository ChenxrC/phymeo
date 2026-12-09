"""Bind public scene declarations to a physical state owner."""

from dataclasses import dataclass
from threading import RLock
from typing import overload

from ._buffers import Control, State
from ._host_worlds import SolverHostWorlds
from ._model import Model
from ._mujoco_model_runtime import SolverMuJoCo
from ._publication import FramePublisher
from ._receipt import StepReceipt, StepStatus
from ._solver import StepResult
from ._xpbd import SolverXPBD

__all__ = ["SolverArticulation", "SolverHostWorlds", "SolverMuJoCo", "SolverOptions", "SolverXPBD"]

_MISSING = object()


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

    def __init__(self, model, *, adapter="host_robot", options=None):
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
        self._publisher = FramePublisher(model)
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

    @overload
    def step(self, state: State, control: Control, *, dt: float) -> StepResult[State]: ...

    @overload
    def step(self, a: State, out: State, control: Control, contacts=None, *, dt: float) -> StepReceipt: ...

    def step(self, a=_MISSING, out=_MISSING, control=_MISSING, contacts=None, *, dt, state=_MISSING):
        """Return StepResult for (state, control), or StepReceipt for (a, out, control)."""
        if state is not _MISSING:
            if a is not _MISSING:
                raise TypeError("supply the input state once")
            a = state
        if control is _MISSING and isinstance(out, Control):
            control, out = out, _MISSING
        if out is not _MISSING:
            return self._step_into(a, out, control, contacts, dt)
        candidate = self._model.state()
        receipt = self._step_into(a, candidate, control, contacts, dt)
        return StepResult(candidate if receipt.status is StepStatus.ACCEPTED else None, receipt)

    def _step_into(self, a, out, control, contacts, dt):
        with self._lock:
            self._check_open()
            if contacts is not None:
                raise ValueError("E_CONTACT_MODE: this articulation binding requires contacts=None")
            return self._publisher.apply(a, out, control, dt, self._backend.advance)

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
