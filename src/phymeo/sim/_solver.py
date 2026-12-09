"""Public, model-bound solver contract."""

from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar, runtime_checkable

from ..core.particle_contact import ParticleContact
from ..core.result import StepReport
from ._receipt import StepReceipt, StepStatus

StateT = TypeVar("StateT")
ControlT = TypeVar("ControlT", contravariant=True)


@dataclass(frozen=True, slots=True)
class StepResult(Generic[StateT]):
    """A published next state on success and backend evidence on every outcome."""

    state: StateT | None
    report: StepReport | StepReceipt
    contacts: tuple[ParticleContact, ...] = ()

    def __post_init__(self):
        if (self.state is not None) != (self.status is StepStatus.ACCEPTED):
            raise ValueError("only an accepted step publishes a next state")
        if self.state is None and self.contacts:
            raise ValueError("only an accepted step publishes contacts")

    @property
    def status(self) -> StepStatus:
        if isinstance(self.report, StepReceipt):
            return self.report.status
        return StepStatus.ACCEPTED if self.report.accepted else StepStatus.REJECTED

    @property
    def reason(self) -> str | None:
        return self.report.reason


@runtime_checkable
class Solver(Protocol[StateT, ControlT]):
    """A solver bound to a model. Adopt the returned state only on ACCEPTED.

    REJECTED confirms zero progress and permits retry from the same state.
    PARTIAL and UNKNOWN require recovery before stepping again. Invalid
    arguments and stale state handles raise before physical advancement.
    """

    def step(self, state: StateT, control: ControlT, *, dt: float) -> StepResult[StateT]: ...
