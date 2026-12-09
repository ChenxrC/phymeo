"""The model-bound synchronous solver contract."""

from typing import Protocol, TypeVar, runtime_checkable

from ._receipt import StepReceipt

StateT = TypeVar("StateT", contravariant=True)
ControlT = TypeVar("ControlT", contravariant=True)


@runtime_checkable
class Solver(Protocol[StateT, ControlT]):
    """Publish into caller-owned out. Swap only after a fully accepted step."""

    def step(self, a: StateT, out: StateT, control: ControlT, contacts=None, *, dt: float) -> StepReceipt: ...
