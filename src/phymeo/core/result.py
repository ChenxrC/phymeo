"""Observable solver outcomes; numerical failure is separate from invalid input."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

from .device_state import DeviceStepReport

StateT = TypeVar("StateT")


@dataclass(frozen=True)
class StepReport:
    """Residual is normalized; geometric error is separately reported in metres.

    None means unmeasured, never zero error. Structural-only candidates require
    explicit Stepper opt-in or an independent physics verifier.
    """

    accepted: bool
    iterations: int = 0
    max_residual: float | None = 0.0
    max_constraint_error: float | None = 0.0
    reason: str | None = None
    backend: str = "numpy"
    fallback_used: bool = False
    primary_failure: str | None = None
    validation_scope: str = "residual"


@dataclass(frozen=True)
class StepResult(Generic[StateT]):
    state: StateT
    report: StepReport | DeviceStepReport
