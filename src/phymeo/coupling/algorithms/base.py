"""Public algorithm extension point. The caller retains both State buffers."""

from abc import ABC, abstractmethod


class CouplingAlgorithm(ABC):
    """Override step to control all substeps, exchanges and mechanical solves.

    actuators maps each registered drive or batch to its requested period in
    seconds. None means one call per interval. Return the solver's StepReceipt.
    """

    def validate(self, solver, actuators):
        """Check algorithm-specific capabilities before the first solve."""

    @abstractmethod
    def step(self, solver, actuators, state_in, state_out, control, *, dt, contacts=None):
        """Advance one communication interval."""

    def update(self, state_in, state_out, *, dt):
        """Learn from a fully accepted interval only."""

    def reset(self):
        """Discard algorithm history after a restart or discontinuity."""
