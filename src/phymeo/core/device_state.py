"""Explicit live device state and asynchronous outcomes; no compute dependency.

Resident state is an owned solver session, not an immutable NumPy snapshot.
Use checkpoint() for an independent device snapshot and readback() for an
explicit, synchronizing host snapshot. GPU arrays are provided by the backend.
"""

from types import MappingProxyType


class DeviceArticulationState:
    __slots__ = ("_execution", "_arrays")

    def __init__(self, execution, arrays):
        self._execution = execution
        self._arrays = MappingProxyType(dict(arrays))

    @property
    def model_key(self):
        return self._execution.model.key

    def __getattr__(self, name):
        self._execution._ensure_open()
        try:
            return self._arrays[name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def stream(self):
        return self._execution.stream

    def readback(self):
        """Explicitly wait and return an independent host ArticulationState."""
        return self._execution.readback()

    def checkpoint(self):
        """Copy all integration history on device; never read it back."""
        return self._execution.checkpoint()

    def restore(self, checkpoint, *, mask=None):
        """Restore all worlds, or only a GPU boolean mask of selected worlds.

        State and inputs are restored together, including activation and warmstart.
        Policy history remains owned by the application and must use the same mask.
        """
        self._execution.restore(checkpoint, mask=mask)


class DeviceArticulationInputs:
    __slots__ = ("_execution", "_arrays")

    def __init__(self, execution, arrays):
        self._execution = execution
        self._arrays = MappingProxyType(dict(arrays))

    @property
    def model_key(self):
        return self._execution.model.key

    def __getattr__(self, name):
        self._execution._ensure_open()
        try:
            return self._arrays[name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def stream(self):
        return self._execution.stream


class DeviceStepReport:
    """Deferred last-step report. CPU access must be explicit, never implicit.

The status slot belongs to a live session. An older ticket cannot be resolved
after another submission or restore. Aggregate rejection counters remain on
device and are returned by diagnostics(), so an earlier rejection is not lost.
"""

    validation_scope = "structural"
    max_residual = None
    max_constraint_error = None

    def __init__(self, execution, generation):
        self._execution = execution
        self._generation = generation

    @property
    def accepted(self):
        raise RuntimeError("device result is asynchronous; call report.resolve() explicitly")

    def __bool__(self):
        raise RuntimeError("device report has no implicit CPU truth value; use resolve()")

    def resolve(self):
        return self._execution.resolve(self._generation)

    @property
    def device_status(self):
        """Borrowed GPU int32 [code, iterations, contacts, constraints]; code 0 accepts."""
        self._execution._ensure_open()
        if self._generation != self._execution._generation:
            raise RuntimeError("stale device report")
        return self._execution.status

    def diagnostics(self):
        """Explicitly read cumulative accepted/rejected counts for this session."""
        return self._execution.diagnostics()
