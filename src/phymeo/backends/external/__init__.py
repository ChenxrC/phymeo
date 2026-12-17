"""Synchronous adapters with recoverable state owned by the accepted frame."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ...core.capabilities import Capabilities
from ...core.validation import finite_real
from ._memory import Memory, checked_memory


@dataclass(frozen=True, slots=True)
class ExternalResult:
    """Outputs in the adapter's units and a candidate numerical state."""

    outputs: Mapping[str, float]
    memory: Memory = ()


@dataclass(frozen=True, slots=True)
class ExternalBackend(ABC):
    """Immutable adapter. Every call must be replayable from the supplied memory."""

    capabilities = Capabilities()

    def port_metadata(self):
        """Optional inputs/outputs maps from exact backend variable names to unit strings or None."""
        return None

    def validate(self, descriptor):
        """Check the resource's actual variable layout at model finalization."""

    def initial_memory(self):
        return ()

    @abstractmethod
    def evaluate(self, inputs: Mapping[str, float], memory, dt: float) -> ExternalResult:
        """Return a candidate. Accepted state must be recoverable from memory alone."""


@dataclass(frozen=True, slots=True)
class FileAdapter(ABC):
    """Application-owned binding for replayable file-based simulations."""

    capabilities = Capabilities()

    def port_metadata(self, resource: str):
        """Return logical variables for a custom mapping, None to inspect the file, or {} to opt out."""
        return None

    def capabilities_for(self, resource: str) -> Capabilities:
        """Override when resources using this adapter expose different operations."""
        return self.capabilities

    @abstractmethod
    def validate(self, resource: str, descriptor):
        """Verify the supplied resource, port names, units and replay capability."""

    def initial_memory(self, resource: str):
        return ()

    @abstractmethod
    def evaluate(self, resource: str, inputs, memory, dt) -> ExternalResult:
        """Use private scratch or restore the supplied numerical state before evaluation."""


@dataclass(frozen=True, slots=True)
class CheckpointAdapter(FileAdapter):
    """Run a stateful engine from a recoverable numeric checkpoint.

    The adapter leases an exclusive session and owns its lifetime. A checkpoint
    is a complete fixed-size numeric state, including time and discrete history.
    A borrowed session can be reused because every evaluation restores its input.
    """

    capabilities = Capabilities(
        checkpoint=True, restore=True, trial_step=True, rollback=True, reset=True
    )

    @abstractmethod
    def session(self, resource: str, *, initialize: bool):
        """Return a context manager yielding an engine with checkpoint, restore and step.

        initialize=True must yield the device at its configured initial state.
        On failure discard an unusable session before returning it to a pool.
        """

    def initial_memory(self, resource: str):
        caps = self.capabilities_for(resource)
        if not (caps.checkpoint and caps.restore):
            raise ValueError(f"{resource}: CheckpointAdapter requires checkpoint and restore")
        with self.session(resource, initialize=True) as engine:
            return checked_memory(engine.checkpoint())

    def evaluate(self, resource, inputs, memory, dt):
        with self.session(resource, initialize=False) as engine:
            engine.restore(memory)
            try:
                outputs = engine.step(inputs, dt)
                if not isinstance(outputs, Mapping):
                    raise TypeError(f"{resource}: engine.step must return named scalar outputs")
                # Copy borrowed values before checkpoint or restore can update the native buffers.
                result = {key: finite_real(value, key) for key, value in outputs.items()}
                candidate = checked_memory(engine.checkpoint())
                if len(candidate) != len(memory):
                    raise ValueError(f"{resource}: checkpoint size changed during step")
                return ExternalResult(result, candidate)
            finally:
                # Only the immutable candidate enters the frame. The session
                # remains at its input even if a downstream component rejects.
                engine.restore(memory)


@dataclass(frozen=True, slots=True)
class FileBackend(ExternalBackend):
    """Resource declaration. Bind a concrete, replayable adapter for this format."""

    resource: str
    adapter: FileAdapter | None = None

    def port_metadata(self):
        if self.adapter is not None:
            declared = self.adapter.port_metadata(self.resource)
            if declared is not None:
                return declared
        if isinstance(self, (FMI, MRDF)):
            from ._metadata import read_manifest

            return read_manifest(self.resource)
        return None

    def __post_init__(self):
        if not isinstance(self.resource, str) or not self.resource.strip():
            raise ValueError("a resource name is required")
        if self.adapter is not None and not isinstance(self.adapter, FileAdapter):
            raise TypeError("expected a FileAdapter")

    @property
    def capabilities(self) -> Capabilities:
        if self.adapter is None:
            return Capabilities()
        declared = self.adapter.capabilities_for(self.resource)
        if not isinstance(declared, Capabilities):
            raise TypeError("FileAdapter.capabilities_for() must return Capabilities")
        return declared

    def validate(self, descriptor):
        if self.adapter is None:
            raise NotImplementedError(
                f"{type(self).__name__}({self.resource!r}) requires an explicit FileAdapter (adapter=...)"
            )
        self.adapter.validate(self.resource, descriptor)

    def initial_memory(self):
        return checked_memory(self.adapter.initial_memory(self.resource))

    def evaluate(self, inputs, memory, dt):
        return self.adapter.evaluate(self.resource, inputs, memory, dt)


@dataclass(frozen=True, slots=True)
class FMI(FileBackend):
    """FMU resource, with the adapter configured for this file by the caller."""

    @classmethod
    def restartable(cls, resource, *, state: Mapping[str, str]):
        """Use a trusted FMI 2.0 Co-Simulation FMU with fully exposed restart state.

        Map each state output to its initialization parameter. Use an empty mapping
        only for stateless models. The caller guarantees that no hidden state is needed.
        """
        from ._fmi2 import restartable

        return restartable(cls, resource, state)


@dataclass(frozen=True, slots=True, init=False)
class MRDF(FileBackend):
    """A trusted MRDF archive. Custom adapters retain control of their own resources.

    The native backend uses the adjacent SDK declaration when available. For a
    standalone file without this declaration, specify the exported MwsReal precision.
    """

    def __init__(
        self, resource, adapter=None, *, precision=None, solver_method=None, tolerance=None
    ):
        if isinstance(resource, Path):
            resource = str(resource)
        if adapter is None and isinstance(resource, str) and resource.lower().endswith(".mrdf"):
            from ._mrdf import native_adapter

            resource = str(Path(resource).resolve())
            adapter = native_adapter(resource, precision, solver_method, tolerance)
        elif any(option is not None for option in (precision, solver_method, tolerance)):
            raise ValueError("native MWS options require an MRDF archive without a custom adapter")
        FileBackend.__init__(self, resource, adapter)

    def close(self):
        """Release all cached native sessions. Existing frames can still be replayed."""
        from ._mrdf import _MwsAdapter

        if isinstance(self.adapter, _MwsAdapter):
            self.adapter.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@dataclass(frozen=True, slots=True)
class CustomDLL(FileBackend):
    """Library resource with an application-defined interface."""
