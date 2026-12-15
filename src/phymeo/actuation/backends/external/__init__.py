"""Synchronous adapters with recoverable state owned by the accepted frame."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

from ...state import checked_memory


@dataclass(frozen=True, slots=True)
class ExternalResult:
    """Outputs in the adapter's units and a candidate numerical state."""

    outputs: Mapping[str, float]
    memory: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class ExternalBackend(ABC):
    """Immutable adapter. Every call must be replayable from the supplied memory."""

    def validate(self, descriptor):
        """Check the resource's actual variable layout at model finalization."""

    def initial_memory(self):
        return ()

    @abstractmethod
    def evaluate(self, inputs: Mapping[str, float], memory, dt: float) -> ExternalResult:
        """Return one candidate. Never retain or advance a live instance here."""


@dataclass(frozen=True, slots=True)
class FileAdapter(ABC):
    """Application-owned binding for replayable file-based simulations."""

    @abstractmethod
    def validate(self, resource: str, descriptor):
        """Verify the supplied resource, port names, units and replay capability."""

    def initial_memory(self, resource: str):
        return ()

    @abstractmethod
    def evaluate(self, resource: str, inputs, memory, dt) -> ExternalResult:
        """Use private scratch or restore the supplied numerical state before evaluation."""


@dataclass(frozen=True, slots=True)
class FileBackend(ExternalBackend):
    """Resource declaration. Bind a concrete, replayable adapter for this format."""

    resource: str
    adapter: FileAdapter | None = None

    def __post_init__(self):
        if not isinstance(self.resource, str) or not self.resource.strip():
            raise ValueError("a resource name is required")
        if self.adapter is not None and not isinstance(self.adapter, FileAdapter):
            raise TypeError("expected a FileAdapter")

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


@dataclass(frozen=True, slots=True)
class MRDF(FileBackend):
    """MRDF resource declaration."""


@dataclass(frozen=True, slots=True)
class CustomDLL(FileBackend):
    """Library resource with an application-defined interface."""
