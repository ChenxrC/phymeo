"""Compatibility imports for the shared external engine interfaces."""

from ....backends.external import (
    FMI,
    MRDF,
    CheckpointAdapter,
    CustomDLL,
    ExternalBackend,
    ExternalResult,
    FileAdapter,
    FileBackend,
)
from ....backends.external import (
    _mrdf as _mrdf,
)

__all__ = [
    "FMI",
    "MRDF",
    "CheckpointAdapter",
    "CustomDLL",
    "ExternalBackend",
    "ExternalResult",
    "FileAdapter",
    "FileBackend",
]
