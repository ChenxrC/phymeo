"""Owned physical observations and a type-preserving transaction fingerprint.

The configuration fingerprint deliberately admits only named mapping keys.
Native observations also have integer, (world, body), and CollisionKey keys.
Encode those as tagged entries, retaining every dataclass field and array, rather
than stringifying keys or dropping channels from a failed-step comparison.
"""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from types import MappingProxyType

import numpy as np

from ..core.scene import fingerprint


def _attributes(value):
    result = {field.name: getattr(value, field.name) for field in fields(value)}
    result.update(getattr(value, "__dict__", {}))
    return result


def _typed(value):
    if isinstance(value, np.ndarray):
        return ("ndarray", value)
    if isinstance(value, np.generic):
        return ("numpy-scalar", type(value).__name__, value)
    if is_dataclass(value) and not isinstance(value, type):
        cls = type(value)
        return ("dataclass", cls.__module__, cls.__qualname__,
                tuple((name, _typed(item)) for name, item in sorted(_attributes(value).items())))
    if isinstance(value, Mapping):
        entries = [(_typed(key), _typed(item)) for key, item in value.items()]
        # Ordering is independent of insertion; keys retain type and all content.
        entries.sort(key=lambda entry: fingerprint(entry[0]))
        return ("mapping", tuple(entries))
    if type(value) in (tuple, list):
        return (type(value).__name__, tuple(_typed(item) for item in value))
    if value is None or type(value) in (str, bool, int, float):
        return (type(value).__name__, value)
    raise TypeError(f"unsupported physical observation type: {type(value).__name__}")


def observation_fingerprint(value):
    """Compare the complete finite native publication, including typed map keys."""
    return fingerprint(_typed(value))


def own_observation(value):
    """Copy arrays and their headers without rerunning physical constructors."""
    if isinstance(value, np.ndarray):
        result = value.copy()
        if not value.flags.writeable:
            result.setflags(write=False)
        return result
    if is_dataclass(value) and not isinstance(value, type):
        result = object.__new__(type(value))
        for name, item in _attributes(value).items():
            object.__setattr__(result, name, own_observation(item))
        return result
    if isinstance(value, Mapping):
        return MappingProxyType({own_observation(key): own_observation(item)
                                 for key, item in value.items()})
    if type(value) is tuple:
        return tuple(own_observation(item) for item in value)
    if type(value) is list:
        return [own_observation(item) for item in value]
    if value is None or type(value) in (str, bool, int, float) or isinstance(value, np.generic):
        return value
    raise TypeError(f"unsupported physical observation type: {type(value).__name__}")
