"""Validate and bind authored PhyCore options before either runtime allocates a bank."""

from collections.abc import Mapping
from math import isfinite
from numbers import Integral, Real

import numpy as np

_INT_OPTIONS = frozenset({"iterations", "ls_iterations", "ccd_iterations"})
_FLOAT_OPTIONS = frozenset({"tolerance", "ls_tolerance", "ccd_tolerance", "impratio", "density", "viscosity"})
_VECTOR_OPTIONS = frozenset({"wind", "magnetic"})
_BOOL_OPTIONS = frozenset({"ls_parallel", "disable_contacts", "enable_multiccd"})
_ENUM_OPTIONS = {"solver": ("cg", "newton"), "cone": ("pyramidal", "elliptic"),
                 "jacobian": ("auto", "dense", "sparse")}
SOLVER_OPTION_FIELDS = _INT_OPTIONS | _FLOAT_OPTIONS | _VECTOR_OPTIONS | _BOOL_OPTIONS | _ENUM_OPTIONS.keys()


def _floating_option(name, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must contain finite float32 values")
    if abs(value) > np.finfo(np.float32).max or (name in _FLOAT_OPTIONS and value < 0):
        raise ValueError(f"{name} is outside the float32 option range")
    if name == "impratio" and np.float32(value) == 0:
        raise ValueError("impratio must be a positive float32")
    return float(value)


def _vector_option(name, value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} requires vec3 rows")
    return tuple(_floating_option(name, member) for member in value)


# Largest dimension provided by the dense CUDA tile kernels in the frozen payload.
CUDA_DENSE_DOFS = 60


def resolve_jacobian(options, nv, *, cpu):
    if nv <= CUDA_DENSE_DOFS:
        return options
    values = dict(options)
    choice = values.get("jacobian", "auto")
    if choice == "auto":
        values["jacobian"] = "sparse"
        return tuple(sorted(values.items()))
    if choice == "dense" and not cpu:
        raise ValueError(f"PhyCore CUDA dense Jacobian supports nv <= {CUDA_DENSE_DOFS} (nv={nv})")
    return options


def compile_solver_options(options):
    if options is None:
        return ()
    if not isinstance(options, Mapping):
        raise TypeError("PhyCore solver options must be a mapping")
    result = []
    for name, value in options.items():
        if name in _INT_OPTIONS:
            if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= 2**31 - 1:
                raise ValueError(f"{name} must be a nonnegative int32")
            value = int(value)
        elif name in _FLOAT_OPTIONS:
            if isinstance(value, (list, tuple)):
                if not value:
                    raise ValueError(f"{name} requires at least one world value")
                value = tuple(_floating_option(name, row) for row in value)
            else:
                value = _floating_option(name, value)
        elif name in _VECTOR_OPTIONS:
            if not isinstance(value, (list, tuple)) or not value:
                raise ValueError(f"{name} requires at least one vec3")
            if isinstance(value[0], (list, tuple)):
                value = tuple(_vector_option(name, row) for row in value)
            else:
                value = _vector_option(name, value)
        elif name in _BOOL_OPTIONS:
            if type(value) is not bool:
                raise ValueError(f"{name} must be bool")
        elif name in _ENUM_OPTIONS:
            if not isinstance(value, str) or value not in _ENUM_OPTIONS[name]:
                raise ValueError(f"{name} requires one of {_ENUM_OPTIONS[name]}")
        else:
            raise ValueError(f"unsupported PhyCore solver option {name!r}")
        result.append((name, value))
    return tuple(sorted(result))
