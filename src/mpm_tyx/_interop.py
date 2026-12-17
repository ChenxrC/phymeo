"""Borrow Newton model storage for MPM on the owning Warp CUDA stream."""

from contextlib import contextmanager
from functools import wraps

import numpy as np
import tyx
import warp
from newton._src.sim.model import Model
from newton._src.sim.state import State
from tyx.compat.warp._arrays import value_type
from warp import Device as _WarpDevice


def _storage_dtype(dtype):
    scalar = warp.dtype_from_numpy(np.dtype(dtype.numpy_dtype))
    if dtype == tyx.transformf:
        return warp.transform
    if dtype == tyx.quatf:
        return warp.quat
    if isinstance(dtype, tyx.VectorType):
        return warp.types.vector(dtype.length, scalar)
    if isinstance(dtype, tyx.MatrixType):
        return warp.types.matrix(dtype.storage_shape, scalar)
    return scalar


def _export(value):
    if isinstance(value, tyx.Array):
        if value.device.is_cpu:
            return warp.array(value.numpy(), dtype=_storage_dtype(value.dtype), device="cpu", copy=False)
        result = warp.array(value, dtype=_storage_dtype(value.dtype), device=str(value.device), copy=False)
        if value.size and result.ptr != value.ptr:
            raise RuntimeError("MPM output array was copied during interoperability")
        return result
    if isinstance(value, tuple):
        return tuple(_export(v) for v in value)
    return value


class _View:
    """Resolve arrays lazily, noticing when the caller replaces an attribute."""

    def __init__(self, owner):
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "_views", {})

    def __getattr__(self, name):
        value = getattr(self._owner, name)
        cached = self._views.get(name)
        if cached is not None and cached[0] is value:
            return cached[1]
        result = _borrow(value)
        if value is not result:
            self._views[name] = (value, result)
        return result

    def __setattr__(self, name, value):
        setattr(self._owner, name, _export(value))
        self._views.pop(name, None)


def _borrow(value):
    if isinstance(value, warp.Mesh):
        raise TypeError("custom MPM collider meshes must be TYX meshes; Warp BVH handles are runtime-specific")
    if isinstance(value, list) and any(isinstance(item, warp.Mesh) for item in value):
        raise TypeError("custom MPM collider meshes must be TYX meshes; Warp BVH handles are runtime-specific")
    if isinstance(value, warp.array):
        dtype = value_type(value.dtype)
        if value.device.is_cpu:
            return tyx.Array(value.numpy(), dtype=dtype, device="cpu", copy=False)
        if not value.size:
            return tyx.empty(value.shape, dtype, device=str(value.device))
        return tyx.Array.from_cuda_array_interface(value, dtype, ndim=value.ndim, device=str(value.device))
    if isinstance(value, _WarpDevice):
        return tyx.get_device(str(value))
    if isinstance(value, (Model, Model.AttributeNamespace, State)):
        return _View(value)
    return value


@contextmanager
def _scope(device):
    if device.is_cpu:
        with tyx.use_device("cpu"):
            yield
        return
    owner = warp.get_stream(device)
    stream = tyx.CudaStream.from_protocol(owner, device=device.ordinal)
    with tyx.use_stream(stream):
        yield


def solver_for_warp_model(implementation):
    """Keep the public model and state owned by Newton; adapt only solver calls."""
    from newton._src.solvers.solver import SolverBase

    class SolverImplicitMPM(SolverBase):
        Config = implementation.Config

        @wraps(implementation.__init__)
        def __init__(self, model, *args, **kwargs):
            object.__setattr__(self, "model", model)
            with _scope(model.device):
                object.__setattr__(self, "_impl", implementation(_View(model), *args, **kwargs))

        def notify_model_changed(self, flags):
            from newton._src.solvers.flags import SolverNotifyFlags

            if flags & SolverNotifyFlags.MODEL_PROPERTIES:
                with _scope(self.model.device):
                    self._impl._mpm_model.notify_particle_material_changed()

        def __getattr__(self, name):
            return _export(getattr(self._impl, name))

        def __setattr__(self, name, value):
            setattr(self._impl, name, value)

    def adapt(method):
        @wraps(method)
        def invoke(self, *args, **kwargs):
            # In-place stepping tests state_in is state_out.
            views = {}

            def argument(value):
                key = id(value)
                if key not in views:
                    views[key] = _borrow(value)
                return views[key]

            with _scope(self.model.device):
                result = method(self._impl, *(argument(v) for v in args), **{k: argument(v) for k, v in kwargs.items()})
                return _export(result)

        return invoke

    for name in (
        "step",
        "setup_collider",
        "collect_collider_impulses",
        "project_outside",
        "update_particle_frames",
        "sample_render_grains",
        "update_render_grains",
    ):
        setattr(SolverImplicitMPM, name, adapt(getattr(implementation, name)))
    SolverImplicitMPM.__doc__ = implementation.__doc__
    return SolverImplicitMPM
