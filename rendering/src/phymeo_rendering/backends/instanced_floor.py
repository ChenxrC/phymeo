"""CUDA-published instance matrices for the native indexed Vulkan floor renderer."""
import ctypes as ct
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from phymeo_rendering.backends._native_shared_matrices import (
    SharedMatrices, _Export, _require_version, cuda_identity,
)


def load_floor_library(path):
    """Bind the indexed-raster C ABI and the optional visibility/window extensions."""
    lib = ct.CDLL(str(Path(path).resolve(strict=True)))
    p, u = ct.c_void_p, ct.c_uint32
    for name, arguments, result in (
        ('floor_create', (u, u, u), p),
        ('floor_upload', (p, p, u, p, u, p, u, p, p, p, u), ct.c_int),
        ('floor_render', (p, p, p, p), ct.c_int),
        ('floor_info', (p,), ct.c_char_p), ('floor_error', (), ct.c_char_p),
        ('floor_destroy', (p,), None),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = arguments, result
    for name, arguments, result in (
        ('floor_create_visible', (u, u, u), p), ('floor_open_window', (u, u, u, p), p),
        ('floor_render_visible', (p, p, p, p, u, p), ct.c_int),
        ('floor_set_shadow_region', (p, ct.c_float, ct.c_float, ct.c_float), ct.c_int),
    ):
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes, fn.restype = arguments, result
    return lib


def reversed_depth_projection(view):
    """Vulkan D32 reversed Z (near=1, far=0), Y down, returned column-major."""
    forward = np.array(view.forward, dtype=float, copy=True)
    forward /= np.linalg.norm(forward)
    across = np.cross(forward, view.up)
    across /= np.linalg.norm(across)
    up = np.cross(across, forward)
    camera = np.eye(4)
    camera[:3, :3] = (across, up, forward)
    camera[:3, 3] = -camera[:3, :3] @ view.eye
    l, r, b, t, n, f = view.left, view.right, view.bottom, view.top, view.near, view.far
    # Build reversed depth directly. Subtracting forward depth from 1 in the
    # shader would already have lost the difference between distant surfaces.
    if view.orthographic:
        projection = ((2/(r-l), 0, 0, -(r+l)/(r-l)), (0, -2/(t-b), 0, (t+b)/(t-b)),
                      (0, 0, -1/(f-n), f/(f-n)), (0, 0, 0, 1))
    else:
        projection = ((2*n/(r-l), 0, -(r+l)/(r-l), 0), (0, -2*n/(t-b), (t+b)/(t-b), 0),
                      (0, 0, -n/(f-n), n*f/(f-n)), (0, 0, 1, 0))
    return np.ascontiguousarray((projection @ camera).T, dtype=np.float32)


def _bind(lib):
    _require_version(lib, 'floor_shared_abi_version', 'floor CUDA instance sharing')
    ptr, u32 = ct.c_void_p, ct.c_uint32
    for name, result, arguments in (
        ('floor_create_shared', ptr, (u32, u32, u32, ptr, ct.POINTER(ct.c_uint8))),
        ('floor_shared_export', ct.c_int, (ptr, ct.POINTER(_Export))),
        ('floor_shared_drop_exports', ct.c_int, (ptr,)),
        ('floor_shared_begin', ct.c_int, (ptr,)),
        ('floor_shared_end', ct.c_int, (ptr,)),
        ('floor_shared_draw', ct.c_int, (ptr, ptr, ptr, u32, ptr, ct.c_size_t)),
        ('floor_error', ct.c_char_p, ()),
        ('floor_info', ct.c_char_p, (ptr,)),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = arguments, result


def _error(lib):
    value = lib.floor_error()
    return value.decode('utf-8', errors='replace') if value else 'unknown floor error'


def create_shared_floor(lib, device_index, width, height, window_handle, cuda_device):
    """Create a Win32 swapchain or offscreen owner on the producer's physical GPU."""
    _bind(lib)
    if type(cuda_device) is not int or cuda_device < 0:
        raise ValueError('cuda_device must be a nonnegative CUDA ordinal')
    if type(device_index) is not int or not 0 <= device_index <= 0xffffffff:
        raise ValueError('device_index must fit uint32')
    if not all(type(value) is int and 0 < value <= 8192 for value in (width, height)):
        raise ValueError('render extents must be integers in [1,8192]')
    identity = cuda_identity(cuda_device)
    uuid = (ct.c_uint8 * 16).from_buffer_copy(identity[2])
    handle = lib.floor_create_shared(device_index, width, height, window_handle, uuid)
    if not handle:
        raise RuntimeError(_error(lib))
    return handle


class FloorDeviceMatrices(SharedMatrices):
    """Publish column-major model transforms [N,4,4] or [N,16] on an ordered CUDA stream.

    Static meshes, colors, and geometry group capacities are uploaded once.
    The caller owns the native renderer and closes this exchange before floor_destroy.
    """
    native_prefix = 'floor_shared_'
    record_words = 16
    record_shapes = ((16,), (4, 4))

    def __init__(self, lib, handle, instance_count, *, cuda_device):
        _bind(lib)
        if type(cuda_device) is not int or cuda_device < 0:
            raise ValueError('cuda_device must be a nonnegative CUDA ordinal')
        if not handle or type(instance_count) is not int or instance_count <= 0:
            raise ValueError('an uploaded floor owner and positive instance count are required')
        raw = lib.floor_info(handle)
        if not raw:
            raise RuntimeError(_error(lib))
        info = json.loads(raw)
        identity = cuda_identity(cuda_device)
        if (not info['shared_instance_buffer'] or info['instance_count'] != instance_count
                or info['device_uuid'] != identity[2].hex()):
            raise ValueError('floor upload, CUDA device, and shared instance layout must match')
        self._mesh_count = info['mesh_count']
        super().__init__(SimpleNamespace(_lib=lib, _handle=handle, _error=lambda: _error(lib),
                                         _shared_identity=identity, _shared_cuda_device=cuda_device,
                                         _instance_count=instance_count, _shared_camera_capacity=0))

    def draw(self, lease, view_projection, counts, rgba=None):
        """Draw the active publication, presenting or writing a diagnostic RGBA8 image."""
        if (not isinstance(view_projection, np.ndarray) or view_projection.dtype != np.float32
                or view_projection.shape not in ((16,), (4, 4)) or not view_projection.flags.c_contiguous):
            raise ValueError('expected a contiguous column-major FP32 view-projection matrix')
        if (not isinstance(counts, np.ndarray) or counts.dtype != np.uint32
                or counts.shape != (self._mesh_count, 2) or not counts.flags.c_contiguous):
            raise ValueError('expected contiguous uint32 visible/caster count pairs for all meshes')
        if rgba is not None and (not isinstance(rgba, np.ndarray) or rgba.dtype != np.uint8
                                 or rgba.ndim != 3 or rgba.shape[-1] != 4
                                 or not rgba.flags.c_contiguous or not rgba.flags.writeable):
            raise ValueError('readback requires a writable contiguous RGBA8 image')
        with self.capturing(lease):
            self._call('draw', view_projection.ctypes.data, counts.ctypes.data, self._mesh_count,
                       None if rgba is None else rgba.ctypes.data, 0 if rgba is None else rgba.nbytes)
        return rgba

    def __enter__(self):
        return self.open()

    def __exit__(self, *_):
        self.close()
