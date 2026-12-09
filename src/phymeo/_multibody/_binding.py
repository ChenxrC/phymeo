"""冻结 CUBIN 数组 ABI 的冷绑定；数据和计算继续由 TYX 持有。"""
import ctypes
import math

import numpy as np
import tyx as tx


def host_modules():
    """Bindings v1 for codedev's native CUDA Host, scoped to each runtime."""
    from mujoco_tyx._src import warp_util

    from . import _binding
    from ._src import collision_driver, forward, sensor, smooth, solver, types

    return {
        "binding": _binding,
        "events": warp_util,
        "types": types,
        "solver": solver,
        "mujoco_warp._src.collision_driver": collision_driver,
        "mujoco_warp._src.forward": forward,
        "mujoco_warp._src.sensor": sensor,
        "mujoco_warp._src.smooth": smooth,
    }


class Descriptor(ctypes.Structure):
    """仅描述已冻结二进制参数布局，不是新的数组实现。"""
    _fields_ = [('data', ctypes.c_void_p), ('grad', ctypes.c_void_p),
                ('shape', ctypes.c_int * 4), ('strides', ctypes.c_int * 4),
                ('ndim', ctypes.c_uint16), ('flags', ctypes.c_uint16)]


def descriptor(array, scalar, element_size):
    """验证元素、容量和上下文后生成原生描述符；强引用由 Host 保存。"""
    interface = array.__cuda_array_interface__
    if np.dtype(interface['typestr']) != np.dtype(scalar):
        raise TypeError('native field scalar dtype mismatch')
    if array.requires_grad:
        raise ValueError('TYX native gradients are not qualified')
    shape, strides = tuple(array.shape), tuple(array.strides)
    physical = tuple(interface['shape'])
    if not 1 <= len(shape) <= 4 or physical[:len(shape)] != shape:
        raise ValueError('native array rank/shape mismatch')
    if math.prod(physical[len(shape):]) * np.dtype(scalar).itemsize != element_size:
        raise ValueError('native packed element size mismatch')
    if any(n < 0 or n > 2147483647 for n in shape) or any(s < 0 or s > 2147483647 for s in strides):
        raise ValueError('native descriptor requires nonnegative int32 shape/strides')
    pointer, readonly = interface['data']
    if readonly or pointer != array.ptr:
        raise ValueError('native writable pointer mismatch')
    span = 0 if not math.prod(shape) else element_size + sum((n-1)*s for n,s in zip(shape,strides))
    if span > array.capacity:
        raise ValueError('native array exceeds capacity')
    # 公开 TYX 借用入口验证实际指针设备和 owner 范围；此处不分配、不复制。
    tx.Array.from_ptr(array.ptr, array.dtype, shape, device=array.device,
                      strides=strides, owner=array, capacity=array.capacity)
    result = Descriptor()
    result.data, result.ndim = pointer, len(shape)
    for axis, (extent, stride) in enumerate(zip(shape, strides)):
        result.shape[axis], result.strides[axis] = extent, stride
    return bytes(result)


class Resources:
    """一个原生 Prepared 的 TYX 内存 owner；不得早于相关 Graph 释放。"""
    def __init__(self, device, stream):
        self.device, self.stream = device, stream
        self.allocations = {}
        self.views = {}

    def allocate(self, size):
        """冷准备时分配，并保留公共 Array 的实际存储 owner。"""
        array = tx.empty(size, dtype=tx.u8, device=self.device)
        self.allocations[array.ptr] = array
        return array.ptr

    def free(self, pointer):
        """只有原生 Runtime 已确认完成后显式释放；失败保留 owner 供重试。"""
        array = self.allocations[pointer]
        array.storage.free()
        del self.allocations[pointer]
        self.views.clear()

    def view(self, raw, size):
        """借用冻结 ABI 的布局；不把 56 字节描述符解释为 TYX 内部结构。"""
        key = raw, size
        if key not in self.views:
            desc = Descriptor.from_buffer_copy(raw)
            shape = tuple(desc.shape[:desc.ndim])
            strides = tuple(desc.strides[:desc.ndim])
            dtype = tx.u8 if size == 1 else tx.vector(size, tx.u8)
            self.views[key] = tx.Array.from_ptr(desc.data or 0, dtype, shape,
                                              device=self.device, strides=strides)
        return self.views[key]

    def fill(self, raw, value, size):
        """保留完整元素的字节模式；实际布局运算使用 TYX 公共 kernel。"""
        target = self.view(raw, size)
        pattern = np.frombuffer(value, dtype=np.uint8)
        # 一个逻辑元素保留完整字节模式；一次公共 kernel 完成，不按分量重包视图。
        target.fill_(int(pattern[0]) if size == 1 else target.dtype(pattern), stream=self.stream)

    def copy(self, destination, source, size):
        """非连续 D2D 交给 TYX；不经过 host 数据。"""
        self.view(destination, size).assign(self.view(source, size), stream=self.stream)
