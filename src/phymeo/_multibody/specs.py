"""模型字段的符号维度元数据；不承担 TYX 类型、存储或计算实现。"""
from dataclasses import dataclass

import tyx as tx
from tyx.compat import warp as wp


@dataclass(frozen=True)
class ArraySpec:
    """shape 保存模型维度名称或常量；dtype 使用 TYX 公共元素类型。"""

    shape: tuple
    dtype: object


def array_spec(shape, dtype):
    """由符号 shape 与原声明 dtype 构建只读字段规格，不分配物理数组。"""
    annotation = wp.array(ndim=len(shape), dtype=dtype)
    return ArraySpec(tuple(shape), annotation.dtype)


def is_array_spec(value):
    """判断字段注解是否为本前端规格或 TYX 公共数组类型，不猜私有类名。"""
    return isinstance(value, (ArraySpec, tx.ArrayType, tx.Array))


def batch_view(array):
    """借用 array 的存储并保留 owner，表达首轴零 stride 的既有批维约定。"""
    view = tx.Array.from_ptr(
        array.ptr, array.dtype, array.shape, device=array.device,
        strides=(0,) + array.strides[1:], owner=array,
    )
    view._is_batched = True
    return view
