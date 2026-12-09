"""Publish controls for authored actuator columns without touching managed joint drives."""

import numpy as np
import tyx as tx


@tx.kernel(gradient="unsupported")
def _write_imported_controls(values: tx.Array[tx.f32], ctrl: tx.Array[tx.f32],
                          first: tx.i32, count: tx.i32, width: tx.i32):
    for index in tx.range(values.shape[0]):
        ctrl[index // count * width + first + index % count] = values[index]


def set_tendon_controls(runtime, values, stream):
    compilation = runtime._compilation
    count = len(getattr(compilation, "tendon_actuators", ()))
    if not count:
        raise ValueError("the compiled scene has no tendon actuators")
    shape = (runtime.nworld, count)
    if (not isinstance(values, list) or len(values) != shape[0]
            or any(not isinstance(row, list) or len(row) != count
                   or any(type(value) not in (int, float) for value in row) for row in values)):
        raise ValueError(f"tendon controls require finite numeric shape {shape}")
    with np.errstate(over="ignore", invalid="ignore"):
        try:
            controls = np.asarray(values, dtype=np.float32)
        except OverflowError as exc:
            raise ValueError("tendon controls must be finite in float32") from exc
    if not np.isfinite(controls).all():
        raise ValueError("tendon controls must be finite in float32")
    _apply_imported_controls(runtime, controls, stream)


def prepare_imported_actuator_controls(runtime, stream):
    compilation = runtime._compilation
    count = len(getattr(compilation, "imported_actuators", ()))
    if not count:
        return
    runtime._imported_controls_finite = np.empty((runtime.nworld, count), dtype=bool)
    if stream is None:
        return
    first = compilation.imported_actuator_offset
    target = runtime._banks[0].ctrl
    # Scratch for full typed writes and the existing tendon-only command, if
    # present. Initial source actuator inputs are zero in both native banks.
    for width in sorted({count, len(getattr(compilation, "tendon_actuators", ()))} - {0}):
        source = tx.zeros(runtime.nworld * width, tx.f32, device=target.device)
        runtime._actuator_control_uploads[width] = source
        _write_imported_controls(source, target.flatten(), first, width, target.shape[1],
                                 mode="cuda", stream=stream)


def set_imported_actuator_controls(runtime, values, stream):
    count = len(getattr(runtime._compilation, "imported_actuators", ()))
    shape = (runtime.nworld, count)
    if not count:
        raise ValueError("the compiled scene has no imported actuators")
    if (not isinstance(values, np.ndarray) or values.shape != shape
            or values.dtype != np.float32 or not values.flags.c_contiguous):
        raise ValueError(f"imported actuator controls require contiguous float32 shape {shape}")
    finite = runtime._imported_controls_finite
    np.isfinite(values, out=finite)
    if not finite.all():
        raise ValueError("imported actuator controls must be finite")
    _apply_imported_controls(runtime, values, stream)


def _apply_imported_controls(runtime, values, stream):
    first = runtime._compilation.imported_actuator_offset
    count = values.shape[1]
    with runtime._synchronous_execution() as ticket:
        target = runtime._banks[ticket[1]].ctrl
        if stream is None:
            np.copyto(target.host_view()[:, first:first + count], values)
        else:
            source = runtime._actuator_control_uploads[count]
            source.assign(values.ravel(), stream=stream)
            _write_imported_controls(
                source, target.flatten(), first, count, target.shape[1],
                mode="cuda", stream=stream,
            )
        runtime.enqueue_update(ticket)
