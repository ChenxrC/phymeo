"""Rigid predictor inputs at the pre-integration callback boundary."""

import numpy as np
import tyx as tx


@tx.kernel(gradient="unsupported")
def _pack_motion(q: tx.Array[tx.f32], v: tx.Array[tx.f32], force: tx.Array[tx.f32],
                 output: tx.Array[tx.f32], count: tx.i32):
    for i in tx.range(count):
        if i < q.shape[0]:
            output[i] = q[i]
        if i < v.shape[0]:
            output[q.shape[0] + i] = v[i]
            output[q.shape[0] + v.shape[0] + i] = force[i]


class MotionReader:
    """Borrow CPU views or gather all three CUDA fields with one stream wait."""

    def __init__(self):
        self._plans = {}
        self._buffer = None

    def read(self, stream, q, v, force):
        if q.device.backend == "cpu":
            return q.host_view(), v.host_view(), force.host_view()
        fields = q, v, force
        key = q.ptr, v.ptr, force.ptr
        if key not in self._plans:
            if self._buffer is None:
                offsets = np.cumsum([a.size for a in fields])
                self._host = np.empty(int(offsets[-1]), dtype=np.float32)
                self._buffer = tx.empty(self._host.size, tx.f32, device=q.device)
                self._views = tuple(row.reshape(a.shape) for row, a in
                                    zip(np.split(self._host, offsets[:-1]), fields, strict=True))
            self._plans[key] = _pack_motion.prepare_cuda(
                q.flatten(), v.flatten(), force.flatten(), self._buffer, max(q.size, v.size))
        self._plans[key].launch(stream=stream)
        self._buffer.copy_to_host(self._host, stream=stream)
        return self._views
