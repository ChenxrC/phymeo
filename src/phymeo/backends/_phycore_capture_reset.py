"""Device-side bank selection and transactional publication for external reset graphs."""

import numpy as np
import tyx as tx

from .phycore_initial import INTEGRATION_FIELDS


@tx.kernel(gradient="unsupported")
def _stage(first: tx.Array[tx.u8], second: tx.Array[tx.u8], saved: tx.Array[tx.u8],
           owner: tx.Array[tx.i32]):
    for i in tx.range(first.shape[0]):
        live = first[i]
        other = second[i]
        if owner[0] != 0:
            live = second[i]
            other = first[i]
        saved[i] = other
        first[i] = live
        second[i] = live


@tx.kernel(gradient="unsupported")
def _publish(first: tx.Array[tx.u8], second: tx.Array[tx.u8], saved: tx.Array[tx.u8],
             owner: tx.Array[tx.i32], error: tx.Array[tx.i32]):
    for i in tx.range(first.shape[0]):
        result = first[i]
        if error[0] == 0:
            result = second[i]
        if owner[0] == 0:
            first[i] = result
            second[i] = saved[i]
        else:
            first[i] = saved[i]
            second[i] = result


def _pairs(runtime):
    names = dict.fromkeys((*INTEGRATION_FIELDS, *runtime._observation_fields, "nacon", "ncollision", "nefc"))
    for name in names:
        yield tuple(getattr(bank, name) for bank in runtime._banks)
    controls = runtime._controls_binding
    if controls is not None:
        for name in controls.flat[0]:
            yield tuple(bank[name] for bank in controls.flat)
    bodies = runtime._body_observations
    if bodies is not None:
        yield from zip(*bodies.flat_outputs)
    contacts = runtime._contact_observations
    if contacts is not None:
        yield from zip(*contacts.raw[:2])
        yield contacts.sample_times
        yield contacts.sample_ids
        yield contacts.body_com
    measurements = runtime._body_measurements
    if measurements is not None:
        yield measurements.raw
        yield measurements.times


class CapturedResetBanks:
    """Keep capture addresses stable while ordinary operations alternate published banks.

    Prepared once on external stream binding. At replay, bank zero holds the
    original visible state, bank one is the candidate, and scratch retains the
    other bank (including a prior epoch's rollback state). Both addresses are
    restored to their original roles by the device, even on validation failure.
    """

    def __init__(self, runtime):
        self.owner = tx.empty(1, tx.i32, device=runtime._device)
        self.fields = []
        seen = set()
        for first, second in _pairs(runtime):
            if not first.size or first.ptr in seen:
                continue
            seen.add(first.ptr)
            a, b = (v.view(tx.f32) if getattr(v.dtype, "storage_shape", ()) else v
                    for v in (first, second))
            nbytes = a.size * np.dtype(a.dtype.numpy_dtype).itemsize
            if not a.is_contiguous or not b.is_contiguous or a.shape != b.shape:
                raise ValueError("captured reset requires contiguous paired bank storage")
            values = tuple(tx.Array.from_ptr(v.ptr, tx.u8, (nbytes,), device=v.device, owner=v)
                           for v in (a, b))
            self.fields.append((*values, tx.empty(nbytes, tx.u8, device=a.device)))
        self.select(runtime._active, runtime._stream)
        # Compile both signatures without modifying either bank.
        self.warmup = scratch = tx.zeros(1, tx.u8, device=runtime._device)
        _stage(scratch, scratch, scratch, self.owner, mode="cuda", stream=runtime._stream)
        _publish(scratch, scratch, scratch, self.owner, runtime._validation.flags,
                 mode="cuda", stream=runtime._stream)

    @property
    def allocated_bytes(self):
        return 5 + sum(saved.size for _, _, saved in self.fields)

    def select(self, bank, stream):
        self.owner.fill_(bank, stream=stream)

    def stage(self, stream):
        for arrays in self.fields:
            _stage(*arrays, self.owner, mode="cuda", stream=stream)

    def publish(self, error, stream):
        for arrays in self.fields:
            _publish(*arrays, self.owner, error, mode="cuda", stream=stream)
