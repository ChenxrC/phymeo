"""Prepared device-only masked restore of a PhyCore integration snapshot."""

import tyx as tx

from .phycore_initial import INTEGRATION_FIELDS


@tx.kernel(gradient="unsupported")
def _restore_float(
    mask: tx.Array[tx.bool1], source: tx.Array[tx.f32], target: tx.Array[tx.f32], width: tx.i32
):
    for i in tx.range(target.shape[0]):
        if mask[i // width]:
            target[i] = source[i]


@tx.kernel(gradient="unsupported")
def _restore_bool(
    mask: tx.Array[tx.bool1], source: tx.Array[tx.bool1], target: tx.Array[tx.bool1], width: tx.i32
):
    for i in tx.range(target.shape[0]):
        if mask[i // width]:
            target[i] = source[i]


@tx.kernel(gradient="unsupported")
def _preserve_float(
    mask: tx.Array[tx.bool1], source: tx.Array[tx.f32], target: tx.Array[tx.f32], width: tx.i32
):
    for i in tx.range(target.shape[0]):
        if not mask[i // width]:
            target[i] = source[i]


class PreparedReset:
    """One immutable integration backup and persistent bindings for both banks.

    O(N * integration width) device storage; no host snapshots, per-world Python
    dispatch or stream wrappers on reset. Empty fields have no launch/binding.
    """

    def __init__(self, banks, nworld, device, observation_fields=()):
        self._mode = "cpu_cpp" if tx.get_device(device).is_cpu else "cuda"
        self.mask = tx.zeros(nworld, tx.bool1, device=device)
        self.all_mask = tx.full(nworld, True, tx.bool1, device=device)
        self.sources, self.plans = [], [[], []]
        self.initial_fields = {}
        self.preserve_plans = [[], []]
        for name in INTEGRATION_FIELDS:
            source = getattr(banks[0], name)
            if source.size == 0:
                continue
            dtype = tx.bool1 if name == "eq_active" else tx.f32
            kernel = _restore_bool if dtype == tx.bool1 else _restore_float
            source = tx.clone(source).view(dtype).flatten()
            if source.size % nworld:
                raise ValueError(f"{name} is not world-major integration storage")
            width = source.size // nworld
            self.sources.append(source)
            self.initial_fields[name] = source
            for index, bank in enumerate(banks):
                target = getattr(bank, name).view(dtype).flatten()
                self.plans[index].append((kernel, source, target, width))
        for name in observation_fields:
            if name in INTEGRATION_FIELDS:
                continue
            for index, bank in enumerate(banks):
                target = getattr(bank, name).view(tx.f32).flatten()
                source = getattr(banks[1 - index], name).view(tx.f32).flatten()
                if target.size == 0:
                    continue
                if target.size % nworld or source.size != target.size:
                    raise ValueError(f"{name} is not world-major observation storage")
                self.preserve_plans[index].append((source, target, target.size // nworld))

    def prepare_continuation(self, body_observations, device):
        """Reserve scratch for the candidate observations a full forward overwrites."""
        self.continuation = [[], []]
        for i in range(2):
            self.continuation[i].extend((target, width) for _, target, width in self.preserve_plans[i])
            if body_observations is not None:
                self.continuation[i].extend((target, target.size // self.mask.size)
                                            for target in body_observations.flat_outputs[i] if target.size)
        self.continuation_scratch = tuple(tx.empty(target.size, tx.f32, device=device)
                                          for target, _ in self.continuation[0])

    def save_candidate(self, index, stream):
        for saved, (target, _) in zip(self.continuation_scratch, self.continuation[index]):
            saved.assign(target, stream=stream)

    def preserve_candidate(self, index, mask, stream):
        for saved, (target, width) in zip(self.continuation_scratch, self.continuation[index]):
            _preserve_float(mask, saved, target, width, mode=self._mode, stream=stream)

    def prepare(self, stream):
        # Compile/launch each required signature on the unchanged initial bank.
        # Creation owns completion; first reset must not become a JIT boundary.
        for kernel, source, target, width in self.plans[0]:
            kernel(self.all_mask, source, target, width, mode=self._mode, stream=stream)
        # all_mask selects every world: the inverse-mask warmup writes nothing.
        for source, target, width in self.preserve_plans[0]:
            _preserve_float(self.all_mask, source, target, width, mode=self._mode, stream=stream)

    def restore(self, index, mask, stream, *, device_mask=None):
        selector = self.all_mask if device_mask is None else device_mask
        if mask is not None:
            self.mask.assign(mask, stream=stream)
            selector = self.mask
        for kernel, source, target, width in self.plans[index]:
            kernel(selector, source, target, width, mode=self._mode, stream=stream)
        return selector

    def preserve_observations(self, index, stream, mask=None):
        """After successful forward validation, retain unselected solve-time values."""
        for source, target, width in self.preserve_plans[index]:
            _preserve_float(self.mask if mask is None else mask, source, target, width,
                            mode=self._mode, stream=stream)
