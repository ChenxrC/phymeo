"""Prepared solve-time measurements; never rerun collision or constraint solve."""

import numpy as np
import tyx as tx

from ._phycore_graph import DirectCudaCommands


@tx.kernel(gradient="unsupported")
def _next_sample(serial: tx.Array[tx.i64]):
    for i in tx.range(1):
        serial[i] += 1


@tx.kernel(gradient="unsupported")
def _sample_identity(serial: tx.Array[tx.i64], previous: tx.Array[tx.i64],
                     output: tx.Array[tx.i64], mask: tx.Array[tx.bool1]):
    for i in tx.range(output.shape[0]):
        if mask[i]:
            output[i] = serial[0]
        else:
            output[i] = previous[i]


@tx.kernel(gradient="unsupported")
def _ids(count: tx.Array[tx.i32], world: tx.Array[tx.i32], geom: tx.Array[tx.i32],
         dim: tx.Array[tx.i32], address: tx.Array[tx.i32], nefc: tx.Array[tx.i32], flags: tx.Array[tx.i32],
         ids: tx.Array[tx.i32], nworld: tx.i32, ngeom: tx.i32, njmax: tx.i32,
         stride: tx.i32, cone: tx.i32):
    for i in tx.range(ids.shape[0]):
        # The frontend skips contact IDs >= nacon before dereferencing anything.
        ids[i] = count[0]
        if flags[0] == 0 and i < count[0] and count[0] <= ids.shape[0]:
            valid = world[i] >= 0 and world[i] < nworld
            valid = valid and geom[2*i] >= 0 and geom[2*i] < ngeom
            valid = valid and geom[2*i+1] >= 0 and geom[2*i+1] < ngeom
            d = dim[i]
            valid = valid and (d == 1 or d == 3 or d == 4 or d == 6)
            base = address[i*stride]
            valid = valid and base >= -1
            active_rows = 0
            if world[i] >= 0 and world[i] < nworld:
                active_rows = nefc[world[i]]
            if base >= 0:
                if cone == 0:
                    width = 1
                    if d > 1:
                        width = 2*(d-1)
                    valid = valid and base + width <= njmax and base + width <= active_rows
                else:
                    valid = valid and d <= stride
                    for c in range(6):
                        if c < d and c < stride:
                            a = address[i*stride+c]
                            valid = valid and a >= 0 and a < njmax and a < active_rows
            if valid:
                ids[i] = i
            else:
                tx.atomic_or(flags[0], 65536)


@tx.kernel(gradient="unsupported")
def _measure(count: tx.Array[tx.i32], ids: tx.Array[tx.i32], world: tx.Array[tx.i32],
             geom: tx.Array[tx.i32], dim: tx.Array[tx.i32], pos: tx.Array[tx.f32],
             frame: tx.Array[tx.f32], distance: tx.Array[tx.f32], force: tx.Array[tx.f32],
             values: tx.Array[tx.f32], identity: tx.Array[tx.i32],
             output_count: tx.Array[tx.i32], by_world: tx.Array[tx.i32],
             flags: tx.Array[tx.i32]):
    for i in tx.range(ids.shape[0]):
        if i == 0:
            output_count[0] = count[0]
        if i < count[0] and count[0] <= ids.shape[0] and ids[i] == i:
            identity[4*i] = world[i]
            identity[4*i+1] = geom[2*i]
            identity[4*i+2] = geom[2*i+1]
            identity[4*i+3] = dim[i]
            tx.atomic_add(by_world[world[i]], 1)
            for c in range(3):
                values[25*i+c] = pos[3*i+c]
            for c in range(9):
                values[25*i+3+c] = frame[9*i+c]
            values[25*i+12] = distance[i]
            for c in range(6):
                values[25*i+13+c] = force[6*i+c]
                part = c // 3
                axis = c % 3
                values[25*i+19+c] = (force[6*i+part*3] * frame[9*i+axis]
                    + force[6*i+part*3+1] * frame[9*i+3+axis]
                    + force[6*i+part*3+2] * frame[9*i+6+axis])
            for c in range(25):
                if not tx.isfinite(values[25*i+c]):
                    tx.atomic_or(flags[0], 131072)


@tx.kernel(gradient="unsupported")
def _merge(old_values: tx.Array[tx.f32], old_ids: tx.Array[tx.i32], old_count: tx.Array[tx.i32],
           new_values: tx.Array[tx.f32], new_ids: tx.Array[tx.i32], new_count: tx.Array[tx.i32],
           mask: tx.Array[tx.bool1], values: tx.Array[tx.f32], identity: tx.Array[tx.i32],
           count: tx.Array[tx.i32], by_world: tx.Array[tx.i32], flags: tx.Array[tx.i32]):
    for row in tx.range(identity.shape[0] // 2):
        capacity = identity.shape[0] // 4
        i = row % capacity
        old = row < capacity
        n = new_count[0]
        if old:
            n = old_count[0]
        if i < n and flags[0] == 0:
            world = 0
            if old:
                world = old_ids[4*i]
            else:
                world = new_ids[4*i]
            keep = mask[world]
            if old:
                keep = not keep
            if keep:
                slot = tx.atomic_add(count[0], 1)
                if slot >= capacity:
                    tx.atomic_or(flags[0], 262144)
                else:
                    tx.atomic_add(by_world[world], 1)
                    for c in range(4):
                        value = 0
                        if old:
                            value = old_ids[4*i+c]
                        else:
                            value = new_ids[4*i+c]
                        identity[4*slot+c] = value
                    for c in range(25):
                        value = 0.0
                        if old:
                            value = old_values[25*i+c]
                        else:
                            value = new_values[25*i+c]
                        values[25*slot+c] = value


class PreparedContacts:
    """Two published banks plus reset scratch; O(shared contact capacity + N*B).

    Contact rows have no persistent identity or ordering contract. Atomic merge
    retains the exact unselected records, not their old global slot numbers.
    """

    float_fields = {
        "contact_position": (0, 3, "m", "world midpoint"),
        "contact_frame": (3, 12, "unit basis", "row-major normal,tangent1,tangent2 in world"),
        "contact_distance": (12, 13, "m", "signed separation"),
        "contact_wrench_local": (13, 19, "N,N*m", "contact frame; force then torque at midpoint, on second geom"),
        "contact_wrench": (19, 25, "N,N*m", "world; force then torque at midpoint, on second geom"),
    }
    int_fields = {"contact_world": (0, 1), "contact_geom": (1, 3), "contact_dim": (3, 4)}

    def __init__(self, model, banks, device, flags):
        if type(model).__module__ == "phymeo._multibody._src.types":
            from .. import _multibody as frontend
        else:
            import phycore_tyx as frontend
        self.model, self.native, self.flags = model, banks, flags
        self._mode = "cpu_cpp" if tx.get_device(device).is_cpu else "cuda"
        self.force_operation = frontend.contact_force
        self.cuda_commands = DirectCudaCommands()
        self.capacity, self.nworld = banks[0].naconmax, banks[0].nworld
        # Never roll this counter back: discarded candidates must not reuse IDs.
        # Device increments also run on every Graph replay, not just capture.
        self.serial = tx.empty(1, tx.i64, device=device)
        self.sample_ids = tuple(tx.empty(self.nworld, tx.i64, device=device) for _ in banks)
        self.sample_times = tuple(tx.empty(self.nworld, tx.f32, device=device) for _ in banks)
        self.body_com = tuple(tx.empty((self.nworld, model.nbody, 3), tx.f32, device=device)
                              for _ in banks)
        self.native_com = tuple(bank.xipos.view(tx.f32).flatten() for bank in banks)
        self.flat_com = tuple(array.flatten() for array in self.body_com)
        self.ids = tx.empty(self.capacity, tx.i32, device=device)
        self.force = tx.empty(self.capacity, tx.spatial_vector, device=device)
        self.force_flat = self.force.view(tx.f32).flatten()
        self.raw = tuple((tx.empty((self.capacity, 25), tx.f32, device=device),
                          tx.empty((self.capacity, 4), tx.i32, device=device),
                          tx.empty(1, tx.i32, device=device),
                          tx.empty(self.nworld, tx.i32, device=device)) for _ in range(3))
        self.flat = tuple(tuple(a.flatten() for a in bank) for bank in self.raw)
        self.continuation_rows = (tuple(tx.empty(a.shape, a.dtype, device=device) for a in self.flat[0][:3])
                                  if self._mode == 'cuda' else None)
        self.initial = None
        self.banks = []
        for bank_index, (values, identity, count, by_world) in enumerate(self.raw[:2]):
            fields = {name: values[:, start:end] for name, (start, end, _, _) in self.float_fields.items()}
            fields.update({name: identity[:, start:end] for name, (start, end) in self.int_fields.items()})
            fields.update(contact_count=count, contact_count_by_world=by_world)
            fields['contact_sample_time'] = self.sample_times[bank_index]
            fields['contact_sample_id'] = self.sample_ids[bank_index]
            fields['contact_body_com_position'] = self.body_com[bank_index]
            self.banks.append(fields)
        self.inputs = tuple(tuple(getattr(bank.contact, name).view(dtype).flatten()
                                  for name, dtype in (("worldid", tx.i32), ("geom", tx.i32),
                                                      ("dim", tx.i32), ("pos", tx.f32),
                                                      ("frame", tx.f32), ("dist", tx.f32))) for bank in banks)
        self.addresses = tuple(bank.contact.efc_address.view(tx.i32).flatten() for bank in banks)
        self.extractions = self.merges = self.copies = 0

    def prepare(self, stream, all_mask):
        self.all_mask = all_mask
        self.serial.zero_(stream=stream)
        for ids in self.sample_ids:
            ids.zero_(stream=stream)
        for index in range(2):
            self.update(index, stream)
        # Warm merge without changing either published bank's records.
        self.update(0, stream, mask=all_mask)
        self.extractions = self.merges = self.copies = 0

    def remember_initial(self, stream):
        """Freeze the validated commit sample for repeatable reset readback."""
        values, identity, count, _ = self.raw[0]
        host_count = np.empty(1, dtype=np.int32)
        count.copy_to_host(host_count, stream=stream)
        size = int(host_count[0])
        if not 0 <= size <= self.capacity:
            raise ValueError("initial contact count exceeds prepared capacity")
        self.initial = (tx.clone(values[:size]).flatten(), tx.clone(identity[:size]).flatten(),
                        tx.clone(count))

    def update(self, index, stream, *, mask=None, integrated=False, record=True,
               restore_initial=False, previous_candidate=False):
        if self._mode == "cuda" and integrated and mask is None and not restore_initial and not previous_candidate:
            self.cuda_commands.run(index, stream, self._update, stream, integrated=True, record=False)
            if record:
                self.extractions += 1
            return
        self._update(index, stream, mask=mask, integrated=integrated, record=record,
                     restore_initial=restore_initial, previous_candidate=previous_candidate)

    def _update(self, index, stream, *, mask=None, integrated=False, record=True,
                restore_initial=False, previous_candidate=False):
        native = self.native[index]
        previous = index if previous_candidate else 1 - index
        old_rows = self.flat[previous][:3]
        if previous_candidate:
            for saved, source in zip(self.continuation_rows, old_rows):
                saved.assign(source, stream=stream)
            old_rows = self.continuation_rows
        selector = self.all_mask if mask is None else mask
        baseline = self.initial if restore_initial else None
        merge = mask is not None or baseline is not None
        _next_sample(self.serial, mode=self._mode, stream=stream)
        _sample_identity(self.serial, self.sample_ids[previous], self.sample_ids[index],
                         selector, mode=self._mode, stream=stream)
        target = 2 if merge else index
        inputs = self.inputs[index]
        _ids(native.nacon, *inputs[:3], self.addresses[index], native.nefc, self.flags, self.ids,
             self.nworld, self.model.ngeom, native.njmax,
             native.contact.efc_address.shape[1], int(self.model.opt.cone), mode=self._mode, stream=stream)
        self.force_operation(self.model, native, self.ids, False, self.force)
        self.raw[target][3].zero_(stream=stream)
        _measure(native.nacon, self.ids, *inputs, self.force_flat, *self.flat[target],
                 self.flags, mode=self._mode, stream=stream)
        if record:
            self.extractions += 1
        _sample_reference(native.time, self.sample_times[previous], self.sample_times[index],
                          self.native_com[index], self.flat_com[previous], self.flat_com[index],
                          selector, self.flags, self.model.nbody * 3,
                          not integrated, mode=self._mode, stream=stream)
        if merge:
            self.raw[index][2].zero_(stream=stream)
            self.raw[index][3].zero_(stream=stream)
            new = self.flat[2][:3] if baseline is None else baseline
            _merge(*old_rows, *new, selector, *self.flat[index],
                   self.flags, mode=self._mode, stream=stream)
            if record:
                self.merges += 1

    def capture_time(self, index, stream):
        # Snapshot the actual last substep start; subtraction after integration
        # would not recover its exact float32 value.
        self.sample_times[index].assign(self.native[index].time, stream=stream)

    def copy(self, source, target, stream):
        for out, old in zip(self.raw[target], self.raw[source]):
            out.assign(old, stream=stream)
        self.sample_times[target].assign(self.sample_times[source], stream=stream)
        self.sample_ids[target].assign(self.sample_ids[source], stream=stream)
        self.body_com[target].assign(self.body_com[source], stream=stream)
        self.copies += 1

    @property
    def allocated_bytes(self):
        initial_bytes = 0 if self.initial is None else sum(a.size * 4 for a in self.initial)
        scratch_bytes = sum(a.size * 4 for a in self.continuation_rows or ())
        return (scratch_bytes + sum(a.size*4 for bank in self.raw for a in bank) + self.capacity*28
                + self.nworld*24 + 8 + sum(a.size*4 for a in self.body_com) + initial_bytes)


@tx.kernel(gradient="unsupported")
def _sample_reference(time: tx.Array[tx.f32], previous: tx.Array[tx.f32], output: tx.Array[tx.f32],
                      com: tx.Array[tx.f32], previous_com: tx.Array[tx.f32],
                      output_com: tx.Array[tx.f32], mask: tx.Array[tx.bool1],
                      flags: tx.Array[tx.i32], width: tx.i32, refresh_time: tx.bool1):
    for i in tx.range(output_com.shape[0]):
        world = i // width
        if mask[world]:
            output_com[i] = com[i]
            if not tx.isfinite(com[i]):
                tx.atomic_or(flags[0], 131072)
        else:
            output_com[i] = previous_com[i]
        if refresh_time and i % width == 0:
            if mask[world]:
                output[world] = time[world]
            else:
                output[world] = previous[world]
