"""World-local candidate pairs and per-step buffers for TYX colored contact sweeps."""

from itertools import chain

import numpy as np

from ..core.particle_contact import ParticleContact


class ParticleContactPlan:
    def __init__(self, world, ids, radii, height, material, *, floor_sphere=None):
        self.world, self.ids, self.radii = world, ids, radii
        self.height = np.float32(0 if height is None else height)
        if not np.isfinite(self.height):
            raise ValueError("ground height is outside FP32 range")
        self.material = material
        self.has_floor = height is not None
        self.has_spheres = len(ids) > 1 and bool(np.any(radii > 0))
        self.all_spheres = bool(np.all(radii > 0))
        if floor_sphere is not None:
            # Only floor geometry sees this radius. The triangle solver owns
            # sphere-mesh contacts, so never register it in the particle grid.
            self.radii = radii.copy()
            self.radii[floor_sphere[0]] = floor_sphere[1]
        self._mixed_labels = {}
        # Even an isolated surviving edge received repeated velocity sweeps if
        # the original topology contained two edges incident on the same body.
        self.repeat_mixed_velocity = (not self.all_spheres and self.has_spheres
                                      and (len(ids) > 2 or self.has_floor))

    def mixed_schedule(self, rows):
        a, b = rows.T
        particle = b >= 0
        degree = np.bincount(np.r_[a, b[particle]], minlength=len(self.ids))
        shared = degree[a] > 1
        shared[particle] |= degree[b[particle]] > 1
        if not shared.any():
            return np.arange(len(rows)), (0, len(rows))

        # Isolated edges commute with every other edge. Only shared endpoints
        # need labels from the legacy topology. Keep the last working set.
        keys = [tuple(row) for row in rows[shared].tolist()]
        cached = self._mixed_labels
        missing = set(keys).difference(cached)
        if missing:
            retained = {key: cached[key] for key in keys if key in cached}
            retained.update(_mixed_reference_labels(self.radii, missing))
            self._mixed_labels = cached = retained
        labels = np.empty(len(rows), dtype=np.int64)
        labels[shared] = [cached[key] for key in keys]
        labels[~shared] = labels[shared].min()
        order = np.argsort(labels, kind="stable")
        offsets = np.r_[0, np.flatnonzero(np.diff(labels[order])) + 1, len(rows)]
        return order, offsets


def _mixed_reference_labels(radii, wanted):
    """Replay legacy greedy color assignment, retaining only requested labels."""
    spheres = radii > 0
    floor = [a for a, b in wanted if b < 0]
    targets = {}
    for a, b in wanted:
        if b >= 0:
            owner, other = (a, b) if spheres[a] else (b, a)
            targets.setdefault(owner, {})[other] = (a, b)

    # Earlier spheres visit partners in ID order. A suffix of larger IDs
    # cannot change any color inside a prefix: those edges only touch an
    # already-processed sphere and an out-of-prefix partner.
    end = len(radii) if floor else max(max(pair) for pair in wanted) + 1
    last_owner = end - 1 if floor else max(targets)
    used = [0] * end
    points = []
    result = {}
    for i in range(last_owner + 1):
        if not spheres[i]:
            points.append(i)
            continue
        requested = targets.get(i, {})
        stop = max(requested) + 1 if i == last_owner and not floor else end
        occupied = used[i]
        for j in chain(points, range(i + 1, stop)):
            unavailable = occupied | used[j]
            bit = (unavailable + 1) & ~unavailable  # lowest free color
            occupied |= bit
            used[j] |= bit
            if j in requested:
                result[requested[j]] = bit.bit_length()
        used[i] = occupied
    for i in floor:
        result[i, -1] = ((used[i] + 1) & ~used[i]).bit_length()
    return result


def _sphere_schedule(rows, n):
    """Restrict the original complete sphere graph's greedy colors to surviving edges."""
    a, b = rows.T
    # With lexicographically inserted complete-graph edges, color(i,j) + 1 is i XOR j.
    # A fixed XOR label pairs each vertex with at most one other vertex. Every
    # smaller positive label was taken at one endpoint by a lexicographically earlier edge.
    labels = a ^ b
    floor = b < 0
    if floor.any():
        # Its floor edge used the first free label at i: the smallest i XOR j
        # with j outside [0,n). Keep each high bit equal to i whenever feasible.
        vertices = a[floor].astype(np.int64)
        partner = vertices.copy()
        for bit in range(int(n).bit_length() - 1, -1, -1):
            lower_bits = (1 << bit) - 1
            partner[(partner | lower_bits) < n] |= 1 << bit
        labels[floor] = vertices ^ partner
    order = np.argsort(labels, kind="stable")
    offsets = np.r_[0, np.flatnonzero(np.diff(labels[order])) + 1, len(rows)]
    return order, offsets


class _HashGrid:
    def __init__(self, plan, buffer, read, mode, runtime):
        from . import _tyx_particle_hash as kernels

        self.kernels = kernels
        self.buffer, self.read, self.mode, self.runtime = buffer, read, mode, runtime
        self.n = len(plan.ids)
        self.buckets = 1 << (self.n - 1).bit_length()
        # Even at the skin limit a touching pair was at most 2.5*r apart
        # at the last build, within one cell of width 4*r on each axis.
        radius = max(float(plan.radii.max()), float(np.sqrt(np.finfo(np.float32).tiny)))
        self.skin = radius / 4
        self.inv_width = np.float32(0.25 / radius)
        self.anchor = None
        self.cells = buffer(np.empty((self.n, 3), np.int32))
        self.counts = buffer(np.empty(self.buckets, np.int32))
        self.ranks = buffer(np.empty(self.n, np.int32))
        self.members = buffer(np.empty(self.n, np.int32))
        self.sizes = buffer(np.empty(self.n, np.int32))
        self.dummy = buffer(np.empty((1, 2), np.int32))

    def _prefix(self, counts):
        self.runtime.sync()
        offsets = np.r_[np.int64(0), np.cumsum(self.read(counts), dtype=np.int64)]
        if offsets[-1] > np.iinfo(np.int32).max:
            raise ValueError("XPBD spatial hash exceeds i32 pair capacity")
        return self.buffer(offsets.astype(np.int32)), int(offsets[-1])

    def query(self, position, host_position, radii):
        if not np.isfinite(host_position).all():
            return ()  # Existing finite-state checks reject this trial.
        if self.anchor is not None and np.max(np.abs(host_position-self.anchor)) <= self.skin:
            return ()
        self.anchor = host_position.astype(np.float64)
        k, n, mask = self.kernels, self.n, self.buckets - 1
        k.clear(self.buckets, self.counts, mode=self.mode)
        k.bin_particles(n, mask, self.inv_width, position, self.cells, self.ranks, self.counts,
                        mode=self.mode)
        starts, _ = self._prefix(self.counts)
        k.scatter(n, mask, self.cells, starts, self.ranks, self.members, mode=self.mode)
        args = (n, mask, self.cells, starts, self.members, radii)
        k.neighbors(*args, 0, self.ranks, self.sizes, self.dummy, mode=self.mode)
        offsets, size = self._prefix(self.sizes)
        if not size:
            return ()
        pairs = self.buffer(np.empty((size, 2), np.int32))
        k.neighbors(*args, 1, offsets, self.sizes, pairs, mode=self.mode)
        self.runtime.sync()
        return self.read(pairs).tolist()


class _FloorResponse:
    """Reusable velocity sweep for a fixed CUDA workspace with one floor row per vertex."""

    def __init__(self, sweep, work):
        n = sweep.n
        self.velocity = work.velocity
        self.dt = work.h
        self.active = work.buffer(np.empty(n, np.int32))
        self.impulses = work.buffer(np.empty((n, 4), np.float32))
        before = work.buffer(np.empty((n, 3), np.float32))
        self.remove_bias = work.bind(sweep.kernels.remove_position_bias, [
            (n, work.h, sweep.correction, work.velocity, before)])
        self.solve = work.bind(sweep.kernels.solve_contact_velocities, [
            (n, 0, sweep.pairs, sweep.geometry, sweep.weights, self.active,
             before, work.velocity, *sweep.plan.material, self.impulses)])

    def run(self, active):
        self.remove_bias()
        self.active.copy_from(active.astype(np.int32))
        self.impulses.zero()
        self.solve()
        return self.impulses


class ContactSweep:
    def __init__(self, plan, buffer, read, mode, runtime, weights, x, original):
        from . import _tyx_particle_contacts as kernels

        self.plan, self.read, self.mode, self.runtime = plan, read, mode, runtime
        self._floor_response = None
        self.kernels = kernels
        self.weights, self.x, self.original = weights, x, original
        self.radii = buffer(plan.radii)
        self.grid = _HashGrid(plan, buffer, read, mode, runtime) if plan.has_spheres else None
        self.keys = set()
        self.rows = np.empty((0, 2), dtype=np.int32)
        self.groups = []
        self.n = 0
        self.correction = buffer(np.zeros((len(plan.ids), 3), np.float32))
        self.buffer = buffer
        if plan.has_floor:
            self._extend((i, -1) for i in range(len(plan.ids)))

    def _extend(self, pairs):
        previous = len(self.keys)
        self.keys.update((int(i), int(j)) for i, j in pairs)
        if len(self.keys) == previous:
            return
        touched = set()
        if self.n:
            self.runtime.sync()
            touched = {tuple(row) for row in self.rows[self.read(self.touched) != 0]}
        n = len(self.plan.ids)
        rows = np.asarray(sorted(self.keys, key=lambda p: (p[1] < 0, p)), dtype=np.int32)
        if self.plan.all_spheres:
            order, offsets = _sphere_schedule(rows, n)
        else:
            order, offsets = self.plan.mixed_schedule(rows)
        self.rows = rows[order]
        self.n = len(rows)
        self.groups = [(int(a), int(b - a)) for a, b in zip(offsets, offsets[1:])]
        self.pairs = self.buffer(self.rows)
        self.geometry = self.buffer(np.zeros((self.n, 4), np.float32))
        self.touched = self.buffer(np.asarray([tuple(row) in touched for row in self.rows], np.int32))

    def _refresh(self, host_position):
        if self.grid is not None:
            self._extend(self.grid.query(self.x, host_position, self.radii))

    def detect(self, start, count):
        self.kernels.contact_geometry(count, start, self.pairs, self.x, self.original,
                                      self.radii, self.plan.height, self.geometry, mode=self.mode)

    def project(self):
        if self.grid is not None:
            self.runtime.sync()
            self._refresh(self.read(self.x))
        for start, count in self.groups:
            self.detect(start, count)
            self.kernels.project_contacts(count, start, self.pairs, self.geometry, self.weights,
                                          self.x, self.correction, self.touched, mode=self.mode)

    def penetration(self, host_position):
        self._refresh(host_position)
        if not self.n:
            return 0.0
        self.detect(0, self.n)
        self.runtime.sync()
        geometry = self.read(self.geometry)
        if not np.isfinite(geometry).all():
            return float("inf")
        return float(np.maximum(-geometry[:, 3], 0).max())

    def prepare_floor(self, work):
        if (self.mode == "cuda" and self.grid is None and self.n == len(self.plan.ids)
                and self.groups == [(0, self.n)]):
            self._floor_response = _FloorResponse(self, work)

    def _velocity_sweeps(self, v, dt, iterations, active, scratch):
        cached = self._floor_response
        if cached is not None and v is cached.velocity and dt == cached.dt:
            return cached.run(active)
        scratch = self.buffer if scratch is None else scratch
        before = scratch(np.zeros((len(self.plan.ids), 3), np.float32))
        self.kernels.remove_position_bias(len(self.plan.ids), dt, self.correction, v, before,
                                          mode=self.mode)
        active_buf = scratch(active.astype(np.int32))
        impulses = scratch(np.zeros((self.n, 4), np.float32))
        repeated = len(self.groups) > 1 or self.plan.repeat_mixed_velocity
        for _ in range(iterations if repeated else 1):
            for start, count in self.groups:
                self.kernels.solve_contact_velocities(
                    count, start, self.pairs, self.geometry, self.weights, active_buf,
                    before, v, *self.plan.material, impulses, mode=self.mode,
                )
        return impulses

    def _floor_records(self, active, gaps, values):
        rows = np.flatnonzero(active)
        return tuple(
            ParticleContact(self.plan.world, idx, None, (0., 0., 1.), gap, normal, (x, y, z))
            for idx, gap, (x, y, z, normal) in zip(
                self.plan.ids[rows].tolist(), gaps[rows].tolist(), values[rows].tolist(), strict=True)
        )

    def read_packet(self, source):
        # The graph has already rejected any non-finite contact impulse.
        packet = self.read(source)
        return self._floor_records(packet[:, 0] != 0, packet[:, 1], packet[:, 2:])

    def resolve(self, v, dt, iterations, gap_tolerance, *, scratch=None, captured=False):
        if not self.n:
            return ()
        if captured:
            return self.read_packet(self._floor_response.packet)
        geometry = self.read(self.geometry)
        gaps = geometry[:, 3]
        touched = self.read(self.touched) != 0
        active = (gaps <= 0) | (touched & (gaps <= gap_tolerance))
        if not active.any() and not touched.any():
            return ()
        impulses = self._velocity_sweeps(v, dt, iterations, active, scratch)
        self.runtime.sync()
        values = self.read(impulses)
        if not np.isfinite(values).all():
            raise FloatingPointError("non-finite contact impulse")
        if self._floor_response is not None:
            return self._floor_records(active, gaps, values)
        records = []
        for k in np.flatnonzero(active):
            a, b = self.rows[k]
            ids = self.plan.ids
            records.append(ParticleContact(
                self.plan.world, int(ids[a]), None if b < 0 else int(ids[b]),
                tuple(map(float, geometry[k, :3])), float(gaps[k]),
                float(values[k, 3]), tuple(map(float, values[k, :3])),
            ))
        return tuple(records)
