"""Swept surface candidates and a split, frictional TYX contact solve.

The trajectory used for detection is linear between the accepted and provisional
node positions. A separated witness plane bounds the next safe time. Unresolved
motion rejects the entire frame instead of publishing an uncertified crossing.
"""

from contextlib import ExitStack
from itertools import combinations

import numpy as np

from ..core.capabilities import SolverFailure
from ..core.particle_contact import MeshContact
from ._elastic_elements import _color

_GAP = 2.e-7  # metres
_SPEED = 2.e-5  # m/s


class SurfaceQuery:
    """Refit swept leaf bounds on device. Preserve authored feature order."""

    def __init__(self, groups):
        self.groups = []
        count = 0
        for kind, first, second, gap, mu, tag, adjacent in groups:
            edge = kind == "edge_edge"
            left = np.asarray(first, np.int32).reshape(-1, 2 if edge else 1)
            right = np.asarray(second, np.int32).reshape(-1, 2 if edge else 3)
            if not len(left) or not len(right):
                continue
            if not edge:
                left = np.repeat(left, 2, axis=1)
            else:
                right = np.column_stack((right, right[:, 1]))
            offsets, neighbors = [0], []
            if adjacent:
                for i in range(max(adjacent)+1):
                    neighbors.extend(sorted(adjacent.get(i, ())))
                    offsets.append(len(neighbors))
            count += len(left)*len(right)
            if count > np.iinfo(np.int32).max:
                raise ValueError("surface pair count exceeds TYX i32 indexing")
            if not 0 < gap <= np.finfo(np.float32).max or not np.float32(gap):
                raise ValueError("contact clearance outside FP32 range")
            self.groups.append((kind, gap, mu, tag, left, right, np.asarray(offsets, np.int32),
                                np.asarray(neighbors or [0], np.int32)))
        self._materials = np.asarray([(g[1], g[2]) for g in self.groups], dtype=float)
        self._workspace = self._combined_workspace = None

    def _reserve(self, work, capacity):
        # The previous sweep is synchronized. Release its scratch rather than
        # retaining each high-water allocation until the solver is closed.
        with ExitStack() as pending:
            ids = work.buffer(np.empty((capacity, 7), np.int32), lifetime=pending)
            gaps = work.buffer(np.empty(capacity, np.float32), lifetime=pending)
            result = work.buffer(np.empty((capacity, 9), np.float32), lifetime=pending)
            self._bound = None
            self._storage.close()
            self._storage.enter_context(pending.pop_all())
            self._ids, self._gaps, self._result = ids, gaps, result
        self._capacity = capacity

    def rows(self, solver, work, start, end):
        from ._surface_query_kernels import query_surface, swept_bounds, swept_pairs

        if not self.groups:
            return []
        if self._workspace is not work:
            self._calls = []
            self._bounds = []
            for g, (kind, gap, _, _, left, right, offsets, neighbors) in enumerate(self.groups):
                # Tiny products do not amortize a separate refit launch.
                threshold = 1_048_576 if work.mode == "cuda" else 65_536
                size = 32 if len(right) >= 64 and len(left)*len(right) >= threshold else 1
                leaves = (len(right)+size-1)//size
                boxes = work.buffer(np.empty((leaves if size > 1 else 1, 6), np.float32))
                rhs = work.buffer(right)
                if size > 1:
                    self._bounds.append((leaves, size, len(right), rhs, boxes))
                self._calls.append((len(left)*leaves, len(right), leaves, size, boxes, g, int(kind == "edge_edge"),
                                    int(len(offsets) > 1), np.float32(gap), work.buffer(left),
                                    rhs, work.buffer(offsets), work.buffer(neighbors)))
            self._used = work.buffer(np.zeros(1, np.int32))
            self._storage = work.resources.enter_context(ExitStack())
            self._reserve(work, 64)
            self._workspace = work
        while True:
            # Packed mesh and rigid queries can alternate on the same work.
            # Rebind on a new source pair, workspace or high-water allocation.
            if work.mode == "cuda":
                if self._bound is None or self._bound[0] is not start or self._bound[1] is not end:
                    refit = work.bind(swept_bounds, [(n, size, width, rhs, start, end, boxes)
                                                      for n, size, width, rhs, boxes in self._bounds])
                    sweep = work.bind(swept_pairs, [(*args, start, end, self._capacity, self._used,
                                                     self._ids, self._gaps) for args in self._calls])
                    self._bound = start, end, refit, sweep
                _, _, refit, sweep = self._bound
                refit()
            else:
                for n, size, width, rhs, boxes in self._bounds:
                    swept_bounds(n, size, width, rhs, start, end, boxes, mode=work.mode)
            work.zero(self._used)
            if work.mode == "cuda":
                sweep()
            else:
                for args in self._calls:
                    swept_pairs(*args, start, end, self._capacity, self._used, self._ids, self._gaps, mode=work.mode)
            solver._runtime.sync()
            count = int(work.read(self._used)[0])
            if not count:
                return []
            if count <= self._capacity:
                break
            # Retry the same sweep after growth. Never drop contacts on overflow.
            self._reserve(work, 1 << (count-1).bit_length())
        query_surface(count, self._ids, self._gaps, start, end, self._result, mode=work.mode)
        solver._runtime.sync()
        result = work.read_prefix(self._result, count)
        if np.any(result[:, 0] < 0):
            raise SolverFailure("unresolved or coincident surface features; reduce the timestep")
        live = np.flatnonzero(result[:, 0])
        if not len(live):
            return []
        ids = work.read_prefix(self._ids, count)
        # Atomic fill order varies across devices. Restore authored feature order.
        order = live[np.lexsort((ids[live, 6], ids[live, 5]))]
        selected = result[order]
        if not np.isfinite(selected).all():
            raise SolverFailure("non-finite surface result")
        groups = ids[order, 5]
        rows = np.empty((len(order), 9), dtype=float)
        rows[:, :7] = selected[:, 2:]
        rows[:, 7:] = self._materials[groups]
        return [(distance, self.groups[g][0], nodes, row, self.groups[g][3])
                for distance, g, nodes, row in zip(selected[:, 1].tolist(), groups.tolist(),
                                                    ids[order, :4].tolist(), rows, strict=True)]

    def combined(self, solver, start, end):
        work = solver._workspace
        with solver._tx.use_runtime(solver._runtime):
            if self._combined_workspace is not work:
                self._first = work.buffer(start.astype(np.float32))
                self._last = work.buffer(end.astype(np.float32))
                self._combined_workspace = work
            else:
                work.upload(self._first, start.astype(np.float32))
                work.upload(self._last, end.astype(np.float32))
            return self.rows(solver, work, self._first, self._last)


def _topology(faces):
    edges = np.array(sorted({tuple(sorted(e)) for f in faces for e in combinations(f, 2)}))
    neighbors = {i: {i} for i in np.unique(faces)}
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    return faces, edges, neighbors


def _groups(meshes, local, sphere):
    surfaces = [_topology(local[m.surface]) for m in meshes]
    for slot, (mesh, (faces, edges, adjacent)) in enumerate(zip(meshes, surfaces)):
        if sphere is not None:
            i, radius = sphere
            yield "sphere_triangle", [i], faces, radius, 0., None, None
        gap = mesh.self_contact_distance
        if gap:
            yield "vertex_triangle", list(adjacent), faces, gap, mesh.friction, None, adjacent
            yield "edge_edge", edges, edges, gap, mesh.friction, None, adjacent
        for j in range(slot):
            other = meshes[j]
            gap = max(mesh.contact_distance, other.contact_distance)
            if gap:
                mu = np.sqrt(mesh.friction * other.friction)
                alt, other_edges, nodes = surfaces[j]
                yield "vertex_triangle", list(adjacent), alt, gap, mu, None, None
                yield "vertex_triangle", list(nodes), faces, gap, mu, None, None
                yield "edge_edge", edges, other_edges, gap, mu, None, None


class MeshContactPlan:
    def __init__(self, plan, meshes, local, sphere, inverse_mass):
        self.inverse_mass = inverse_mass
        self.plan = plan
        self.ball = sphere
        self.active = any(m.self_contact_distance for m in meshes)
        self.inter_mesh = len(meshes) > 1 and any(m.contact_distance for m in meshes)
        self.query = SurfaceQuery(_groups(meshes, local, sphere))

    @staticmethod
    def _project(features, solver, work, scratch, *, velocity):
        from ._mesh_contact_kernels import project_colors, project_features

        groups = [f[2] for f in features]
        nodes = np.asarray(groups, np.int32)
        rows = np.array([f[3] for f in features], np.float32)
        if velocity:
            rows[:, 7] = 0.
        else:
            rows[:, 8] = 0.
        order, offsets = _color(groups)
        args = [scratch(order), scratch(nodes), scratch(rows), work.weights,
                work.velocity if velocity else work.position]
        dual = scratch(np.zeros((len(rows), 4), np.float32))
        rounds = solver._config.iterations if len(offsets) > 2 else 1
        if work.mode == "cuda" and len(offsets) > 2 and len(rows) <= 262144:
            # Bound a single block's work even with a large iteration budget.
            # Keep the accumulated impulses across launches, as in the split path.
            batch = 262144 // len(rows)
            starts = scratch(offsets.astype(np.int32))
            for first in range(0, rounds, batch):
                project_colors(min(batch, rounds-first), len(offsets)-1, starts, *args, dual,
                               mode=work.mode)
        else:
            for _ in range(rounds):
                for first, last in zip(offsets[:-1], offsets[1:]):
                    project_features(int(last-first), int(first), *args, dual, mode=work.mode)
        solver._runtime.sync()
        if velocity:
            return nodes, work.read(dual)

    def resolve(self, solver, work, q, v, scratch):
        # A correction changes closest points and may release a neighboring
        # triangle. Rebuild the active set before computing physical impulses.
        for iteration in range(solver._config.iterations + 1):
            hits = self.query.rows(solver, work, work.original, work.position)
            features = sorted((hit[:4] for hit in hits), key=lambda f: f[0])
            penetrating = [f for f in features if f[0] < -_GAP]
            if not penetrating:
                break
            if iteration == solver._config.iterations:
                raise SolverFailure("surface projection incomplete; reduce the timestep")
            self._project(penetrating, solver, work, scratch, velocity=False)
            np.copyto(q, work.read(work.position))
            if not np.isfinite(q).all():
                raise SolverFailure("non-finite surface projection")
            work._mesh.checked_edges(q)
            if self.plan.has_floor and np.any(q[:, 2] < self.plan.height + self.plan.radii - _GAP):
                raise SolverFailure("surface response conflicts with the ground")
        if not features:
            return ()
        nodes, impulses = self._project(features, solver, work, scratch, velocity=True)
        np.copyto(v, work.read(work.velocity))
        if not np.isfinite(v).all() or not np.isfinite(impulses).all():
            raise SolverFailure("non-finite surface response")
        rows = np.asarray([f[3] for f in features])
        weights, normals = rows[:, :4], rows[:, 4:7]
        relative = (weights[:, None, :] @ v[nodes])[:, 0, :]
        speeds = (relative[:, None, :] @ normals[:, :, None])[:, 0, 0]
        loaded = impulses[:, 3] > 0
        bad_speed = (speeds < -_SPEED) | (loaded & (speeds > _SPEED))
        friction = loaded & (rows[:, 8] != 0)
        bad_friction = np.zeros(len(rows), bool)
        if friction.any():
            w = weights[friction]
            denom = ((w*w)[:, None, :] @ self.inverse_mass[nodes[friction]][:, :, None])[:, 0, 0]
            tangent = impulses[friction, :3]
            trial = tangent - (relative[friction] - speeds[friction, None] * normals[friction]) / denom[:, None]
            cap = rows[friction, 8] * impulses[friction, 3]
            trial *= np.minimum(1., cap / np.maximum(np.linalg.norm(trial, axis=1), 1.e-30))[:, None]
            bad_friction[friction] = denom * np.linalg.norm(trial-tangent, axis=1) > _SPEED
        # Preserve the first failure in the original feature order.
        failed = np.flatnonzero(bad_friction | bad_speed)
        if len(failed):
            if bad_friction[failed[0]]:
                raise SolverFailure("surface friction did not converge")
            raise SolverFailure("surface velocity solve incomplete; reduce the timestep")
        return tuple(MeshContact(self.plan.world, f[1], tuple(ids), tuple(w), tuple(normal), f[0],
                                 dual[3], tuple(dual[:3]))
                     for f, ids, w, normal, dual in zip(features, self.plan.ids[nodes].tolist(),
                                                       weights.tolist(), normals.tolist(),
                                                       impulses.tolist(), strict=True))
