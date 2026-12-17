"""Green strain energy rows shared by the TYX mesh solvers."""

import numpy as np


def _color(groups, *, sparse=False):
    """Greedy coloring with compact masks for typical element/contact degrees."""
    used = {}
    layers = []
    for i, ids in enumerate(groups):
        if sparse:
            banned = set().union(*(used.get(v, ()) for v in ids))
            color = 0
            while color in banned:
                color += 1
            for v in ids:
                used.setdefault(v, set()).add(color)
        else:
            mask = 0
            for v in ids:
                mask |= used.get(v, 0)
            bit = (mask + 1) & ~mask
            color = bit.bit_length() - 1
            if color >= 256:
                # Avoid allocating wide masks at every endpoint of a fan.
                return _color(groups, sparse=True)
            for v in ids:
                used[v] = used.get(v, 0) | bit
        if color == len(layers):
            layers.append([])
        layers[color].append(i)
    return np.asarray([v for layer in layers for v in layer], np.int32), np.cumsum([0] + list(map(len, layers)))


class ElementGeometry:
    fixed_iterations = False

    def checked_edges(self, position, *, keys=(), prefix=""):
        vertices = position.astype(float)[self.ids]
        edges = vertices[:, 1:] - vertices[:, :1]

        def reject(mask, bad, reason):
            message = prefix + reason
            if keys:
                cell = np.flatnonzero(mask)[np.flatnonzero(bad)[0]]
                message = f"world {keys[cell // (len(edges)//len(keys))]}: {message}"
            raise FloatingPointError(message)

        if np.any(self.solid):
            bad = np.linalg.det(edges[self.solid]) <= 0
            if np.any(bad):
                reject(self.solid, bad, "inverted tetrahedron")
        tri = edges[self.membrane]
        if len(tri):
            bad = np.linalg.norm(np.cross(tri[:, 0], tri[:, 1]), axis=1) == 0
            if np.any(bad):
                reject(self.membrane, bad, "collapsed membrane")


class ElasticElements(ElementGeometry):
    """Each row contributes k C² / 2, C = tr(D Q Dᵀ)/2 - c for edge matrix D.

    Normal and shear strains and the trace together give StVK energy.
    Triangles use plane stress. No dependence on world translation or rotation.
    """

    def __init__(self, meshes, local):
        ids, rows, blocks, kinds = [], [], [0], []
        for mesh in meshes:
            d = mesh.elements.shape[1] - 1
            nu, young = mesh.poisson_ratio, mesh.young_modulus
            mu = young / (2 * (1 + nu))
            lam = young * nu / ((1 + nu) * (1 - (d - 1) * nu))
            for cell, inv, volume in zip(mesh.elements, mesh.gradients, mesh.measure * mesh.thickness, strict=True):
                kinds.append(d)
                idx = local[cell].tolist()
                ids.append(idx if d == 3 else [*idx, idx[0]])
                def add(q, ref, stiffness):
                    coeff = np.zeros((3, 3))
                    coeff[:d, :d] = q
                    rows.append([*coeff.flat, ref, volume * stiffness, 0.])

                for a in range(d):
                    u = inv[:, a]
                    add(np.outer(u, u), .5, 2 * mu)
                    for b in range(a):
                        uv = np.outer(u, inv[:, b])
                        add(uv + uv.T, 0., mu)
                if lam:
                    add(inv @ inv.T, .5 * d, lam)
                blocks.append(len(rows))
            for nodes, gradient, stiffness in mesh.hinges:
                ids.append(local[nodes].tolist())
                kinds.append(1)
                for direction in np.eye(3):
                    coeff = np.outer(gradient, direction)
                    rows.append([*coeff.flat, 0., stiffness, 1.])
                blocks.append(len(rows))
        self.ids = np.asarray(ids, np.int32)
        self.blocks = np.asarray(blocks, np.int32)
        self.rows = np.asarray(rows, float)
        self.solid = np.asarray(kinds) == 3
        self.membrane = np.asarray(kinds) == 2
        with np.errstate(over="ignore"):
            fp = self.rows.astype(np.float32)
        if not np.isfinite(fp).all() or np.any(fp[:, 10] <= 0):
            raise ValueError("elastic data outside FP32 range")


class StrainProjection(ElasticElements):
    method = "xpbd"
    solves_floor = False

    def __init__(self, meshes, local):
        super().__init__(meshes, local)
        self.order, self.offsets = _color(self.ids)

    def _uniform_tets(self, work, lengths):
        return (work.mode == "cuda" and work.worlds == 1 and len(lengths) > 0
                and self.solid.all() and np.all(lengths == lengths[0]))

    def prepare(self, work):
        from ._elastic_kernels import project_elements

        alpha = 1. / (self.rows[:, 10] * float(work.h)**2)
        rows = self.rows.copy()
        rows[:, 10] = alpha
        lengths = np.diff(self.blocks)
        if self._uniform_tets(work, lengths):
            from ._xpbd_tets import prepare_tetrahedra
            return prepare_tetrahedra(work, self, rows)
        # Interleave matching strain components of adjacent lanes. Each cell
        # still visits its own rows in the original order, including mixed meshes.
        row_ids = np.arange(len(rows), dtype=np.int32)
        ids, blocks, order = self.ids, self.blocks, self.order
        if work.mode == "cuda" and work.worlds == 1:
            ids = ids[order]
            indices = np.repeat(order, lengths[order])
            lengths = lengths[order]
            blocks = np.cumsum(np.r_[0, lengths], dtype=np.int32)
            local = row_ids - np.repeat(blocks[:-1], lengths)
            rows_in_order = self.blocks[indices] + local
            order = np.arange(len(order), dtype=np.int32)
            perm = np.argsort(local, kind='stable')
            row_ids[perm] = np.arange(len(rows))
            rows = rows[rows_in_order[perm]]
        with np.errstate(over="ignore"):
            packed = rows.astype(np.float32)
        if not np.isfinite(packed).all() or np.any(packed[:, 10] <= 0):
            raise FloatingPointError("scaled elastic compliance outside FP32 range")
        lagrange = work.buffer(np.zeros(len(alpha), np.float32))
        args = [work.buffer(x) for x in (order, ids, blocks, np.ascontiguousarray(packed.T), row_ids)]
        args.extend((work.weights, work.position, lagrange))
        sweep = work.colors(project_elements, self.offsets, args)

        def reset(_prediction, stream=None):
            work.zero(lagrange, stream)

        return reset, sweep, work.bind_residual(args[1], args[2], rows, lam=lagrange, row_ids=args[4])
