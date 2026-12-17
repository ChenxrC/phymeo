"""Vertex block descent over the same rest elements as XPBD."""

from dataclasses import dataclass

import numpy as np

from ..core.capabilities import SolverCapabilities
from ..core.validation import finite_real
from ._elastic_elements import ElasticElements, _color


@dataclass(frozen=True)
class BlockSettings:
    iterations: int
    tolerance: float
    constraints = plane = None
    reference_length = 1.

    def __post_init__(self):
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, (int, np.integer)) or self.iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if finite_real(self.tolerance, "tolerance") < 0:
            raise ValueError("tolerance must be nonnegative")

    @property
    def capabilities(self):
        return SolverCapabilities(backend="tyx", dtypes=frozenset(["float32"]), features=frozenset(["particles"]))


class VertexBlocks(ElasticElements):
    method = "vbd"
    solves_floor = True

    def __init__(self, meshes, local, n, floor):
        super().__init__(meshes, local)
        self.floor = floor
        incidence = [[] for _ in range(n)]
        for cell, nodes in enumerate(self.ids):
            for corner, i in enumerate(nodes):
                if corner != 3 or nodes[0] != i:
                    incidence[i].append((cell, corner))
        self.order, self.offsets = _color([[cell for cell, _ in row] for row in incidence])
        self.starts = np.cumsum([0] + list(map(len, incidence)), dtype=np.int32)
        self.incident = np.asarray([pair for row in incidence for pair in row], np.int32)

    def rest_frequency(self, rest, inverse_mass):
        """Largest local rest frequency (rad/s), not a global CFL bound."""
        # At rest each strain row contributes k*g*g^T to a vertex block.
        # Traverse the solver's actual rows, including bend terms. Limit
        # temporary storage even for fine meshes with many incident cells.
        diagonal = np.zeros((len(rest), 3, 3), np.float64)
        for start in range(0, len(self.ids), 4096):
            ids = self.ids[start:start+4096]
            offsets = self.blocks[start:start+len(ids)+1]
            rows = self.rows[offsets[0]:offsets[-1]]
            coeff = rows[:, :9].reshape(-1, 3, 3)
            points = rest[ids].astype(np.float64)
            edges = points[:, 1:] - points[:, :1]
            gradients = coeff @ np.repeat(edges, np.diff(offsets), axis=0)
            linear = rows[:, 11] != 0
            gradients[linear] = coeff[linear]
            gradients = np.concatenate((-gradients.sum(axis=1, keepdims=True), gradients), axis=1)
            blocks = np.einsum("r,rij,rik->rijk", rows[:, 10], gradients, gradients)
            np.add.at(diagonal, ids, np.add.reduceat(blocks, offsets[:-1] - offsets[0]))
        return float(np.sqrt((np.linalg.eigvalsh(diagonal)[:, -1] * inverse_mass).max()))

    def prepare(self, work):
        from ._vbd_kernels import solve_color

        h2 = np.float32(float(work.h)**2)
        if not np.isfinite(h2) or h2 <= 0:
            raise FloatingPointError("squared timestep outside FP32 range")
        target = work.buffer(np.empty((len(self.order), 3), np.float32))
        scale = work.read(work.weights).astype(float) * float(work.h)**2
        args = [work.buffer(x) for x in (self.order, self.starts, self.incident, self.ids,
                                         self.blocks, np.ascontiguousarray(self.rows.T, np.float32))]
        reaction = work.contact.correction if work.contact else work.buffer(np.zeros((1, 3), np.float32))
        floor = work.buffer(self.floor if self.floor is not None else np.zeros(1, np.float32))
        args.extend([h2, work.weights, target, work.position, int(self.floor is not None), floor, reaction])
        sweep = work.colors(solve_color, self.offsets, args)

        def reset(_prediction, stream=None):
            if work.mode == "cuda":
                target.copy_from_device(work.position, stream=stream)
            else:
                np.copyto(target, work.position)

        vertices = args[1], args[2], scale, target, floor, int(self.floor is not None)
        return reset, sweep, work.bind_residual(args[3], args[4], self.rows, vertices=vertices)
