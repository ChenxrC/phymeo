"""Compact TYX workspace for a single coupled world, owned by ElasticWorkspace."""

from contextlib import ExitStack

import numpy as np

from ..core.capabilities import SolverFailure

# Keep the dense Schur complement bounded. Larger patches use J and J M^-1.
_DENSE_MAX = 32


class ContactBlock:
    def __init__(self, work, count, iterations, warmup, nv, friction):
        from . import _rigid_exchange as exchange
        from ._rigid_contact_kernels import (
            project,
            project_sparse,
            refine,
            refine_cuda,
            seed_normals,
        )

        self.key = count, iterations, warmup, nv, friction
        self.sparse = count > _DENSE_MAX
        d = count*3

        self.host = np.zeros((d+nv, 9+nv), np.float64)
        self.result = np.zeros(d+2+2*nv+3*d, np.float64)
        with ExitStack() as buffers:
            def scratch(shape, dtype=np.float64):
                return work.buffer(np.empty(shape, dtype), lifetime=buffers)

            self.packet = work.buffer(self.host, lifetime=buffers)
            self.output = work.buffer(self.result, lifetime=buffers)
            a = scratch((d, 11+2*nv if self.sparse else 6+d))
            jm = scratch((d, nv))
            self.ids = np.zeros(d, np.int32)
            indices = self.indices = work.buffer(self.ids, lifetime=buffers)
            dv = scratch(nv+3*d if self.sparse else 1)
            calls = [(exchange.prepare, (d, nv, self.packet, jm, a))]
            if self.sparse:
                calls.append((exchange.sparse, (d, nv, self.packet, jm, a)))
                main = project_sparse, (count, iterations, warmup, nv, a, self.output, dv, indices)
            else:
                active = work.buffer(np.array([count], np.int32), lifetime=buffers)
                calls.append((exchange.dense, (d*d, d, nv, self.packet, jm, a, indices)))
                main = project, (active, iterations, warmup, a, self.output)
            if not friction and not self.sparse and count > 1:
                seed = (active, min(iterations, 4*count), a, scratch((count, count+1)),
                        scratch((count, count+1)), scratch(count, np.int32), scratch(count), scratch(count))
                calls.append((seed_normals, seed))
            calls.append(main)
            if friction and 1 < count <= 8:
                joint = (active, min(200, iterations), a, self.output)
                calls.append((refine_cuda, (32, *joint)) if work.mode == "cuda" else (refine, (1, *joint)))
            calls.append((exchange.respond, (nv+d, d, nv, int(self.sparse), self.packet, jm,
                                              indices, dv, self.output)))
            self.graph = None
            if work.mode == "cuda":
                self.commands = tuple(work.bind(kernel, [args]) for kernel, args in calls)
                if work._graph is not None:
                    stream = work._rigid_stream
                    graph = work.tx.Graph(stream=stream, mode="cuda_stream", optimize=False)
                    buffers.callback(graph.destroy)
                    with graph:
                        for command in self.commands:
                            command(stream)
                    if graph.backend != "cuda":
                        raise RuntimeError("rigid contact requires a native CUDA graph")
                    self.graph = graph
            else:
                batch = work.tx.CpuLaunchBatch(mode=work.mode, dispatch="prepared_list")
                buffers.callback(batch.close)
                with batch.capture():
                    for kernel, args in calls:
                        kernel(*args, mode=work.mode)
                self.launch = batch.finalize().replay
            self.buffers = buffers.pop_all()

    def solve(self, work, rows, inverse, weights, velocity, particles, total):
        d = len(rows)*3
        nv = len(velocity)
        a = self.host
        a.fill(0.)
        nodes, mapping = np.unique(np.concatenate([r[2] for r in rows]), return_inverse=True)
        self.ids.fill(0)
        cursor = 0
        for i, row in enumerate(rows):
            ids, w, n, jac, mobility, target, mu = row[2:9]
            block = a[3*i:3*i+3]
            block[:, 0] = n
            block[0, 3:6] = mu, target, np.trace(mobility)
            block[:, 9:] = jac
            slots = block[:len(ids)]
            slots[:, 1] = w
            slots[:, 2] = weights[ids]*w
            slots[:, 6:9] = particles[ids]
            self.ids[3*i:3*i+len(ids)] = mapping[cursor:cursor+len(ids)]
            cursor += len(ids)
        a[d:, 0] = velocity
        a[d:, 9:] = inverse
        result = self._run(work)
        total += result[d+2:d+2+nv]
        velocity[:] = result[d+2+nv:d+2+2*nv]
        particles[nodes] += result[d+2+2*nv:].reshape(-1, 3)[:len(nodes)]
        for row, value in zip(rows, result[:d].reshape(-1, 3), strict=True):
            row[9][:] = value
        return int(result[d+1])

    def _run(self, work):
        if not np.isfinite(self.host).all():
            raise SolverFailure("non-finite rigid contact block")
        if work.mode == "cuda":
            stream = work._rigid_stream
            try:
                self.packet.copy_from(self.host, stream=stream)
                self.indices.copy_from(self.ids, stream=stream)
                if self.graph is not None:
                    self.graph.replay()
                else:
                    for command in self.commands:
                        command(stream)
                self.output.copy_to_host(self.result, stream=stream)
            except BaseException:
                stream.synchronize()
                raise
            result = self.result
        else:
            work.upload(self.packet, self.host)
            work.upload(self.indices, self.ids)
            self.launch()
            result = self.output
        if not np.isfinite(result).all():
            raise SolverFailure("non-finite rigid contact solve")
        return result


def project_contacts(backend, rows, inverse, weights, velocity, particles, total, iterations, warmup):
    work = backend._workspace
    with backend._tx.use_runtime(backend._runtime):
        if work.mode == "cuda" and not hasattr(work, "_rigid_stream"):
            work._rigid_stream = work.tx.cuda_stream()
            work.resources.callback(work._rigid_stream.destroy)
        block = getattr(work, "_rigid_block", None)
        key = len(rows), iterations, warmup, len(velocity), any(row[8] for row in rows)
        if block is None or block.key != key:
            new = ContactBlock(work, *key)
            if block is None:
                work.resources.callback(lambda: work._rigid_block.buffers.close())
            else:
                block.buffers.close()
            work._rigid_block = block = new
        return block.solve(work, rows, inverse, weights, velocity, particles, total)
