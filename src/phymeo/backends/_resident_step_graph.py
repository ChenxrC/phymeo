"""Native CUDA graph owners for the existing ordinary fixed-tree transaction.

This deliberately uses the installed legacy TYX Graph(mode='cuda') public API,
not the different 25cpuwhile cuda_stream profile. Captured nodes are the same
M/b assembly, drive solve, candidate FK/energy and acceptance kernels as direct
TyxWorldBatch.step. A successful capture must be record-only and native CUDA.
"""


class FixedTreeStepGraphs:
    def __init__(self, batch, dt):
        if batch._mode != "cuda":
            raise ValueError("fixed-tree CUDA Graph requires mode='cuda'; no fallback")
        if (
            not batch._count
            or len(batch._tree_specs) != batch._count
            or batch._affine_specs
            or batch._floating_specs
            or batch._floating_affine_specs
            or batch._contact_bundles
        ):
            raise ValueError("CUDA Graph profile supports only ordinary fixed trees without contacts")
        self.batch, self.dt = batch, dt
        self.stream = None
        self.graphs = []
        self.counter_deltas = []
        self.closed = False
        self.ready = False
        self.replays = 0
        self.execution_ids = ()
        self.launch_counts = ()

    def prepare(self):
        batch, tx = self.batch, self.batch._tx
        counts = dict(batch._counts)
        storage = batch._trees
        diagnostic_state = (storage._valid, storage.status_codes, storage._pending_info)
        try:
            with batch._device():
                batch._sync()
                counts = dict(batch._counts)
                self.stream = tx.cuda_stream(device=batch._runtime.device)
                batch._graph_record_stream = self.stream
                for src in (0, 1):
                    graph = tx.Graph(stream=self.stream, mode="cuda")
                    self.graphs.append(graph)
                    start = dict(batch._counts)
                    with graph:
                        if not graph.record_only:
                            raise RuntimeError("fixed-tree graph capture must not advance physics")
                        batch._stage_step_candidate(self.dt, src, 1 - src)
                    if graph.backend != "cuda" or graph.fallback_reason:
                        raise RuntimeError("native CUDA Graph required; launch-list fallback rejected")
                    if graph.execution_id is None or graph.launch_count < 6:
                        raise RuntimeError("CUDA graph does not contain the complete fixed-tree step")
                    self.counter_deltas.append({
                        key: value - start.get(key, 0)
                        for key, value in batch._counts.items()
                        if value != start.get(key, 0)
                    })
                self.execution_ids = tuple(graph.execution_id for graph in self.graphs)
                self.launch_counts = tuple(graph.launch_count for graph in self.graphs)
                self.ready = True
        except BaseException:
            # The parent's release stack retains us if native destruction fails.
            self.close()
            raise
        finally:
            batch._graph_record_stream = None
            storage._valid, storage.status_codes, storage._pending_info = diagnostic_state
            # Recording kernel nodes is not a physical launch/replay/accepted step.
            batch._counts.clear()
            batch._counts.update(counts)
            batch._counts["graph_captures"] += len(self.graphs) if self.ready else 0

    def validate_step(self, dt, contacts):
        if self.closed or not self.ready:
            raise RuntimeError("fixed-tree step graph is not ready")
        if contacts is not None:
            raise ValueError("prepared fixed-tree graph does not support contact steps")
        if dt != self.dt:
            raise ValueError("physical substep differs from the captured CUDA graph")

    def replay(self, src):
        self.validate_step(self.dt, None)
        self.graphs[src].replay()
        self.replays += 1
        self.batch._counts["graph_replays"] += 1
        for key, value in self.counter_deltas[src].items():
            self.batch._counts[key] += value

    def describe(self):
        return {
            "backend": "cuda",
            "profile": "ordinary-fixed-tree-full-step-v1",
            "effective_dt_s": self.dt,
            "captured_banks": len(self.execution_ids),
            "execution_ids": self.execution_ids,
            "launch_counts": self.launch_counts,
            "replays": self.replays,
            "closed": self.closed,
            "publication": "existing-per-world-status-and-bank-swap",
            "outside_graph": "control-upload;sync;status-readback;host-publication",
        }

    def close(self):
        if self.closed:
            return
        if self.stream is not None:
            self.stream.synchronize()
        while self.graphs:
            self.graphs[-1].destroy()
            self.graphs.pop()
        if self.stream is not None:
            self.stream.destroy()
            self.stream = None
        self.closed = True
