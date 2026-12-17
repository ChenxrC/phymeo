"""Shared execution lifecycle for model-bound solvers."""

from numbers import Integral


class BatchRejected(ValueError):
    """A known refusal. No state or elapsed time from this batch was published."""


class BatchExecution:
    """Queue physical substeps and acknowledge them at the consumer's publication boundary."""

    @property
    def has_pending(self):
        return self.pending_execution is not None

    def enqueue_steps(self, steps, *, execution_mode="direct"):
        with self._lock:
            if isinstance(steps, bool) or not isinstance(steps, Integral) or steps <= 0:
                raise ValueError("steps must be a positive integer")
            if execution_mode not in self.execution_modes:
                raise ValueError(f"Unsupported batch execution mode: {execution_mode}")
            ticket = self.pending_execution
            if ticket is None:
                ticket = self.begin_execution()
            self.enqueue_step(ticket, steps=steps, execution_mode=execution_mode)

    def commit_execution(self, ticket):
        with self._lock:
            self.complete_execution(ticket)
            self.accept_execution(ticket)

    contract_version = 1
    solver_name = "phycore"

    def read_field(self, field):
        """Copy one accepted field in model order without publishing a pending batch."""
        raise NotImplementedError

    def reset(self, mask=None):
        """Restore initial state for all worlds or selected world slots."""
        raise NotImplementedError

    @classmethod
    def capabilities_for(cls, device, *, solver=None):
        """Preflight version-one contracts without opening the device or loading payloads."""
        # Unqualified calls on the original public entry point retain the
        # PhyCore default. A concrete batch defaults to its own solver.
        if solver is None:
            solver = cls.solver_name
        if solver in ("xpbd", "vbd"):
            if device not in ("cpu", "cuda", "cuda:0"):
                raise ValueError("particle solver requires cpu or cuda:0")
            from ..sim._particle_batch import ParticleBatch as implementation
        elif solver != "phycore":
            raise ValueError(f"no batch contract for {solver!r}")
        elif device == "cpu":
            from .phycore_cpu_runtime import PhyCoreCpuRuntime as implementation
        elif str(device).split(":")[0] == "cuda":
            from .phycore_runtime import PhyCoreRuntime as implementation
        else:
            raise ValueError("Expected a CPU or CUDA device.")
        return frozenset(name.removesuffix("_contract_version") for name in dir(implementation)
                         if name.endswith("_contract_version") and getattr(implementation, name) == 1)

    @property
    def execution_modes(self):
        return ("direct", "cuda_graph") if getattr(self, "step_graph_contract_version", 0) == 1 else ("direct",)

    def synchronize(self):
        """Publish a pending batch, returning False when there is nothing to publish."""
        with self._lock:
            ticket = self.pending_execution
            if ticket is None:
                return False
            self.commit_execution(ticket)
            return True

    def discard_pending(self):
        """Drop the candidate without replacing the accepted state."""
        with self._lock:
            ticket = self.pending_execution
            if ticket is None:
                return False
            self.discard_execution(ticket)
            return True
