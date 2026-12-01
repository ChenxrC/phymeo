"""Explicit GPU forward observations at the current committed state.

Owns output buffers, not aliases of the solver scratch workspace. Refresh uses
the existing native forward computation and never integrates or commits state.
No CPU observation path is hidden behind this interface.
"""

from types import MappingProxyType

FIELDS = frozenset({"xpos", "xquat", "xmat", "xipos", "ximat", "xanchor", "xaxis",
                    "geom_xpos", "geom_xmat", "site_xpos", "site_xmat", "subtree_com",
                    "cdof", "cvel", "qM", "qfrc_bias", "qfrc_passive", "sensordata",
                    "contact_geom", "contact_worldid", "nacon"})


def _field(data, name):
    if name.startswith("contact_"):
        return getattr(data.contact, name.removeprefix("contact_"))
    return getattr(data, name)


class MuJoCoTyxObservations:
    def __init__(self, execution, fields):
        if not fields or len(set(fields)) != len(fields) or set(fields) - FIELDS:
            raise ValueError(f"select distinct supported observation fields: {sorted(FIELDS)}")
        self._execution = execution
        self._closed = False
        self.graph = None
        tx = execution.tx
        with execution._scope():
            self.status = tx.zeros((4,), dtype=tx.i32, device=execution.solver._device)
            self.counts = tx.zeros((4,), dtype=tx.i64, device=execution.solver._device)
            self._arrays = MappingProxyType({name: tx.zeros_like(_field(execution.solver._data, name))
                                            for name in fields})
            self._sources = {name: execution._flat(_field(execution.solver._data, name)) for name in fields}
            self._targets = {name: execution._flat(array) for name, array in self._arrays.items()}
            self._record()
            execution.stream.synchronize()
            self.counts.zero_()
            self.graph = tx.Graph(stream=execution.stream, mode="cuda_stream")
            try:
                with self.graph:
                    self._record()
            except BaseException:
                self.graph.destroy()
                raise

    def _record(self):
        execution = self._execution
        execution._prepare(self.status)
        execution.solver._mjw.forward(execution.solver._device_model, execution.solver._data)
        data = execution.solver._data
        execution._kernels.check_capacity(data.nacon, data.nefc, execution.solver._contact_rejection_count, execution.solver._constraint_rejection_count,
                                         self.status, mode="cuda")
        for name, source in self._sources.items():
            # Integer contact IDs are bitwise copied; -1 is not a floating NaN.
            if source.size and name not in {"contact_geom", "contact_worldid", "nacon"}:
                execution._kernels.check_finite(source, self.status, 4, mode="cuda")
        for name, source in self._sources.items():
            if source.size:
                execution._kernels.commit_float(source, self._targets[name], self.status, mode="cuda")
        execution._kernels.count_outcome(self.status, self.counts, mode="cuda")

    @property
    def stream(self):
        return self._execution.stream

    def __getattr__(self, name):
        self._execution._ensure_open()
        if self._closed:
            raise RuntimeError("device observation frame is closed")
        try:
            return self._arrays[name]
        except KeyError:
            raise AttributeError(name) from None

    def refresh(self):
        """Submit a forward refresh. GPU status[0]==0 marks valid output.

        Buffers retain their previous values on invalid input/output. The status
        is separate from transaction reports; refresh never overwrites a report.
        Call after changing live state, reset, or controls. Outputs are live buffers.
        """
        self._execution._ensure_open()
        if self._closed:
            raise RuntimeError("device observation frame is closed")
        with self._execution._scope():
            self.graph.replay()
        return self

    def close(self):
        if not self._closed:
            self.stream.synchronize()
            if self.graph is not None:
                self.graph.destroy()
            self._closed = True
