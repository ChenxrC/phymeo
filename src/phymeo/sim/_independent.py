"""Keep a confirmed frame per independent world and retry only worlds that declined."""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from threading import RLock
from types import MappingProxyType

from ..core.validation import finite_real
from ._model import _integer
from ._receipt import StepStatus
from .solvers import SolverArticulation


class IndependentWorlds:
    """Own separate HOST solvers and publish receipts in deterministic world order.

    A rejected world can receive revised controls for the same physical interval.
    Unknown progress blocks that world's retry until the whole group is reset.
    The returned mapping preserves each world's original runtime stamp.
    """

    def __init__(self, models, *, adapter="host_robot", workers=1):
        models = tuple(models)
        if not models or any(len(m.world_keys) != 1 for m in models):
            raise ValueError("provide one single-world model per independent world")
        self.worlds = tuple(m.world_keys[0] for m in models)
        if len(set(self.worlds)) != len(models):
            raise ValueError("independent worlds require unique world keys")
        self._models = dict(zip(self.worlds, models))
        self._lock = RLock()
        self._resources = ExitStack()
        workers = _integer(workers, "HOST workers")
        if workers < 1:
            raise ValueError("HOST workers must be positive")
        self._closed = False
        self._receipts = {}
        self._last_attempted = frozenset()
        self._pending = None
        try:
            self._pool = (
                self._resources.enter_context(ThreadPoolExecutor(max_workers=min(workers, len(models))))
                if workers > 1 else None
            )
            self._solvers = {
                k: self._resources.enter_context(SolverArticulation(m, adapter=adapter))
                for k, m in self._models.items()
            }
            self._buffers = {k: (m.state(), m.state()) for k, m in self._models.items()}
            self.controls = MappingProxyType({k: m.control() for k, m in self._models.items()})
        except BaseException:
            self._resources.close()
            raise
        self._needs_reset = False

    def _ready(self):
        if self._closed:
            raise RuntimeError("independent world group is closed")

    def observe(self, world):
        with self._lock:
            self._ready()
            return self._solvers[_integer(world, "world key")].observe()

    @property
    def last_attempted(self):
        """Report which worlds were dispatched in this invocation, including retries."""
        with self._lock:
            return MappingProxyType({key: key in self._last_attempted for key in self.worlds})

    def step(self, *, dt):
        with self._lock:
            self._ready()
            dt = finite_real(dt, "dt")
            if dt <= 0:
                raise ValueError("dt must be positive")
            if self._needs_reset:
                raise RuntimeError("unknown world progress requires group reset")
            if self._pending is None:
                self._pending = dt
                self._receipts = {}
            elif dt != self._pending:
                raise ValueError("retry must finish the outstanding physical interval")
            keys = [k for k in self.worlds
                    if k not in self._receipts or self._receipts[k].status is not StepStatus.ACCEPTED]
            def advance(key):
                return self._solvers[key].step(*self._buffers[key], self.controls[key], dt=dt)
            futures = {}
            attempted = set()
            try:
                if self._pool is not None:
                    for key in keys:
                        futures[key] = self._pool.submit(advance, key)
                        attempted.add(key)
                for key in keys:
                    attempted.add(key)
                    receipt = futures[key].result() if self._pool is not None else advance(key)
                    self._receipts[key] = receipt
                    if receipt.status is StepStatus.ACCEPTED:
                        a, out = self._buffers[key]
                        self._buffers[key] = out, a
                    elif any(receipt.reset_required):
                        self._needs_reset = True
            except BaseException:
                self._needs_reset = True
                # A synchronous return guarantees observe/reset cannot race unfinished steps.
                wait(futures.values())
                raise
            finally:
                self._last_attempted = frozenset(attempted)
            if all(r.status is StepStatus.ACCEPTED for r in self._receipts.values()):
                self._pending = None
            return MappingProxyType(dict(self._receipts))

    def reset(self):
        with self._lock:
            self._ready()
            self._needs_reset = True
            self._buffers = {
                k: (s.reset(), self._models[k].state()) for k, s in self._solvers.items()
            }
            for control in self.controls.values():
                control.clear()
            self._pending = None
            self._receipts = {}
            self._last_attempted = frozenset()
            self._needs_reset = False

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._resources.close()

    def __enter__(self):
        self._ready()
        return self

    def __exit__(self, *_):
        self.close()
