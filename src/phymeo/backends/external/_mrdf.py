"""MWS Real ports. A private live instance accelerates an immutable frame history."""

import re
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from struct import pack
from threading import RLock
from weakref import WeakKeyDictionary, finalize

from ...core.capabilities import Capabilities
from ...core.validation import finite_real
from ..mrdf_runtime import MRDFRuntime, bridge_path
from . import ExternalResult, FileAdapter
from ._memory import ReplayMemory
from ._metadata import read_manifest, variables


def _precision(path, requested):
    if requested not in (None, "float32", "float64"):
        raise ValueError("MRDF precision must be 'float32' or 'float64'")
    # MWS uses identical export names for two incompatible binary layouts.
    for directory in (path.parent / "include", path.parent.parent / "sdk/include/mws"):
        header = directory / "mws_common_decl.h"
        if header.is_file():
            real = re.search(
                rb"^\s*typedef\s+(float|double)\s+MwsReal\s*;", header.read_bytes(), re.M
            )
            if real is None:
                raise ValueError(f"{header}: unknown MwsReal declaration")
            detected = "float64" if real[1] == b"double" else "float32"
            if requested is not None and requested != detected:
                raise ValueError(f"{path.name}: precision conflicts with {header} ({detected})")
            return detected
    return requested


def native_adapter(resource, precision, solver_method, tolerance):
    path = Path(resource)
    method = "ImplicitEuler" if solver_method is None else solver_method
    if not isinstance(method, str) or not method.isascii() or not method.isidentifier():
        raise ValueError("MRDF solver_method requires an MWS method name")
    tol = 1e-4 if tolerance is None else finite_real(tolerance, "MRDF tolerance")
    if tol <= 0:
        raise ValueError("MRDF tolerance must be positive")
    return _MwsAdapter(
        resource, sha256(path.read_bytes()).hexdigest(), _precision(path, precision), method, tol
    )


def _append(memory, dt, inputs, outputs, trajectory):
    # Detect divergent replays instead of silently continuing from a different state.
    digest = sha256(memory.fingerprint)
    digest.update(pack(f"<{1 + len(inputs)}d", dt, *inputs))
    digest.update(pack(f"<{len(outputs)}d", *outputs))
    return ReplayMemory(digest.digest(), dt, inputs, memory, trajectory)


class _Trajectory:
    """Identity only. Separate first steps can share the exact same initial frame."""

    __slots__ = ("__weakref__",)


class _Session:
    """At most one speculative continuation. No accepted state depends on this cache."""

    def __init__(self):
        self.lock = RLock()
        self.engine = self.cursor = self.release = None

    def close(self):
        with self.lock:
            release, self.release = self.release, None
            self.engine = self.cursor = None
            if release is not None:
                release()


@dataclass(frozen=True)
class _MwsAdapter(FileAdapter):
    resource: str
    digest: str
    precision: str | None
    method: str
    tolerance: float

    capabilities = Capabilities(substepping=True, trial_step=True, rollback=True, reset=True)

    def __post_init__(self):
        # A replaceable execution cache is deliberately absent from the model fingerprint.
        object.__setattr__(self, "_sessions", WeakKeyDictionary())
        object.__setattr__(self, "_lock", RLock())

    @cached_property
    def _references(self):
        refs = {"inputs": {}, "outputs": {}}
        if read_manifest(self.resource, references=refs) is None or not refs["outputs"]:
            raise ValueError(f"{self.resource}: expected an MRDF archive with Real outputs")
        for direction, table in refs.items():
            if len(set(table.values())) != len(table):
                raise ValueError(f"{self.resource}: duplicate {direction} valueReference")
        return refs["inputs"], refs["outputs"]

    def _require_precision(self):
        if self.precision is None:
            raise ValueError(
                f"{self.resource}: unknown MwsReal ABI. Check the export SDK and specify "
                "precision='float32' or precision='float64' on MRDF"
            )
        return self.precision

    def validate(self, resource, descriptor):
        if (
            resource != self.resource
            or sha256(Path(resource).read_bytes()).hexdigest() != self.digest
        ):
            raise ValueError(f"{resource}: MRDF changed after binding")
        inputs, outputs = self._references
        bound = {name for port in descriptor.inputs.values() for name in variables(port)}
        if bound != set(inputs):
            raise ValueError(
                f"{resource}: bind all MRDF inputs. Check {sorted(bound ^ inputs.keys())}"
            )
        for port in descriptor.outputs.values():
            for name in variables(port):
                if name not in outputs:
                    raise ValueError(f"{resource}: missing MRDF output {name!r}")
        bridge_path(self._require_precision())

    def initial_memory(self, resource):
        key = (self.digest, self.precision, self.method, self.tolerance)
        return ReplayMemory(sha256(repr(key).encode("ascii")).digest())

    def _restart(self, session, memory, dt):
        session.close()
        pending = []
        while memory.previous is not None:
            pending.append(memory)
            memory = memory.previous
        if memory != self.initial_memory(self.resource):
            raise ValueError("MRDF history belongs to a different model or solver configuration")
        inputs, outputs = self._references
        session.engine = MRDFRuntime(
            self.resource,
            self.digest,
            tuple(inputs.values()),
            tuple(outputs.values()),
            dt=dt,
            method=self.method,
            tolerance=self.tolerance,
            precision=self._require_precision(),
        )
        session.release = finalize(session, session.engine.close)
        for step, frame in enumerate(reversed(pending), 1):
            y = session.engine.step(frame.inputs)
            if _append(memory, dt, frame.inputs, y, frame._trajectory) != frame:
                raise RuntimeError(f"{self.resource}: MRDF replay diverged at step {step}")
            memory = frame
        session.cursor = memory.fingerprint

    def evaluate(self, resource, inputs, memory, dt):
        if resource != self.resource or not isinstance(memory, ReplayMemory):
            raise ValueError("expected the MRDF resource and its frame history")
        dt = finite_real(dt, "MRDF dt")
        if dt <= 0 or (memory.dt and dt != memory.dt):
            raise ValueError("MRDF requires a positive, fixed dt within one trajectory")
        names, outputs = self._references
        if set(inputs) != set(names):
            raise ValueError(f"{resource}: MRDF input variables do not match the manifest")
        row = tuple(finite_real(inputs[name], name) for name in names)
        # The frozen plan may reuse the initial memory across registrations, worlds
        # and simulations. Allocate only once a particular trajectory actually runs.
        trajectory = memory._trajectory or _Trajectory()
        with self._lock:
            session = self._sessions.get(trajectory)
            if session is None:
                session = self._sessions[trajectory] = _Session()
            session.lock.acquire()
        try:
            if session.cursor != memory.fingerprint:
                self._restart(session, memory, dt)
            values = session.engine.step(row)
            candidate = _append(memory, dt, row, values, trajectory)
            # Retaining the frame here would also retain the weak dictionary key.
            session.cursor = candidate.fingerprint
            return ExternalResult(dict(zip(outputs, values, strict=True)), candidate)
        except BaseException:
            session.close()
            raise
        finally:
            session.lock.release()

    def close(self):
        from contextlib import ExitStack

        with self._lock, ExitStack() as stack:
            for session in list(self._sessions.values()):
                stack.callback(session.close)
