"""Opt-in diagnostic boundaries; stdlib-only and safe to load before engine imports.

This changes timing. Heap checks cover only the default Windows heap, not CUDA,
third-party private heaps, or every native allocation. No automatic retry.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import threading
import time
import weakref
from contextlib import contextmanager
from pathlib import Path


def _bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def summary(value, _depth=0):
    """Never dereference an arbitrary pointer, call repr, or convert a native object."""
    if value is None or type(value) in (bool, int, float, str):
        return value if not isinstance(value, str) else value[:512]
    if type(value) in (tuple, list) and _depth < 3:
        return dict(
            type=type(value).__name__,
            length=len(value),
            items=[summary(x, _depth + 1) for x in value[:8]],
        )
    return dict(type=type(value).__name__, object_id=id(value))


class Journal:
    def __init__(self, path, *, synthetic, max_bytes=64 << 20, max_events=20000):
        if max_bytes < 512 or max_events < 2 or type(synthetic) is not bool:
            raise ValueError("Explicit evidence origin and positive bounded journal required")
        self.stream = Path(path).open("xb", buffering=0)
        self.limit, self.event_limit = max_bytes, max_events
        self.size = self.seq = 0
        self.previous = "0" * 64
        self.failed = False
        try:
            self.write(
                "header", schema="phymeo-native-boundary-v1", synthetic=synthetic, pid=os.getpid()
            )
        except BaseException:
            self.stream.close()
            raise

    def write(self, kind, **data):
        if self.failed or self.stream.closed:
            raise RuntimeError("Journal no longer writable")
        try:
            if {"seq", "previous", "kind", "monotonic_ns", "sha256"}.intersection(data):
                raise ValueError("Payload collides with reserved journal fields")
            row = dict(
                seq=self.seq,
                previous=self.previous,
                kind=kind,
                monotonic_ns=time.monotonic_ns(),
                **data,
            )
            row["sha256"] = hashlib.sha256(_bytes(row)).hexdigest()
            raw = _bytes(row) + b"\n"
            if (
                len(raw) > 65536
                or self.size + len(raw) > self.limit
                or self.seq >= self.event_limit
            ):
                raise RuntimeError("Diagnostic journal limit reached before native call")
            if self.stream.write(raw) != len(raw):
                raise OSError("Incomplete journal write")
            os.fsync(self.stream.fileno())
            self.size += len(raw)
            self.seq += 1
            self.previous = row["sha256"]
        except BaseException:
            self.failed = True
            raise

    def close(self):
        self.stream.close()


class Owners:
    """Weak references do not extend the observed owner's lifetime."""

    def __init__(self):
        self.entries = {}
        self.next_token = 0

    def register(self, owner, *, label, domain, address=None, nbytes=None):
        if (
            type(label) is not str
            or len(label) > 512
            or domain not in ("host", "device", "parameter_storage", "opaque")
        ):
            raise ValueError("Unknown allocation domain")
        if address is not None and (type(address) is not int or address < 0):
            raise ValueError("Address must be an explicit nonnegative integer")
        if nbytes is not None and (type(nbytes) is not int or nbytes < 0):
            raise ValueError("Invalid allocation size")
        token = self.next_token
        if len(self.entries) >= 4096:
            raise RuntimeError("Owner registry cap reached")
        self.entries[token] = dict(
            ref=weakref.ref(owner),
            object_id=id(owner),
            label=label,
            domain=domain,
            address=address,
            nbytes=nbytes,
            released=False,
        )
        self.next_token += 1
        return token

    def released(self, token):
        entry = self.entries[token]
        if entry["released"]:
            raise RuntimeError("Duplicate declared release")
        entry["released"] = True

    def snapshot(self, tokens, *, require_live=False):
        rows = []
        for token in tokens:
            entry = self.entries[token]
            alive = entry["ref"]() is not None
            row = dict(token=token, **{k: v for k, v in entry.items() if k != "ref"}, alive=alive)
            if require_live and (not alive or entry["released"]):
                raise RuntimeError("Owner collected or declared released before call")
            rows.append(row)
        return rows


class DefaultHeapProbe:
    def __init__(self, *, max_checks=512):
        if os.name != "nt" or max_checks < 1:
            raise ValueError("Windows and an explicit probe cap required")
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.get_heap = self.kernel.GetProcessHeap
        self.get_heap.argtypes, self.get_heap.restype = [], ctypes.c_void_p
        self.validate = self.kernel.HeapValidate
        self.validate.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p]
        self.validate.restype = ctypes.c_int
        self.cap, self.used = max_checks, 0

    def __call__(self):
        if self.used >= self.cap:
            raise RuntimeError("Default heap probe cap reached")
        self.used += 1
        handle = self.get_heap()
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        # HeapValidate does NOT set last error. Never inspect unknown private heaps.
        valid = bool(self.validate(handle, 0, None))
        return dict(
            valid=valid, heap=int(handle), scope="windows_default_heap_only", check=self.used
        )


class Observer:
    def __init__(self, journal, probe, *, call_cap=256):
        if call_cap < 1:
            raise ValueError("Positive call cap required")
        self.journal, self.probe = journal, probe
        self.owners = Owners()
        self.cap, self.calls = call_cap, 0
        self.pending = []
        self.failed = False
        self.thread = threading.get_ident()

    def _probe(self, call_id, side):
        self.journal.write("probe_begin", call_id=call_id, side=side)
        result = self.probe()
        self.journal.write("probe_end", call_id=call_id, side=side, result=result)
        if result.get("valid") is not True:
            raise RuntimeError("Heap validation did not pass; native boundary stopped")

    def call(self, name, function, *args, owner_tokens=(), metadata=None, **kwargs):
        if self.failed or threading.get_ident() != self.thread or self.calls >= self.cap:
            raise RuntimeError("Observer failed, foreign thread, or call cap reached")
        call_id = self.calls
        self.calls += 1
        self.journal.write(
            "begin",
            call_id=call_id,
            parent=self.pending[-1] if self.pending else None,
            name=name,
            args=summary(args),
            kwargs={k: summary(v) for k, v in kwargs.items()},
            metadata=metadata or {},
        )
        self.pending.append(call_id)
        try:
            owners = self.owners.snapshot(owner_tokens, require_live=True)
            self.journal.write("owners", call_id=call_id, side="before", owners=owners)
            self._probe(call_id, "before")
            self.journal.write("native_enter", call_id=call_id)
            result = function(*args, **kwargs)
            # Preserve the fact that the native call returned BEFORE probing the heap.
            self.journal.write("native_return", call_id=call_id, result=summary(result))
            self._probe(call_id, "after")
            self.journal.write(
                "owners", call_id=call_id, side="after", owners=self.owners.snapshot(owner_tokens)
            )
            self.journal.write("end", call_id=call_id, outcome="returned")
            self.pending.pop()
            return result
        except BaseException as exc:
            self.failed = True
            if not self.journal.failed:
                self.journal.write("error", call_id=call_id, exception_type=type(exc).__name__)
            raise

    def close(self):
        try:
            if not self.failed and not self.pending and not self.journal.failed:
                self.journal.write("closed", calls=self.calls)
        finally:
            self.journal.close()


def replay(path):
    """Recover exact last durable boundary; incomplete tails are never repaired."""
    raw = Path(path).read_bytes()
    if not raw.endswith(b"\n"):
        raise ValueError("Torn diagnostic journal")
    rows, stack, previous, next_call = [], [], "0" * 64, 0
    for i, line in enumerate(raw.splitlines()):
        row = json.loads(line)
        digest = row.pop("sha256")
        if (
            row["seq"] != i
            or row["previous"] != previous
            or hashlib.sha256(_bytes(row)).hexdigest() != digest
        ):
            raise ValueError("Journal sequence or digest mismatch")
        if row["kind"] == "header" and (
            i != 0
            or row.get("schema") != "phymeo-native-boundary-v1"
            or type(row.get("synthetic")) is not bool
        ):
            raise ValueError("Invalid evidence header")
        if row["kind"] == "begin":
            if row["call_id"] != next_call:
                raise ValueError("Invalid call sequence")
            next_call += 1
            if row["parent"] != (stack[-1] if stack else None):
                raise ValueError("Invalid boundary nesting")
            stack.append(row["call_id"])
        elif row["kind"] == "end":
            if not stack or stack.pop() != row["call_id"]:
                raise ValueError("Invalid boundary end")
        elif "call_id" in row and (not stack or row["call_id"] != stack[-1]):
            raise ValueError("Evidence belongs to a different boundary")
        if row["kind"] == "closed" and (stack or row["calls"] != next_call):
            raise ValueError("Invalid completed call count")
        if rows and rows[-1]["kind"] == "closed":
            raise ValueError("Evidence after close")
        row["sha256"] = digest
        rows.append(row)
        previous = digest
    if not rows or rows[0]["kind"] != "header" or (rows[-1]["kind"] == "closed" and stack):
        raise ValueError("Invalid journal framing")
    return dict(rows=rows, pending=stack, closed=rows[-1]["kind"] == "closed")


_HOOK_LOCK = threading.Lock()


@contextmanager
def observe_calls(target, names, observer, *, prefix):
    """Explicit diagnostic hook; no importing CUDA, changing inputs or adding sync."""
    if not _HOOK_LOCK.acquire(blocking=False):
        raise RuntimeError("Diagnostic hooks already installed")
    originals, wrappers = {}, {}
    try:
        if len(set(names)) != len(names):
            raise ValueError("Duplicate hook")
        originals = {name: getattr(target, name) for name in names}
        if not all(callable(fn) for fn in originals.values()):
            raise ValueError("Hook target must be callable")
        for name, fn in originals.items():

            def wrapped(*args, _name=name, _fn=fn, **kwargs):
                # Capture original kwargs in the closure, including names reserved by
                # Observer.call. The driver receives the exact original objects.
                return observer.call(
                    prefix + "." + _name,
                    lambda: _fn(*args, **kwargs),
                    metadata=dict(
                        args=summary(args), kwargs={k: summary(v) for k, v in kwargs.items()}
                    ),
                )

            wrappers[name] = wrapped
            setattr(target, name, wrapped)
        yield
    finally:
        changed = False
        try:
            for name, wrapper in wrappers.items():
                if getattr(target, name, None) is wrapper:
                    setattr(target, name, originals[name])
                else:
                    changed = True
        finally:
            _HOOK_LOCK.release()
        if changed:
            raise RuntimeError("Hook ownership changed; foreign value was not overwritten")
