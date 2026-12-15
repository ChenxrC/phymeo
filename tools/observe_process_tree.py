"""Add durable event/membership evidence to the unchanged qualified tree supervisor.

Pass a pinned, stdlib-only loaded windows_compiler_tree module and capture callback.
This wrapper must run in its own diagnostic supervisor process. Never attach by PID.
"""

from __future__ import annotations

import ctypes as C
import json
import os
import threading
import time
from pathlib import Path

_LOCK = threading.Lock()


def member_identity(pid, created, read_image, observed):
    """Reuse only an exact CREATE-event identity after an exit-time query race."""
    item = dict(pid=pid, created=created)
    try:
        item.update(image=read_image(), image_source="handle_query")
    except OSError as exc:
        prior = observed.get((pid, created))
        item.update(
            image=prior["image"] if prior else None,
            image_source="matching_create_event" if prior else "unresolved",
            image_read_error=getattr(exc, "winerror", None) or exc.errno,
        )
    return item


def account(job_total, identities):
    if job_total is not None and (type(job_total) is not int or job_total < 0):
        raise ValueError("Invalid cumulative Job count")
    known = len(set(identities))
    return dict(
        job_total=job_total,
        identified=known,
        unknown_count=None if job_total is None else max(0, job_total - known),
        inconsistent=job_total is not None and job_total < known,
        complete=job_total == known,
    )


def valid_bounds(timeout, ceiling, processes, memory):
    return (
        type(timeout) in (int, float)
        and type(ceiling) is int
        and 0 < timeout <= ceiling <= 600
        and type(processes) is int
        and 1 <= processes <= 32
        and type(memory) is int
        and 0 < memory <= 2 << 30
    )


def supervise_observed(
    tree,
    command,
    out,
    *,
    capture,
    env=None,
    cwd=None,
    timeout=30,
    max_processes=4,
    memory_limit=2 << 30,
    timeout_ceiling=180,
):
    if not valid_bounds(timeout, timeout_ceiling, max_processes, memory_limit):
        raise ValueError("Bounded diagnostic tree required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    w = tree.w
    original_wait, original_query, original_set = w.wait_event, tree._query_job, tree._set_job
    stream = (out / "events.jsonl").open("xb", buffering=0)
    if not _LOCK.acquire(blocking=False):
        stream.close()
        raise RuntimeError("Diagnostic supervision already active")
    sequence = size = 0
    last_accounting = None
    members = {}
    observed = {}
    try:
        open_process = w.api(w.K, "OpenProcess", [w.W.DWORD, w.W.BOOL, w.W.DWORD], w.W.HANDLE)
    except BaseException:
        stream.close()
        _LOCK.release()
        raise

    def record(kind, **values):
        nonlocal sequence, size
        row = dict(seq=sequence, monotonic_ns=time.monotonic_ns(), kind=kind, **values)
        raw = (json.dumps(row, sort_keys=True) + "\n").encode()
        if sequence >= 20000 or size + len(raw) > 64 << 20:
            raise RuntimeError("Diagnostic process event cap reached")
        if stream.write(raw) != len(raw):
            raise OSError("Short process event write")
        os.fsync(stream.fileno())
        size += len(raw)
        sequence += 1

    def image_path(handle):
        b = C.create_unicode_buffer(32768)
        n = w.W.DWORD(len(b))
        w.check(tree._image(handle, 0, b, C.byref(n)))
        return b.value

    def identity(handle, pid):
        return dict(pid=int(pid), created=tree._creation(handle), image=image_path(handle))

    def membership(job):
        # Query a bounded process-ID list; unknown/transient identities stay explicit.
        buf = C.create_string_buffer(8 + 64 * C.sizeof(C.c_size_t))
        if not original_query(job, 3, buf, len(buf), None):
            return dict(error=C.get_last_error())
        assigned, count = C.c_ulong.from_buffer(buf, 0).value, C.c_ulong.from_buffer(buf, 4).value
        if count > max_processes or assigned > max_processes:
            raise RuntimeError("Unexpected job membership capacity")
        ids = (C.c_size_t * count).from_buffer(buf, 8)
        rows = []
        for pid in ids:
            handle = open_process(0x100000 | 0x1000, False, pid)
            if not handle:
                rows.append(dict(pid=int(pid), unresolved_error=C.get_last_error()))
                continue
            try:
                try:
                    created = tree._creation(handle)
                except OSError as exc:
                    rows.append(
                        dict(
                            pid=int(pid),
                            unresolved_error=getattr(exc, "winerror", None) or exc.errno,
                        )
                    )
                    continue
                item = member_identity(int(pid), created, lambda: image_path(handle), observed)
                key = (item["pid"], item["created"])
                rows.append(item)
                if key not in members:
                    members[key] = dict(**item, handle=handle)
                    handle = None  # Keep our read-only handle until final closure check.
            finally:
                if handle:
                    w.close(handle)
        return dict(assigned=assigned, ids=list(ids), identities=rows)

    def queried(job, kind, output, length, returned):
        nonlocal last_accounting
        ok = original_query(job, kind, output, length, returned)
        error = C.get_last_error()
        if ok and kind == 1:
            a = C.cast(output, C.POINTER(tree._Accounting)).contents
            pair = (int(a.active), int(a.total), int(a.terminated))
            if pair != last_accounting:
                record(
                    "job_accounting",
                    active=pair[0],
                    total=pair[1],
                    terminated=pair[2],
                    membership=membership(job),
                )
                last_accounting = pair
        C.set_last_error(error)
        return ok

    def limited(job, kind, output, length):
        if kind != 9:
            raise RuntimeError("Unexpected Job configuration")
        limits = tree._ExtendedLimits.from_buffer_copy(C.string_at(output, length))
        limits.basic.flags |= 0x100
        limits.memory[0] = memory_limit
        ok = original_set(job, kind, C.byref(limits), C.sizeof(limits))
        error = C.get_last_error()
        if ok:
            readback = tree._ExtendedLimits()
            w.check(original_query(job, 9, C.byref(readback), C.sizeof(readback), None))
            if readback.memory[0] != memory_limit or readback.basic.active_limit != max_processes:
                raise RuntimeError("Diagnostic Job limits changed")
            record(
                "limits",
                flags=int(readback.basic.flags),
                memory_limit=int(readback.memory[0]),
                active_limit=int(readback.basic.active_limit),
            )
        C.set_last_error(error)
        return ok

    def waited(ptr, milliseconds):
        ok = original_wait(ptr, milliseconds)
        error = C.get_last_error()
        if ok:
            e = C.cast(ptr, C.POINTER(w.DEBUG_EVENT)).contents
            if e.code == 3:
                item = identity(e.u.create_process.process, e.pid)
                observed[(item["pid"], item["created"])] = item
                record("create", **item)
            elif e.code == 5:
                record("exit", pid=int(e.pid), exit_code=int(e.u.exit_code))
            elif e.code == 1:
                record(
                    "exception",
                    pid=int(e.pid),
                    tid=int(e.tid),
                    code=hex(e.u.exception.record.code),
                    first_chance=bool(e.u.exception.first_chance),
                )
        C.set_last_error(error)
        return ok

    try:
        w.wait_event, tree._query_job, tree._set_job = waited, queried, limited
        result = tree.supervise_tree(
            command,
            out / "tree",
            capture=capture,
            env=env,
            cwd=cwd,
            timeout=timeout,
            max_processes=max_processes,
            dump_timeout=600,
        )
        extra = []
        deadline = time.monotonic() + 5
        for item in members.values():
            handle = item["handle"]
            code = w.W.DWORD()
            closed = tree._wait(handle, max(0, int((deadline - time.monotonic()) * 1000))) == 0
            w.check(tree._exit(handle, C.byref(code)))
            extra.append(
                dict(
                    **{k: v for k, v in item.items() if k != "handle"},
                    closed=closed,
                    exit_code=int(code.value),
                )
            )
        known = {(p["pid"], p["created"]) for p in result["processes"]}
        known.update((p["pid"], p["created"]) for p in extra)
        counts = account(result["job_total"], known)
        images_resolved = all(
            p["image"] is not None or (p["pid"], p["created"]) in observed for p in extra
        )
        report = dict(
            tree_result=result,
            membership_identities=extra,
            accounting=counts,
            membership_images_resolved=images_resolved,
            closure_confirmed=result["target_closed"] and all(p["closed"] for p in extra),
            observation_complete=counts["complete"]
            and result["error"] is None
            and result["target_closed"]
            and images_resolved
            and all(p["closed"] for p in extra),
            automatic_retry=False,
            compiler_qualification_unchanged=True,
        )
        # Do not turn a previously rejected compiler result into compiler success.
        with (out / "observation.json").open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2)
        record("finished", accounting=counts, closure_confirmed=report["closure_confirmed"])
        return report
    finally:
        w.wait_event, tree._query_job, tree._set_job = original_wait, original_query, original_set
        for item in members.values():
            w.close(item["handle"])
        stream.close()
        _LOCK.release()
