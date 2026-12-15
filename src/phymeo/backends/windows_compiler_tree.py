"""Supervise one newly created Windows compiler tree, never attach by PID.

DEBUG_PROCESS observes descendants. The initial creation debug event stops the
root before user-mode execution. Assign the job before continuing that event;
no additional CREATE_SUSPENDED/ResumeThread suspend count is involved.
The caller supplies a qualified first-chance capture callback (helper <=600s).
"""

from __future__ import annotations

import ctypes as C
import subprocess
import time
import traceback
from pathlib import Path

from . import _compiler_winapi as w
from .nvrtc_isolation import file_identity, publish

CONTINUE = 0x00010002
NOT_HANDLED = 0x80010001
FAULTS = {0xC0000005, 0xC000001D}
AUXILIARY_EXIT = 0xE0560004


class _Limits(C.Structure):
    _fields_ = [
        ("process_time", C.c_int64),
        ("job_time", C.c_int64),
        ("flags", w.W.DWORD),
        ("min_ws", C.c_size_t),
        ("max_ws", C.c_size_t),
        ("active_limit", w.W.DWORD),
        ("affinity", C.c_size_t),
        ("priority", w.W.DWORD),
        ("scheduling", w.W.DWORD),
    ]


class _ExtendedLimits(C.Structure):
    _fields_ = [("basic", _Limits), ("io", C.c_uint64 * 6), ("memory", C.c_size_t * 4)]


class _Accounting(C.Structure):
    _fields_ = [
        ("times", C.c_int64 * 4),
        ("faults", w.W.DWORD),
        ("total", w.W.DWORD),
        ("active", w.W.DWORD),
        ("terminated", w.W.DWORD),
    ]


_create_job = w.api(w.K, "CreateJobObjectW", [C.c_void_p, w.W.LPCWSTR], w.W.HANDLE)
_set_job = w.api(w.K, "SetInformationJobObject", [w.W.HANDLE, C.c_int, C.c_void_p, w.W.DWORD])
_query_job = w.api(
    w.K, "QueryInformationJobObject", [w.W.HANDLE, C.c_int, C.c_void_p, w.W.DWORD, C.c_void_p]
)
_assign_job = w.api(w.K, "AssignProcessToJobObject", [w.W.HANDLE, w.W.HANDLE])
_terminate_job = w.api(w.K, "TerminateJobObject", [w.W.HANDLE, w.W.UINT])
_current = w.api(w.K, "GetCurrentProcess", [], w.W.HANDLE)
_duplicate = w.api(
    w.K,
    "DuplicateHandle",
    [w.W.HANDLE, w.W.HANDLE, w.W.HANDLE, C.POINTER(w.W.HANDLE), w.W.DWORD, w.W.BOOL, w.W.DWORD],
)
_wait = w.api(w.K, "WaitForSingleObject", [w.W.HANDLE, w.W.DWORD], w.W.DWORD)
_exit = w.api(w.K, "GetExitCodeProcess", [w.W.HANDLE, C.POINTER(w.W.DWORD)])
_image = w.api(
    w.K, "QueryFullProcessImageNameW", [w.W.HANDLE, w.W.DWORD, w.W.LPWSTR, C.POINTER(w.W.DWORD)]
)
_path = w.api(
    w.K, "GetFinalPathNameByHandleW", [w.W.HANDLE, w.W.LPWSTR, w.W.DWORD, w.W.DWORD], w.W.DWORD
)


def _creation(handle):
    times = [C.c_ulonglong() for _ in range(4)]
    w.check(w.process_times(handle, *[C.byref(x) for x in times]))
    return times[0].value


def _path_string(buffer):
    value = buffer.value
    return value[4:] if value.startswith("\\\\?\\") else value


def supervise_tree(
    command,
    out,
    *,
    capture,
    env=None,
    cwd=None,
    timeout=120,
    max_processes=32,
    dump_timeout=600,
    suppressed_telemetry=(),
):
    """Require compiler descendants zero, explicitly blocked telemetry accounted, and empty job.

    An ordinary nonzero child is preserved as an unsuccessful compilation. Any
    first AV/illegal instruction, unhandled exception, deadline or protocol error
    terminates the entire contained tree. Root exit alone never ends supervision.
    """
    if not command or timeout <= 0 or not 1 <= max_processes <= 64 or not 0 < dump_timeout <= 600:
        raise ValueError("Invalid bounded compiler supervision")
    policy = list(suppressed_telemetry)
    for item in policy:
        if Path(item["path"]).name.lower() != "vctip.exe" or file_identity(item["path"]) != item:
            raise ValueError("Only explicitly pinned vctip telemetry may be suppressed")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    processes, live, modules, identities = [], {}, [], {}
    job = root = pending = None
    fault = error = stopping = None
    assigned = False
    events = 0

    def active():
        info = _Accounting()
        w.check(_query_job(job, 1, C.byref(info), C.sizeof(info), None))
        return int(info.active), int(info.total)

    def stop():
        nonlocal stopping
        if stopping is None:
            stopping = time.monotonic()
            if assigned:
                w.check(_terminate_job(job, 0xE0560001))
            elif root is not None:
                w.check(w.terminate(root._handle, 0xE0560002))

    def identify(path):
        path = str(Path(path).resolve(strict=True))
        if path not in identities:
            identities[path] = file_identity(path)
        return identities[path]

    def process_event(event, cleanup=False):
        nonlocal fault, error
        status = CONTINUE
        pid = int(event.pid)
        if event.code == 3:
            info = event.u.create_process
            try:
                handle = w.W.HANDLE()
                w.check(
                    _duplicate(_current(), info.process, _current(), C.byref(handle), 0, False, 2)
                )
                entry = dict(
                    pid=pid,
                    created=_creation(handle),
                    handle=handle,
                    exit_code=None,
                    initial_break=False,
                    event_exit=False,
                    creation_event=events,
                )
                if pid in live:
                    w.close(handle)
                    raise RuntimeError("Duplicate live process identity")
                live[pid] = entry
                processes.append(entry)
                buffer = C.create_unicode_buffer(32768)
                size = w.W.DWORD(len(buffer))
                w.check(_image(handle, 0, buffer, C.byref(size)))
                entry["image"] = identify(_path_string(buffer))
                if entry["image"] in policy:
                    if pid == root.pid:
                        raise RuntimeError("Cannot suppress the root compiler")
                    w.check(w.terminate(handle, AUXILIARY_EXIT))
                    entry["suppressed_telemetry"] = True
                    entry["suppressed_at_creation"] = True
                if len(processes) > max_processes:
                    raise RuntimeError("Compiler child creation limit exceeded")
            finally:
                if info.file:
                    w.close(info.file)
        elif event.code == 6:
            info = event.u.load_dll
            item = dict(pid=pid, base=int(info.base or 0))
            try:
                if info.file:
                    buffer = C.create_unicode_buffer(32768)
                    size = _path(info.file, buffer, len(buffer), 0)
                    if not 0 < size < len(buffer):
                        raise C.WinError(C.get_last_error())
                    item["image"] = identify(_path_string(buffer))
                else:
                    item["unresolved"] = "LOAD_DLL event has no file handle"
                modules.append(item)
            finally:
                if info.file:
                    w.close(info.file)
        elif event.code == 5:
            entry = live.pop(pid)
            entry.update(exit_code=int(event.u.exit_code), event_exit=True, exit_event=events)
        elif event.code == 1:
            entry = live[pid]
            code = int(event.u.exception.record.code)
            first = bool(event.u.exception.first_chance)
            if code == 0x80000003 and first and not entry["initial_break"]:
                entry["initial_break"] = True
            elif not cleanup and stopping is None and (code in FAULTS or not first):
                fault = dict(pid=pid, created=entry["created"], code=hex(code), first_chance=first)
                location = out / f"fault_{pid}_{entry['created']}"
                location.mkdir()
                try:
                    fault.update(
                        capture(entry["handle"], event, location, dump_timeout=dump_timeout)
                    )
                    fault["folder"] = str(location)
                except BaseException:
                    error = traceback.format_exc()
                finally:
                    stop()
                status = NOT_HANDLED
            else:
                status = NOT_HANDLED
        return status

    try:
        job = w.check(_create_job(None, None))
        limits = _ExtendedLimits()
        limits.basic.flags = 0x2000 | 0x8  # KILL_ON_JOB_CLOSE, ACTIVE_PROCESS
        limits.basic.active_limit = max_processes
        w.check(_set_job(job, 9, C.byref(limits), C.sizeof(limits)))
        with (out / "stdout.log").open("xb") as stdout, (out / "stderr.log").open("xb") as stderr:
            root = subprocess.Popen(
                list(map(str, command)),
                stdout=stdout,
                stderr=stderr,
                cwd=cwd,
                env=env,
                creationflags=0x1 | subprocess.CREATE_NO_WINDOW,
            )
            w.check(w.kill_on_exit(True))
            w.check(_assign_job(job, root._handle))
            assigned = True
            publish(
                out / "started.json",
                dict(
                    pid=root.pid,
                    created=_creation(root._handle),
                    command=list(map(str, command)),
                    debug_process_tree=True,
                    job_before_resume=True,
                ),
            )
            while True:
                # Job accounting can lag ContinueDebugEvent for the last exit.
                # Recheck it even when no further debug events will arrive.
                if processes and not live and root.poll() is not None and active()[0] == 0:
                    break
                if stopping is None and time.monotonic() - start > timeout:
                    error = "Compiler tree deadline exceeded"
                    stop()
                if stopping is not None and time.monotonic() - stopping > 15:
                    raise RuntimeError("Compiler tree closure deadline exceeded")
                event = w.DEBUG_EVENT()
                if not w.wait_event(C.byref(event), 100):
                    if C.get_last_error() != 121:
                        raise C.WinError(C.get_last_error())
                    continue
                pending = event
                events += 1
                if events > 20000:
                    raise RuntimeError("Compiler debug event limit exceeded")
                status = process_event(event)
                w.check(w.continue_event(event.pid, event.tid, status))
                pending = None
                if processes and not live and active()[0] == 0:
                    break
    except BaseException:
        error = (error or "") + traceback.format_exc()
    finally:
        if root is not None and (live or not processes or root.poll() is None):
            try:
                stop()
                if pending is not None:
                    w.check(
                        w.continue_event(
                            pending.pid, pending.tid, NOT_HANDLED if pending.code == 1 else CONTINUE
                        )
                    )
                    pending = None
                end = time.monotonic() + 15
                while time.monotonic() < end:
                    event = w.DEBUG_EVENT()
                    if w.wait_event(C.byref(event), 100):
                        try:
                            status = process_event(event, cleanup=True)
                        finally:
                            w.check(
                                w.continue_event(
                                    event.pid,
                                    event.tid,
                                    NOT_HANDLED if event.code == 1 else CONTINUE,
                                )
                            )
                    if not live and (not assigned or active()[0] == 0) and root.poll() is not None:
                        break
            except BaseException:
                error = (error or "") + "\nCleanup: " + traceback.format_exc()
        rows = []
        close_deadline = time.monotonic() + 5
        for entry in processes:
            try:
                remaining_ms = max(0, int((close_deadline - time.monotonic()) * 1000))
                closed = _wait(entry["handle"], remaining_ms) == 0
                code = w.W.DWORD()
                w.check(_exit(entry["handle"], C.byref(code)))
                row = {k: v for k, v in entry.items() if k not in {"handle", "initial_break"}}
                row.update(closed=closed, handle_exit=int(code.value))
                rows.append(row)
            finally:
                w.close(entry["handle"])
        job_active = job_total = None
        if job:
            try:
                job_active, job_total = active()
            except BaseException:
                error = (error or "") + traceback.format_exc()
            finally:
                w.close(job)
        root_exit = root.poll() if root is not None else None
        closed = (
            bool(rows) and all(x["closed"] and x["event_exit"] for x in rows) and job_active == 0
        )
        all_zero = closed and all(
            x["exit_code"]
            == x["handle_exit"]
            == (AUXILIARY_EXIT if x.get("suppressed_telemetry") else 0)
            for x in rows
        )
        result = dict(
            schema="phymeo-compiler-tree-v1",
            debug_process_tree=True,
            job_before_resume=assigned,
            root_pid=root.pid if root else None,
            root_exit=root_exit,
            processes=rows,
            modules=modules,
            job_active=job_active,
            job_total=job_total,
            observed_processes=len(rows),
            events=events,
            target_closed=closed,
            fault=fault,
            error=error,
            automatic_retry=False,
            suppressed_telemetry_policy=policy,
            target_success=all_zero
            and root_exit == 0
            and fault is None
            and error is None
            and job_total == len(rows),
            seconds=time.monotonic() - start,
        )
        publish(out / "result.json", result)
    return result
