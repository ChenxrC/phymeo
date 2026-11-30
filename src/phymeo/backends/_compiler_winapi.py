"""Minimal documented Windows x64 debugging ABI; no target-process imports."""

import ctypes as C
import os
from ctypes import wintypes as W

if os.name != "nt" or C.sizeof(C.c_void_p) != 8:
    raise RuntimeError("Windows x64 required")


class EXCEPTION_RECORD(C.Structure):
    _fields_ = [
        ("code", W.DWORD),
        ("flags", W.DWORD),
        ("record", C.c_void_p),
        ("address", C.c_void_p),
        ("count", W.DWORD),
        ("info", C.c_ulonglong * 15),
    ]


class EXCEPTION_DEBUG_INFO(C.Structure):
    _fields_ = [("record", EXCEPTION_RECORD), ("first_chance", W.DWORD)]


class CREATE_PROCESS_DEBUG_INFO(C.Structure):
    _fields_ = [
        ("file", W.HANDLE),
        ("process", W.HANDLE),
        ("thread", W.HANDLE),
        ("base", C.c_void_p),
        ("debug_offset", W.DWORD),
        ("debug_size", W.DWORD),
        ("tls", C.c_void_p),
        ("start", C.c_void_p),
        ("image_name", C.c_void_p),
        ("unicode", W.WORD),
    ]


class LOAD_DLL_DEBUG_INFO(C.Structure):
    _fields_ = [
        ("file", W.HANDLE),
        ("base", C.c_void_p),
        ("debug_offset", W.DWORD),
        ("debug_size", W.DWORD),
        ("image_name", C.c_void_p),
        ("unicode", W.WORD),
    ]


class DEBUG_UNION(C.Union):
    _fields_ = [
        ("exception", EXCEPTION_DEBUG_INFO),
        ("create_process", CREATE_PROCESS_DEBUG_INFO),
        ("load_dll", LOAD_DLL_DEBUG_INFO),
        ("exit_code", W.DWORD),
        ("raw", C.c_ubyte * 160),
    ]


class DEBUG_EVENT(C.Structure):
    _fields_ = [("code", W.DWORD), ("pid", W.DWORD), ("tid", W.DWORD), ("u", DEBUG_UNION)]


class EXCEPTION_POINTERS(C.Structure):
    _fields_ = [("record", C.c_void_p), ("context", C.c_void_p)]


class MINIDUMP_EXCEPTION_INFORMATION(C.Structure):
    _pack_ = 4
    _fields_ = [("thread_id", W.DWORD), ("pointers", C.c_void_p), ("client_pointers", W.BOOL)]


K = C.WinDLL("kernel32", use_last_error=True)
D = C.WinDLL(
    os.path.join(os.environ.get("SystemRoot", "C:/Windows"), "System32", "dbghelp.dll"),
    use_last_error=True,
)


def api(lib, name, args, result=W.BOOL):
    f = getattr(lib, name)
    f.argtypes = args
    f.restype = result
    return f


wait_event = api(K, "WaitForDebugEventEx", [C.POINTER(DEBUG_EVENT), W.DWORD])
continue_event = api(K, "ContinueDebugEvent", [W.DWORD, W.DWORD, W.DWORD])
kill_on_exit = api(K, "DebugSetProcessKillOnExit", [W.BOOL])
terminate = api(K, "TerminateProcess", [W.HANDLE, W.UINT])
close = api(K, "CloseHandle", [W.HANDLE])
open_thread = api(K, "OpenThread", [W.DWORD, W.BOOL, W.DWORD], W.HANDLE)
context = api(K, "GetThreadContext", [W.HANDLE, C.c_void_p])
read_memory = api(
    K, "ReadProcessMemory", [W.HANDLE, C.c_void_p, C.c_void_p, C.c_size_t, C.POINTER(C.c_size_t)]
)
process_times = api(
    K,
    "GetProcessTimes",
    [
        W.HANDLE,
        C.POINTER(C.c_ulonglong),
        C.POINTER(C.c_ulonglong),
        C.POINTER(C.c_ulonglong),
        C.POINTER(C.c_ulonglong),
    ],
)
write_dump = api(
    D,
    "MiniDumpWriteDump",
    [
        W.HANDLE,
        W.DWORD,
        W.HANDLE,
        W.DWORD,
        C.POINTER(MINIDUMP_EXCEPTION_INFORMATION),
        C.c_void_p,
        C.c_void_p,
    ],
)


def check(ok):
    if not ok:
        raise C.WinError(C.get_last_error())
    return ok
