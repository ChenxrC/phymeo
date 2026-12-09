"""Opt-in DPI setup for a standalone Windows Tk executable, never an import hook.

Call prepare_desktop_dpi() explicitly from the ordinary script CLI, before
creating Tk or any other UI. Embedding hosts must retain their own DPI policy:
never call this helper from a reusable show_window(), widget, or library import.
No thread override, Tk scaling change, geometry multiplication, or SDK package
is used. A process manifest remains preferable for a packaged executable.

Win32 API contracts:
https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-setprocessdpiawarenesscontext
https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-getdpiforwindow
"""
import ctypes
from ctypes import wintypes
from numbers import Integral
import sys


_CONTEXTS = ((-4, "per_monitor_v2"), (-3, "per_monitor"), (-2, "system"),
             (-5, "unaware_gdi_scaled"), (-1, "unaware"))
_AWARENESS = {0: "unaware", 1: "system", 2: "per_monitor"}
_PRESERVE = {"system", "per_monitor", "per_monitor_v2", "unaware_gdi_scaled"}


def _blank():
    return dict(thread_awareness="unknown", process_awareness="unknown",
                system_dpi=None, window_dpi=None, window_awareness=None, errors=[])


def _bind(library, name, args, result):
    function = getattr(library, name, None) if library is not None else None
    if function is not None:
        function.argtypes, function.restype = args, result
    return function


class _WindowsDpi:
    """ctypes signatures are explicit, including pointer-sized pseudo handles."""
    def __init__(self):
        self.errors = []
        libraries = {}
        for name in ("user32", "shcore"):
            try:
                libraries[name] = ctypes.WinDLL(name, use_last_error=True)
            except OSError as error:
                libraries[name] = None
                self.errors.append(f"{name}: {error}")
        user, shcore = libraries["user32"], libraries["shcore"]
        handle, integer = ctypes.c_void_p, ctypes.c_int
        self._thread = _bind(user, "GetThreadDpiAwarenessContext", [], handle)
        self._window = _bind(user, "GetWindowDpiAwarenessContext", [handle], handle)
        self._equal = _bind(user, "AreDpiAwarenessContextsEqual", [handle, handle], wintypes.BOOL)
        self._awareness = _bind(user, "GetAwarenessFromDpiAwarenessContext", [handle], integer)
        self._process = _bind(shcore, "GetProcessDpiAwareness",
                              [handle, ctypes.POINTER(integer)], ctypes.c_int32)
        self._legacy_aware = _bind(user, "IsProcessDPIAware", [], wintypes.BOOL)
        self._system_dpi = _bind(user, "GetDpiForSystem", [], wintypes.UINT)
        self._window_dpi = _bind(user, "GetDpiForWindow", [handle], wintypes.UINT)
        self._set_context = _bind(user, "SetProcessDpiAwarenessContext", [handle], wintypes.BOOL)
        self._set_process = _bind(shcore, "SetProcessDpiAwareness", [integer], ctypes.c_int32)
        self._set_system = _bind(user, "SetProcessDPIAware", [], wintypes.BOOL)

    def _name(self, context):
        if not context:
            return "unknown"
        if self._equal is not None:
            for value, name in _CONTEXTS:
                if self._equal(context, ctypes.c_void_p(value)):
                    return name
        if self._awareness is not None:
            return _AWARENESS.get(int(self._awareness(context)), "unknown")
        return "unknown"

    def snapshot(self, hwnd=None):
        result = _blank()
        result["errors"] = list(self.errors)
        if self._thread is not None:
            result["thread_awareness"] = self._name(self._thread())
        if self._process is not None:
            value = ctypes.c_int(-1)
            error = int(self._process(None, ctypes.byref(value))) & 0xffffffff
            if error == 0:
                result["process_awareness"] = _AWARENESS.get(value.value, "unknown")
            else:
                result["errors"].append(f"GetProcessDpiAwareness: 0x{error:08x}")
        if result["process_awareness"] == "unknown" and self._legacy_aware is not None:
            # This legacy Boolean cannot distinguish system from per-monitor.
            result["process_awareness"] = "aware_unknown" if self._legacy_aware() else "unaware"
        if self._system_dpi is not None:
            result["system_dpi"] = int(self._system_dpi()) or None
        if hwnd is not None:
            if self._window is not None:
                result["window_awareness"] = self._name(self._window(hwnd))
            if self._window_dpi is not None:
                result["window_dpi"] = int(self._window_dpi(hwnd)) or None
                if result["window_dpi"] is None:
                    result["errors"].append("GetDpiForWindow returned 0 (invalid window)")
            else:
                result["errors"].append("GetDpiForWindow unavailable")
        return result

    @staticmethod
    def _bool_call(function, *args):
        if function is None:
            return None
        ctypes.set_last_error(0)
        success = bool(function(*args))
        return success, 0 if success else ctypes.get_last_error()

    def set_context(self, value):
        return self._bool_call(self._set_context, ctypes.c_void_p(value))

    def set_process(self, value):
        if self._set_process is None:
            return None
        error = int(self._set_process(value)) & 0xffffffff
        return error == 0, error

    def set_system(self):
        return self._bool_call(self._set_system)


def _load_api():
    return _WindowsDpi()


def _snapshot(api, hwnd=None):
    try:
        return {"platform": sys.platform, **api.snapshot(hwnd)}
    except OSError as error:
        result = _blank()
        result["errors"].append(f"DPI query failed: {error}")
        return {"platform": sys.platform, **result}


def desktop_dpi_snapshot(hwnd=None):
    """Read effective awareness/DPI, without changing the process or thread.

    After Tk has created a window, pass root.winfo_id(). GetDpiForWindow reports
    that window's effective DPI: 96 for unaware windows, system DPI for system-
    aware windows, or current monitor DPI for per-monitor windows. It is not a
    physical panel PPI measurement and must not be used for extra image scaling.
    Unavailable queries return None/unknown and diagnostic errors, never 96 by
    guess. hwnd, when given, must be a positive integer native window handle.
    """
    if hwnd is not None:
        if isinstance(hwnd, bool) or not isinstance(hwnd, Integral) or hwnd <= 0:
            raise ValueError("hwnd must be a positive integer window handle")
        hwnd = int(hwnd)
    if sys.platform != "win32":
        return {"platform": sys.platform, **_blank()}
    return _snapshot(_load_api(), hwnd)


def prepare_desktop_dpi():
    """Opt in once, before standalone UI creation; return JSON-ready diagnostics.

    Preserves an existing aware context, including system awareness. PMv2 is
    preferred for an unconfigured process, with PMv1 and legacy system fallback
    only for unavailable/unsupported APIs. ACCESS_DENIED ends the attempt: an
    existing manifest/owner policy must not be overridden by a thread change.
    Status is not_windows/already_aware/too_late/configured/access_denied/failed/
    unavailable. changed=True means a setter succeeded; inspect after for the
    actual queried state. No result is cached or used to rescale Tk pixels.
    """
    result = dict(platform=sys.platform, requested="per_monitor_v2", changed=False,
                  status="not_windows", before=None, after=None, attempts=[])
    if sys.platform != "win32":
        return result
    api = _load_api()
    before = _snapshot(api)
    result["before"] = result["after"] = before
    # A useful late-call guard, not a claim to detect every embedding framework.
    if getattr(sys.modules.get("tkinter"), "_default_root", None) is not None:
        result["status"] = "too_late"
        return result
    if (before["thread_awareness"] in _PRESERVE or
            before["process_awareness"] in _PRESERVE | {"aware_unknown"}):
        result["status"] = "already_aware"
        return result
    attempts = (
        ("SetProcessDpiAwarenessContext", "per_monitor_v2", lambda: api.set_context(-4),
         {87, 120, 127}, {5}),
        ("SetProcessDpiAwarenessContext", "per_monitor", lambda: api.set_context(-3),
         {87, 120, 127}, {5}),
        ("SetProcessDpiAwareness", "per_monitor", lambda: api.set_process(2),
         {0x80070057, 0x80004001}, {0x80070005}),
        ("SetProcessDPIAware", "system", api.set_system, set(), {5}),
    )
    for name, awareness, call, unsupported, denied in attempts:
        try:
            outcome = call()
        except OSError as error:
            result["attempts"].append(dict(api=name, awareness=awareness, outcome="failed",
                                            error=str(error)))
            result["status"] = "failed"
            break
        if outcome is None:
            result["attempts"].append(dict(api=name, awareness=awareness, outcome="unavailable",
                                            error=None))
            continue
        success, error = outcome
        result["attempts"].append(dict(api=name, awareness=awareness,
                                        outcome="configured" if success else "failed", error=error))
        if success:
            result["changed"], result["status"] = True, "configured"
            break
        if error in denied:
            result["status"] = "access_denied"
            break
        if error not in unsupported:
            result["status"] = "failed"
            break
    else:
        result["status"] = "unavailable"
    result["after"] = _snapshot(api)
    return result
