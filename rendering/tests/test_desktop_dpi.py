"""DPI policy tests use only fake Win32 results: never change runner awareness."""
import ctypes
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


_PATH = Path(__file__).resolve().parents[1] / "examples/_desktop_dpi.py"


def load_module():
    spec = importlib.util.spec_from_file_location("desktop_dpi_policy_test", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dpi = load_module()


class FakeWindows:
    def __init__(self, thread="unaware", process="unaware"):
        self.thread, self.process = thread, process
        self.calls = []
        self.context_results = {}
        self.process_result = self.system_result = None
        self.query_handles = []

    def snapshot(self, hwnd=None):
        self.query_handles.append(hwnd)
        return dict(thread_awareness=self.thread, process_awareness=self.process,
                    system_dpi=120, window_dpi=144 if hwnd is not None else None,
                    window_awareness=self.thread if hwnd is not None else None, errors=[])

    def _result(self, result, awareness):
        if isinstance(result, OSError):
            raise result
        if result is not None and result[0]:
            self.thread = awareness
            self.process = "per_monitor" if awareness == "per_monitor_v2" else awareness
        return result

    def set_context(self, value):
        self.calls.append(("context", value))
        return self._result(self.context_results.get(value),
                            {-4: "per_monitor_v2", -3: "per_monitor"}[value])

    def set_process(self, value):
        self.calls.append(("process", value))
        return self._result(self.process_result, "per_monitor")

    def set_system(self):
        self.calls.append(("system",))
        return self._result(self.system_result, "system")


class DesktopDpiTests(unittest.TestCase):
    def setUp(self):
        self.api = FakeWindows()
        self.platform = patch.object(dpi.sys, "platform", "win32")
        self.loader = patch.object(dpi, "_load_api", return_value=self.api)
        self.tk = patch.dict(dpi.sys.modules, {"tkinter": SimpleNamespace(_default_root=None)})
        for context in (self.platform, self.loader, self.tk):
            context.start()
            self.addCleanup(context.stop)

    def test_import_never_loads_windows_dlls_or_changes_awareness(self):
        with patch.object(ctypes, "WinDLL", create=True) as native_loader:
            load_module()
        native_loader.assert_not_called()

    def test_non_windows_is_noop_without_native_loading(self):
        with patch.object(dpi.sys, "platform", "linux"), patch.object(dpi, "_load_api") as loader:
            result = dpi.prepare_desktop_dpi()
            observed = dpi.desktop_dpi_snapshot()
        loader.assert_not_called()
        self.assertEqual(result["status"], "not_windows")
        self.assertFalse(result["changed"])
        self.assertEqual(result["attempts"], [])
        self.assertIsNone(observed["system_dpi"])
        self.assertIsNone(observed["window_dpi"])

    def test_existing_awareness_is_not_downgraded_or_overridden(self):
        for thread, process in (("per_monitor_v2", "per_monitor"),
                                ("per_monitor", "per_monitor"), ("system", "system"),
                                ("unknown", "aware_unknown"), ("unaware", "per_monitor"),
                                ("unaware_gdi_scaled", "unaware")):
            with self.subTest(thread=thread, process=process):
                self.api.thread, self.api.process = thread, process
                result = dpi.prepare_desktop_dpi()
                self.assertEqual(result["status"], "already_aware")
                self.assertFalse(result["changed"])
                self.assertEqual(self.api.calls, [])
                self.assertEqual(result["after"]["thread_awareness"], thread)

    def test_pmv2_success_and_second_call_preserves_it(self):
        self.api.context_results[-4] = (True, 0)
        result = dpi.prepare_desktop_dpi()
        self.assertEqual(result["status"], "configured")
        self.assertTrue(result["changed"])
        self.assertEqual(result["before"]["thread_awareness"], "unaware")
        self.assertEqual(result["after"]["thread_awareness"], "per_monitor_v2")
        again = dpi.prepare_desktop_dpi()
        self.assertEqual(again["status"], "already_aware")
        self.assertEqual(self.api.calls, [("context", -4)])

    def test_unsupported_pmv2_falls_back_to_pmv1(self):
        self.api.context_results = {-4: (False, 87), -3: (True, 0)}
        result = dpi.prepare_desktop_dpi()
        self.assertEqual(self.api.calls, [("context", -4), ("context", -3)])
        self.assertTrue(result["changed"])
        self.assertEqual(result["after"]["thread_awareness"], "per_monitor")
        self.assertEqual(result["attempts"][0]["error"], 87)

    def test_older_windows_uses_shcore_before_legacy_system(self):
        self.api.process_result = (True, 0)
        result = dpi.prepare_desktop_dpi()
        self.assertEqual(self.api.calls, [("context", -4), ("context", -3), ("process", 2)])
        self.assertEqual(result["after"]["thread_awareness"], "per_monitor")
        self.assertEqual(result["attempts"][-1]["api"], "SetProcessDpiAwareness")

    def test_legacy_system_fallback_is_reported_honestly(self):
        self.api.system_result = (True, 0)
        result = dpi.prepare_desktop_dpi()
        self.assertTrue(result["changed"])
        self.assertEqual(result["after"]["thread_awareness"], "system")
        self.assertEqual(self.api.calls[-1], ("system",))
        self.assertEqual(result["requested"], "per_monitor_v2")

    def test_access_denied_stops_and_retains_the_existing_policy(self):
        self.api.context_results[-4] = (False, 5)
        result = dpi.prepare_desktop_dpi()
        self.assertEqual(self.api.calls, [("context", -4)])
        self.assertEqual(result["status"], "access_denied")
        self.assertFalse(result["changed"])
        self.assertEqual(result["after"]["thread_awareness"], "unaware")
        # The HRESULT variant must stop too, not call SetProcessDPIAware.
        self.api.context_results = {}
        self.api.calls.clear()
        self.api.process_result = (False, 0x80070005)
        result = dpi.prepare_desktop_dpi()
        self.assertEqual(result["status"], "access_denied")
        self.assertNotIn(("system",), self.api.calls)

    def test_unknown_failure_does_not_trigger_a_lower_awareness_retry(self):
        for failure in ((False, 31), OSError("injected native failure")):
            with self.subTest(failure=failure):
                self.api.calls.clear()
                self.api.context_results[-4] = failure
                result = dpi.prepare_desktop_dpi()
                self.assertEqual(result["status"], "failed")
                self.assertFalse(result["changed"])
                self.assertEqual(self.api.calls, [("context", -4)])

    def test_no_available_setter_is_not_reported_as_success(self):
        result = dpi.prepare_desktop_dpi()
        self.assertEqual(result["status"], "unavailable")
        self.assertFalse(result["changed"])
        self.assertEqual(len(result["attempts"]), 4)
        self.assertTrue(all(x["outcome"] == "unavailable" for x in result["attempts"]))

    def test_existing_tk_root_refuses_late_initialization(self):
        with patch.dict(dpi.sys.modules, {"tkinter": SimpleNamespace(_default_root=object())}):
            result = dpi.prepare_desktop_dpi()
        self.assertEqual(result["status"], "too_late")
        self.assertFalse(result["changed"])
        self.assertEqual(self.api.calls, [])

    def test_window_dpi_is_read_only_and_not_assumed_to_be_96(self):
        self.api.thread, self.api.process = "per_monitor_v2", "per_monitor"
        result = dpi.desktop_dpi_snapshot(1234)
        self.assertEqual(result["window_dpi"], 144)
        self.assertEqual(result["system_dpi"], 120)
        self.assertEqual(result["window_awareness"], "per_monitor_v2")
        self.assertEqual(self.api.query_handles, [1234])
        self.assertEqual(self.api.calls, [])
        for hwnd in (False, 0, -1, 1.5, "1234"):
            with self.subTest(hwnd=hwnd), self.assertRaises(ValueError):
                dpi.desktop_dpi_snapshot(hwnd)

    def test_hresult_is_normalized_to_32_bits(self):
        api = object.__new__(dpi._WindowsDpi)
        api._set_process = lambda _: -2147024891  # E_ACCESSDENIED signed HRESULT
        self.assertEqual(api.set_process(2), (False, 0x80070005))


if __name__ == "__main__":
    unittest.main()
