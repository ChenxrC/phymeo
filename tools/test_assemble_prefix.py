"""New prefix sequence/exit tests. No engine, NumPy or CUDA imports."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import assemble_prefix as p
import native_observer as n


def digest(value):
    return hashlib.sha256(value).hexdigest()


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ["TEMP"])
        self.root = Path(self.temp.name)
        self.obs = n.Observer(
            n.Journal(self.root / "events.jsonl", synthetic=True),
            lambda: {"valid": True},
            call_cap=128,
        )
        names = ["initialize", "center", "residuals", "evaluate", "assemble"]
        self.stages = [
            dict(
                name=x,
                source_sha256=digest(x.encode()),
                request={"stage": x},
                folder=str(self.root / x),
                cubin_sha256=digest((x + "cubin").encode()),
            )
            for x in names
        ]
        self.calls = []

        def load(folder, request):
            self.calls.append(("load", request["stage"]))
            return (request["stage"] + "cubin").encode()

        self.reader = types.SimpleNamespace(
            identity={"files": ["toolchain"]},
            adapter=["adapter"],
            config={},
            _request=lambda source, arch, options: {"stage": source},
            _load=load,
        )
        self.prefix = p.ArtifactPrefix(
            self.obs,
            self.stages,
            self.reader,
            lambda identity: self.calls.append(("identity", identity)),
            lambda: {},
            lambda index: True,
        )

    def tearDown(self):
        self.obs.close()
        self.temp.cleanup()

    def run_stages(self):
        for name in ["initialize", "center", "residuals", "evaluate", "assemble"]:
            self.prefix.compile(name, "sm_120", ["--gpu-architecture=sm_120"])

    def test_exact_prefix_stops_after_original_identity(self):
        with self.assertRaises(p.BoundaryStop):
            self.run_stages()
        self.assertTrue(self.prefix.reached)
        self.assertEqual(self.prefix.index, 4)
        self.assertEqual(len([x for x in self.calls if x[0] == "load"]), 4)
        self.assertEqual(len([x for x in self.calls if x[0] == "identity"]), 9)

    def test_wrong_source_is_pre_entry_rejected(self):
        with self.assertRaises(ValueError):
            self.prefix.compile("wrong", "sm_120", ["--gpu-architecture=sm_120"])
        self.assertEqual(self.calls, [])

    def test_wrong_architecture_rejected(self):
        with self.assertRaises(ValueError):
            self.prefix.compile("initialize", "sm_90", ["--gpu-architecture=sm_90"])
        self.assertEqual(self.calls, [])

    def test_incomplete_prior_launch_blocks_identity(self):
        self.prefix.ready = lambda index: False
        with self.assertRaises(RuntimeError):
            self.prefix.compile("initialize", "sm_120", ["--gpu-architecture=sm_120"])
        self.assertEqual(self.calls, [])

    def test_changed_config_rejected(self):
        self.prefix.read_config = lambda: {"changed": True}
        with self.assertRaises(RuntimeError):
            self.prefix.compile("initialize", "sm_120", ["--gpu-architecture=sm_120"])
        self.assertFalse(any(x[0] == "load" for x in self.calls))

    def test_changed_cubin_rejected(self):
        self.reader._load = lambda *args: b"bad"
        with self.assertRaises(RuntimeError):
            self.prefix.compile("initialize", "sm_120", ["--gpu-architecture=sm_120"])
        self.assertEqual(self.prefix.index, 0)

    def test_wrapped_stop_keeps_observer_healthy(self):
        def operation():
            try:
                self.run_stages()
            except p.BoundaryStop as exc:
                raise ValueError("cache wrapper") from exc

        self.assertEqual(
            p.solve_to_boundary(self.obs, operation, self.prefix), "assemble_identity_complete"
        )
        self.assertFalse(self.obs.failed)
        self.assertEqual(self.obs.pending, [])
        self.assertEqual(self.obs.call("cleanup", lambda: 123), 123)

    def test_unrelated_same_message_exception_not_success(self):
        self.prefix.reached = True
        self.prefix.index = 4

        def operation():
            raise p.BoundaryStop(str(self.prefix.stop))

        with self.assertRaises(p.BoundaryStop):
            p.solve_to_boundary(self.obs, operation, self.prefix)
        self.assertTrue(self.obs.failed)

    def test_unexpected_complete_solve_is_failure(self):
        with self.assertRaises(RuntimeError):
            p.solve_to_boundary(self.obs, lambda: None, self.prefix)
        self.assertTrue(self.obs.failed)

    def budget(self):
        return p.FourLaunchBudget(self.obs, self.stages)

    def test_modules_and_actual_parameter_sequence(self):
        budget = self.budget()
        for i, stage in enumerate(self.stages[:4]):
            self.assertTrue(budget.ready(i))
            module, function = 100 + i, 200 + i
            budget.factory("cuModuleLoadData")(lambda *args: (0, module))(
                (stage["name"] + "cubin").encode()
            )
            budget.factory("cuModuleGetFunction")(lambda *args: (0, function))(
                module, ("tyx_" + stage["name"]).encode()
            )
            values = (function, 1, 1, 1, 1, 1, 1, 0, 0, 300 + i, 0)
            budget.active_launch = values
            budget.factory("cuLaunchKernel")(lambda *args: (0,))(*values)
            budget.active_launch = None
        self.assertTrue(budget.ready(4))
        for module in list(budget.modules):
            budget.factory("cuModuleUnload")(lambda *args: (0,))(module)
        self.assertEqual(budget.modules, {})

    def test_wrong_module_and_unowned_launch_never_enter(self):
        budget = self.budget()
        calls = []
        with self.assertRaises(ValueError):
            budget.factory("cuModuleLoadData")(lambda *args: calls.append(args))(b"wrong")
        with self.assertRaises(RuntimeError):
            budget.factory("cuLaunchKernel")(lambda *args: calls.append(args))(*([0] * 11))
        self.assertEqual(calls, [])

    def test_wrong_parameter_address_never_enters(self):
        budget = self.budget()
        budget.functions[5] = "initialize"
        budget.active_launch = (5, 1, 1, 1, 1, 1, 1, 0, 0, 123, 0)
        with self.assertRaises(ValueError):
            budget.factory("cuLaunchKernel")(lambda *args: self.fail("entered"))(
                5, 1, 1, 1, 1, 1, 1, 0, 0, 124, 0
            )
        self.assertEqual(budget.launch_attempts, 0)

    def test_fifth_module_cannot_enter(self):
        budget = self.budget()
        budget.module_attempts = 4
        with self.assertRaises(RuntimeError):
            budget.factory("cuModuleLoadData")(lambda *args: self.fail("entered"))(b"x")

    def test_failed_launch_remains_charged(self):
        budget = self.budget()
        budget.functions[5] = "initialize"
        values = (5, 1, 1, 1, 1, 1, 1, 0, 0, 123, 0)
        budget.active_launch = values
        self.assertEqual(budget.factory("cuLaunchKernel")(lambda *args: (7,))(*values), (7,))
        self.assertEqual(
            (budget.launch_attempts, budget.launch_returns, budget.charged, budget.returned),
            (1, 0, 1, 1),
        )

    def test_journal_failure_still_hard_exits(self):
        events = []

        class Exited(BaseException):
            pass

        def fail():
            events.append("snapshot")
            raise OSError("disk")

        def leave(code):
            events.append(code)
            raise Exited()

        with self.assertRaises(Exited):
            p.durable_exit(fail, lambda: events.append("closed"), 0, exit_fn=leave)
        self.assertEqual(events, ["snapshot", "closed", 121])

    def test_new_exit_paths_skip_finalizers_and_hook_unwind(self):
        # Three distinct new CPU-only exit cases, no AV/library imports or GPU.
        for mode, expected in [("planned", 0), ("error", 1), ("close_error", 122)]:
            out = self.root / (mode + ".json")
            script = (
                "import sys,json,atexit\nfrom pathlib import Path\n"
                + f"sys.path.insert(0,{str(Path(__file__).parent)!r})\nfrom assemble_prefix import durable_exit\n"
                + f"path=Path({str(out)!r});mode={mode!r}\n"
                + "atexit.register(lambda:path.write_text('bad atexit'))\n"
                + "def snapshot():\n path.write_text(json.dumps({'mode':mode}))\n"
                + "def close():\n if mode=='close_error':raise OSError('close')\n"
                + "try:\n durable_exit(snapshot,close,1 if mode=='error' else 0)\n"
                + "finally:\n path.write_text('bad unwind')\n"
            )
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-B", "-c", script], timeout=5, capture_output=True
            )
            self.assertEqual(result.returncode, expected, result.stderr)
            self.assertEqual(json.loads(out.read_text()), {"mode": mode})


if __name__ == "__main__":
    unittest.main(verbosity=2)
