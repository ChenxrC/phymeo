"""CPU-only tests: run this file with -I -S -B, never import phymeo.__init__."""

import ctypes
import gc
import importlib.util
import json
import os
import tempfile
import threading
import types
import unittest
import weakref
from pathlib import Path


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


n = load("native_observer")
p = load("observe_process_tree")
o = load("prepared_ownership")


class Owner:
    pass


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ["TEMP"])
        self.path = Path(self.temp.name) / "boundary.jsonl"
        self.obs = n.Observer(n.Journal(self.path, synthetic=True), lambda: {"valid": True})

    def tearDown(self):
        if not self.obs.journal.stream.closed:
            self.obs.close()
        self.temp.cleanup()

    def test_return_and_keyword_identity(self):
        arg, result = object(), object()

        def fn(a, *, x):
            self.assertIs(a, arg)
            self.assertIs(x, arg)
            return result

        self.assertIs(self.obs.call("native", fn, arg, x=arg), result)
        self.obs.close()
        data = n.replay(self.path)
        self.assertTrue(data["closed"])
        kinds = [r["kind"] for r in data["rows"]]
        self.assertLess(kinds.index("native_return"), len(kinds) - 1)
        self.assertEqual(kinds.count("probe_end"), 2)

    def test_nested(self):
        self.obs.call("outer", lambda: self.obs.call("inner", lambda: 4))
        self.obs.close()
        begins = [r for r in n.replay(self.path)["rows"] if r["kind"] == "begin"]
        self.assertEqual([r["parent"] for r in begins], [None, 0])

    def test_exception_retains_pending(self):
        with self.assertRaises(ZeroDivisionError):
            self.obs.call("bad", lambda: 1 / 0)
        self.obs.close()
        self.assertEqual(n.replay(self.path)["pending"], [0])
        self.assertFalse(n.replay(self.path)["closed"])

    def test_pre_probe_blocks_call(self):
        calls = []
        self.obs.probe = lambda: {"valid": False}
        with self.assertRaises(RuntimeError):
            self.obs.call("bad", lambda: calls.append(1))
        self.assertEqual(calls, [])
        self.assertNotIn("native_enter", [r["kind"] for r in n.replay(self.path)["rows"]])

    def test_post_probe_keeps_return(self):
        probe = iter([True, False])
        self.obs.probe = lambda: {"valid": next(probe)}
        with self.assertRaises(RuntimeError):
            self.obs.call("bad", lambda: 17)
        self.assertIn("native_return", [r["kind"] for r in n.replay(self.path)["rows"]])

    def test_poison_no_retry(self):
        with self.assertRaises(ValueError):
            self.obs.call("bad", lambda: (_ for _ in ()).throw(ValueError()))
        with self.assertRaises(RuntimeError):
            self.obs.call("retry", lambda: 1)

    def test_call_cap(self):
        self.obs.cap = 1
        self.obs.call("one", lambda: 0)
        with self.assertRaises(RuntimeError):
            self.obs.call("two", lambda: 0)

    def test_event_cap(self):
        self.obs.journal.event_limit = 3
        with self.assertRaises(RuntimeError):
            self.obs.call("no_call", lambda: self.fail())
        self.assertTrue(self.obs.journal.failed)

    def test_byte_cap(self):
        self.obs.journal.limit = self.obs.journal.size + 1
        with self.assertRaises(RuntimeError):
            self.obs.call("no_call", lambda: self.fail())

    def test_torn(self):
        self.obs.close()
        raw = self.path.read_bytes()
        self.path.write_bytes(raw[:-1])
        with self.assertRaises(ValueError):
            n.replay(self.path)

    def test_tamper(self):
        self.obs.close()
        raw = self.path.read_bytes()
        self.path.write_bytes(raw.replace(b'"synthetic":true', b'"synthetic":false'))
        with self.assertRaises(ValueError):
            n.replay(self.path)

    def test_exclusive_journal(self):
        with self.assertRaises(FileExistsError):
            n.Journal(self.path, synthetic=True)

    def test_origin_explicit(self):
        with self.assertRaises(ValueError):
            n.Journal(self.path.with_name("other"), synthetic=1)

    def test_weak_owner_not_kept_alive(self):
        value = Owner()
        token = self.obs.owners.register(value, label="buffer", domain="host")
        ref = weakref.ref(value)
        del value
        gc.collect()
        self.assertIsNone(ref())
        with self.assertRaises(RuntimeError):
            self.obs.call("no_call", lambda: self.fail(), owner_tokens=[token])

    def test_release_before_call(self):
        value = Owner()
        token = self.obs.owners.register(value, label="buffer", domain="device", address=42)
        self.obs.owners.released(token)
        with self.assertRaises(RuntimeError):
            self.obs.call("no_call", lambda: self.fail(), owner_tokens=[token])

    def test_release_during_call_is_recorded(self):
        value = Owner()
        token = self.obs.owners.register(value, label="buffer", domain="device", address=42)
        self.obs.call("free", lambda: self.obs.owners.released(token), owner_tokens=[token])
        rows = [r for r in n.replay(self.path)["rows"] if r["kind"] == "owners"]
        self.assertFalse(rows[0]["owners"][0]["released"])
        self.assertTrue(rows[1]["owners"][0]["released"])

    def test_foreign_thread(self):
        errors = []

        def invoke():
            try:
                self.obs.call("foreign", lambda: self.fail())
            except RuntimeError:
                errors.append(1)

        thread = threading.Thread(target=invoke)
        thread.start()
        thread.join()
        self.assertEqual(errors, [1])

    def test_summary_no_repr_or_conversion(self):
        class Bad:
            def __repr__(self):
                raise AssertionError()

            def __int__(self):
                raise AssertionError()

        self.assertEqual(n.summary(Bad())["type"], "Bad")
        cyclic = []
        cyclic.append(cyclic)
        self.assertLess(len(json.dumps(n.summary(cyclic))), 1000)

    def test_hook_transparent_and_restored(self):
        result = object()
        calls = []

        def fn(*args, **kwargs):
            calls.append((args, kwargs))
            return result

        target = types.SimpleNamespace(cuLaunchKernel=fn)
        with n.observe_calls(target, ["cuLaunchKernel"], self.obs, prefix="driver"):
            self.assertIs(
                target.cuLaunchKernel(result, metadata=result, owner_tokens=result), result
            )
        self.assertIs(target.cuLaunchKernel, fn)
        self.assertIs(calls[0][1]["metadata"], result)
        self.assertEqual(len(calls), 1)

    def test_hook_foreign_replacement_preserved(self):
        def old():
            return 0

        def new():
            return 1

        target = types.SimpleNamespace(fn=old)
        with self.assertRaises(RuntimeError):
            with n.observe_calls(target, ["fn"], self.obs, prefix="x"):
                target.fn = new
        self.assertIs(target.fn, new)
        with n.observe_calls(target, ["fn"], self.obs, prefix="x"):
            pass

    def test_hook_missing_does_not_partially_install(self):
        def fn():
            return 0

        target = types.SimpleNamespace(fn=fn)
        with self.assertRaises(AttributeError):
            with n.observe_calls(target, ["fn", "absent"], self.obs, prefix="x"):
                pass
        self.assertIs(target.fn, fn)

    def test_unknown_job_identity_not_pass(self):
        result = p.account(2, [(10, 123)])
        self.assertFalse(result["complete"])
        self.assertEqual(result["unknown_count"], 1)
        self.assertTrue(p.account(2, [(10, 123), (10, 456)])["complete"])
        self.assertTrue(p.account(0, [(10, 123)])["inconsistent"])
        self.assertFalse(p.account(None, [])["complete"])

    def test_invalid_job_count(self):
        for value in (-1, True, 1.1):
            with self.assertRaises(ValueError):
                p.account(value, [])

    def test_exit_image_race_uses_exact_creation(self):
        def unavailable():
            raise PermissionError(5, "exited")

        known = {(10, 123): dict(image="known.exe")}
        match = p.member_identity(10, 123, unavailable, known)
        self.assertEqual(match["image"], "known.exe")
        self.assertEqual(match["image_source"], "matching_create_event")
        reused = p.member_identity(10, 456, unavailable, known)
        self.assertIsNone(reused["image"])
        self.assertEqual(reused["image_source"], "unresolved")

    def prepared(self):
        prepared = Owner()
        prepared._storage = (ctypes.c_int(7), ctypes.c_void_p(123))
        prepared._argument_pointers = (ctypes.c_void_p * 2)(
            *[ctypes.addressof(x) for x in prepared._storage]
        )
        prepared._kernel_params = ctypes.addressof(prepared._argument_pointers)
        value = Owner()
        prepared.value = value
        prepared._arrays = (
            types.SimpleNamespace(
                name="a",
                value=value,
                object_id=id(value),
                device_ptr=123,
                shape=(2, 3),
                dtype=object(),
            ),
        )
        prepared._weak_arguments = False
        return prepared

    def test_prepared_owned_addresses(self):
        prepared = self.prepared()
        result = o.prepared_owners(prepared, self.obs.owners)
        self.assertEqual(result["parameter_count"], 2)
        self.assertEqual(len(result["tokens"]), 5)
        self.assertFalse(result["device_pointer_validity_verified"])
        self.obs.call("launch", lambda: 0, owner_tokens=result["tokens"], metadata=result)

    def test_prepared_bad_pointer_blocked(self):
        prepared = self.prepared()
        prepared._argument_pointers[0] = 99
        with self.assertRaises(ValueError):
            o.prepared_owners(prepared, self.obs.owners)

    def test_prepared_dead_weak_binding(self):
        prepared = self.prepared()
        prepared._weak_arguments = True
        prepared._arrays[0].value = weakref.ref(prepared.value)
        del prepared.value
        gc.collect()
        with self.assertRaises(ValueError):
            o.prepared_owners(prepared, self.obs.owners)

    def test_registry_does_not_keep_prepared_alive(self):
        prepared = self.prepared()
        result = o.prepared_owners(prepared, self.obs.owners)
        ref = weakref.ref(prepared)
        del prepared
        gc.collect()
        self.assertIsNone(ref())
        self.assertTrue(all(not x["alive"] for x in self.obs.owners.snapshot(result["tokens"])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
