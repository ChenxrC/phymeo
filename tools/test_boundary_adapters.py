"""New targeted CPU tests; no engine/NumPy/CUDA imports."""

import ctypes
import gc
import hashlib
import importlib.util
import json
import os
import tempfile
import types
import unittest
import weakref
from pathlib import Path


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


a = load("boundary_adapters")
n = load("native_observer")


class Owner:
    pass


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ["TEMP"])
        self.path = Path(self.temp.name)
        self.obs = n.Observer(
            n.Journal(self.path / "main.jsonl", synthetic=True), lambda: dict(valid=True)
        )

    def tearDown(self):
        self.obs.close()
        self.temp.cleanup()

    def test_two_modules_exact_arguments_and_restore(self):
        x = object()
        calls = []

        def original(*args, **kw):
            calls.append((args, kw))
            return x

        one = types.SimpleNamespace(fn=original)
        two = types.SimpleNamespace(fn=original)

        def factory(fn):
            return lambda *args, **kw: fn(*args, **kw)

        with a.atomic_hooks([(one, "fn", factory), (two, "fn", factory)]):
            self.assertIs(one.fn(x, metadata=x), x)
            self.assertIs(two.fn(x), x)
        self.assertIs(one.fn, original)
        self.assertIs(two.fn, original)
        self.assertIs(calls[0][1]["metadata"], x)

    def test_missing_slot_prevents_any_installation(self):
        def fn():
            pass

        target = types.SimpleNamespace(fn=fn)
        with self.assertRaises(AttributeError):
            with a.atomic_hooks(
                [(target, "fn", lambda f: lambda: 1), (target, "missing", lambda f: f)]
            ):
                pass
        self.assertIs(target.fn, fn)

    def test_failed_install_rolls_back_previous(self):
        def fn():
            pass

        first = types.SimpleNamespace(fn=fn)

        class Reject:
            def fn(self):
                pass

            def __setattr__(self, *args):
                raise TypeError("read-only")

        with self.assertRaises(TypeError):
            with a.atomic_hooks(
                [(first, "fn", lambda f: lambda: 1), (Reject(), "fn", lambda f: f)]
            ):
                pass
        self.assertIs(first.fn, fn)

    def test_foreign_hook_preserved_other_module_restored(self):
        def fn():
            pass

        def foreign():
            pass

        one = types.SimpleNamespace(fn=fn)
        two = types.SimpleNamespace(fn=fn)
        with self.assertRaises(RuntimeError):
            with a.atomic_hooks(
                [(one, "fn", lambda f: lambda: 1), (two, "fn", lambda f: lambda: 2)]
            ):
                one.fn = foreign
        self.assertIs(one.fn, foreign)
        self.assertIs(two.fn, fn)

    def test_inherited_attribute_not_left_shadowed(self):
        class Parent:
            def fn(self):
                return 1

        class Child(Parent):
            pass

        with a.atomic_hooks([(Child, "fn", lambda f: lambda self: f(self))]):
            self.assertEqual(Child().fn(), 1)
        self.assertNotIn("fn", vars(Child))

    def test_duplicate_and_nested_hook_refused(self):
        t = types.SimpleNamespace(fn=lambda: 1)
        spec = (t, "fn", lambda f: f)
        with self.assertRaises(ValueError):
            with a.atomic_hooks([spec, spec]):
                pass
        with a.atomic_hooks([spec]):
            with self.assertRaises(RuntimeError):
                with a.atomic_hooks([spec]):
                    pass

    def test_file_semantics_and_stages(self):
        p = self.path / "file"
        p.write_bytes(b"abc\0")
        j = n.Journal(self.path / "files.jsonl", synthetic=True)
        files = a.FileBoundaries(j, cap=1)
        self.assertEqual(
            files(p), dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        )
        with self.assertRaises(RuntimeError):
            files(p)
        j.close()
        rows = [json.loads(x) for x in (self.path / "files.jsonl").read_text().splitlines()]
        self.assertEqual(
            [r["kind"] for r in rows][1:],
            ["resolve_enter", "resolve_return", "read_enter", "read_return"],
        )

    def test_missing_file_keeps_resolve_entry(self):
        j = n.Journal(self.path / "files.jsonl", synthetic=True)
        with self.assertRaises(FileNotFoundError):
            a.FileBoundaries(j, cap=1)(self.path / "missing")
        j.close()
        self.assertEqual(
            json.loads((self.path / "files.jsonl").read_text().splitlines()[-1])["kind"],
            "resolve_enter",
        )

    def test_zero_kernel_budget(self):
        budget = a.DriverBudget(self.obs)
        for name in ["cuLaunchKernel", "cuGraphLaunch", "cuModuleLoadData", "cuMemAllocAsync"]:
            with self.assertRaises(RuntimeError):
                budget.factory(name)(lambda *x: self.fail())()
        self.assertEqual(budget.charged, 0)

    def test_charge_allocation_and_release(self):
        budget = a.DriverBudget(self.obs, allocations=1, bytes_cap=8)
        self.assertEqual(budget.factory("cuMemAlloc")(lambda size: (0, 123))(8), (0, 123))
        self.assertEqual(budget.live, {123: 8})
        with self.assertRaises(RuntimeError):
            budget.factory("cuMemAlloc")(lambda *x: self.fail())(1)
        budget.factory("cuMemFree")(lambda ptr: (0,))(123)
        self.assertEqual(budget.live, {})
        self.assertEqual((budget.charged, budget.returned), (2, 2))

    def test_failed_allocation_still_charged(self):
        budget = a.DriverBudget(self.obs, allocations=1, bytes_cap=8)
        budget.factory("cuMemAlloc")(lambda size: (2, 0))(8)
        self.assertEqual((budget.allocations, budget.allocated_bytes), (1, 8))
        with self.assertRaises(RuntimeError):
            budget.factory("cuMemAlloc")(lambda *x: self.fail())(1)

    def test_api_exception_unsettled_charge(self):
        budget = a.DriverBudget(self.obs)

        def fail(*args):
            raise OSError()

        with self.assertRaises(OSError):
            budget.factory("cuInit")(fail)(0)
        self.assertEqual((budget.charged, budget.returned), (1, 0))

    def prepared(self):
        p = Owner()
        old = Owner()
        old.device_ptr = 123
        old.nbytes = 8
        old.shape = (2,)
        old.host_dtype = "f4"
        old._freed = False
        p.args = {"x": old}
        p._weak_arguments = False
        p._storage = (ctypes.c_void_p(123),)
        p._argument_pointers = (ctypes.c_void_p * 1)(ctypes.addressof(p._storage[0]))
        p._kernel_params = ctypes.addressof(p._argument_pointers)
        p._arrays = (
            types.SimpleNamespace(
                name="x", object_id=id(old), device_ptr=123, shape=(2,), dtype="f4"
            ),
        )
        return p, old

    def test_current_replacement_is_recorded(self):
        p, old = self.prepared()
        new = Owner()
        new.__dict__.update(vars(old))
        tokens = a.current_prepared_owners(p, self.obs.owners, launch_args={"x": new})
        self.assertEqual(self.obs.owners.snapshot(tokens)[-1]["object_id"], id(new))

    def test_dead_template_allowed_only_for_actual_replacement(self):
        p, old = self.prepared()
        new = Owner()
        new.__dict__.update(vars(old))
        p.args["x"] = weakref.ref(old)
        p._weak_arguments = True
        del old
        gc.collect()
        self.assertIsNone(p.args["x"]())
        with self.assertRaises(ValueError):
            a.current_prepared_owners(p, self.obs.owners)
        a.current_prepared_owners(p, self.obs.owners, launch_args={"x": new})

    def test_invalid_current_layout_or_freed_rejected(self):
        p, new = self.prepared()
        new.device_ptr = 99
        with self.assertRaises(ValueError):
            a.current_prepared_owners(p, self.obs.owners, launch_args={"x": new})
        new.device_ptr = 123
        new._freed = True
        with self.assertRaises(ValueError):
            a.current_prepared_owners(p, self.obs.owners)

    def test_current_owners_not_kept_alive(self):
        p, old = self.prepared()
        tokens = a.current_prepared_owners(p, self.obs.owners)
        ref = weakref.ref(old)
        del p, old
        gc.collect()
        self.assertIsNone(ref())
        self.assertFalse(self.obs.owners.snapshot(tokens)[-1]["alive"])

    def test_payload_digest_does_not_replace_chain_digest(self):
        j = n.Journal(self.path / "digest.jsonl", synthetic=True)
        j.write("payload", content_sha256="a" * 64)
        j.close()
        row = json.loads((self.path / "digest.jsonl").read_text().splitlines()[-1])
        self.assertEqual(row["content_sha256"], "a" * 64)
        digest = row.pop("sha256")
        self.assertEqual(digest, hashlib.sha256(n._bytes(row)).hexdigest())

    def test_reserved_journal_fields_are_rejected(self):
        for key in ("sha256", "seq", "previous", "monotonic_ns"):
            j = n.Journal(self.path / (key + ".jsonl"), synthetic=True)
            with self.assertRaises(ValueError):
                j.write("payload", **{key: "collision"})
            self.assertTrue(j.failed)
            j.close()

    def test_planned_stop_through_wrapped_cause(self):
        stop = RuntimeError("registered stop")
        inner = ValueError("wrapper")
        outer = OSError("cache wrapper")
        inner.__cause__ = stop
        outer.__cause__ = inner
        self.assertTrue(a.caused_by(outer, stop))
        self.assertFalse(a.caused_by(outer, RuntimeError("registered stop")))
        inner.__cause__ = outer
        self.assertFalse(a.caused_by(outer, stop))


if __name__ == "__main__":
    unittest.main(verbosity=2)
