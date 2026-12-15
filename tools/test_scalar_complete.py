"""New full-sequence/cap/lifetime tests; stdlib-only, no engine or CUDA."""

import gc
import hashlib
import sys
import types
import unittest
import weakref
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import scalar_complete as s
from observe_process_tree import valid_bounds


class Owner:
    pass


class Sink:
    def __init__(self):
        self.rows = []

    def write(self, kind, **kw):
        self.rows.append(dict(kind=kind, **kw))


class Obs:
    def __init__(self):
        self.journal = Sink()

    def call(self, name, fn, *args):
        return fn(*args)


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def stages():
    return [
        dict(
            name=n,
            source_sha256=digest(n),
            cubin_sha256=digest(n + "cubin"),
            request={"name": n},
            folder=n,
        )
        for n in s.NAMES
    ]


class Tests(unittest.TestCase):
    def setUp(self):
        self.obs = Obs()
        self.stages = stages()
        self.b = s.ScalarBudget(self.obs, self.stages)

    def module(self, n):
        i = s.NAMES.index(n)
        self.b.factory("cuModuleLoadData")(lambda data: (0, 100 + i))((n + "cubin").encode())
        self.b.factory("cuModuleGetFunction")(lambda *a: (0, 200 + i))(
            100 + i, ("tyx_" + n).encode()
        )

    def launch(self, n, status=0):
        self.b.active_launch = (200 + s.NAMES.index(n), 1, 1, 1, 256, 1, 1, 0, 0, 123, 0)
        return self.b.factory("cuLaunchKernel")(lambda *a: (status,))(*self.b.active_launch)

    def reader(self):
        return types.SimpleNamespace(
            identity={"files": ["toolchain"]},
            adapter=["adapter"],
            config={},
            _request=lambda source, *a: {"name": source},
            _load=lambda folder, req: (req["name"] + "cubin").encode(),
        )

    def artifacts(self, reader=None):
        return s.ScalarArtifacts(
            self.obs,
            self.stages,
            reader or self.reader(),
            lambda i: None,
            lambda: {},
            lambda i: True,
        )

    def test_full_814_sequence_and_ninth_module_denied(self):
        seen = set()
        for n in s.SEQUENCE:
            if n not in seen:
                self.module(n)
                seen.add(n)
            self.launch(n)
        self.assertEqual(
            (self.b.module_attempts, self.b.launch_attempts, self.b.launch_returns), (8, 814, 814)
        )
        with self.assertRaises(RuntimeError):
            self.launch("initialize")
        with self.assertRaises(RuntimeError):
            self.b.factory("cuModuleLoadData")(lambda *a: self.fail("entered"))(b"any")
        self.assertEqual(self.b.launch_attempts, 814)

    def test_wrong_stage_rejected_before_driver(self):
        self.module("initialize")
        self.b.functions[200] = "newton"
        with self.assertRaises(ValueError):
            self.launch("initialize")
        self.assertEqual(self.b.launch_attempts, 0)

    def test_wrong_current_pointer_rejected(self):
        self.module("initialize")
        self.b.active_launch = (200, 1, 1, 1, 256, 1, 1, 0, 0, 123, 0)
        args = (*self.b.active_launch[:9], 456, 0)
        with self.assertRaises(ValueError):
            self.b.factory("cuLaunchKernel")(lambda *a: self.fail("entered"))(*args)

    def test_failed_launch_retains_charge(self):
        self.module("initialize")
        self.launch("initialize", 700)
        self.assertEqual((self.b.launch_attempts, self.b.launch_returns), (1, 0))
        self.assertFalse(self.b.ready(1))

    def test_wrong_cubin_rejected(self):
        with self.assertRaises(ValueError):
            self.b.factory("cuModuleLoadData")(lambda *a: self.fail("entered"))(b"wrong")
        self.assertEqual(self.b.module_attempts, 0)

    def test_allocation_limit_exact(self):
        self.b.factory("cuMemAlloc")(lambda *a: (0, 1))(608)
        with self.assertRaises(RuntimeError):
            self.b.factory("cuMemAlloc")(lambda *a: self.fail("entered"))(1)

    def test_artifacts_all_eight_read_only(self):
        art = self.artifacts()
        for n in s.NAMES:
            self.assertEqual(
                art.compile(n, "sm_120", ["--gpu-architecture=sm_120"]), (n + "cubin").encode()
            )
        with self.assertRaises(RuntimeError):
            art.compile("initialize", "sm_120", ["--gpu-architecture=sm_120"])

    def test_wrong_source_and_target_rejected(self):
        for src, arch, opt in [
            ("wrong", "sm_120", ["--gpu-architecture=sm_120"]),
            ("initialize", "sm_90", []),
        ]:
            with self.assertRaises(ValueError):
                self.artifacts().compile(src, arch, opt)

    def test_artifact_request_and_payload_mismatch(self):
        for field in ["_request", "_load"]:
            reader = self.reader()
            setattr(reader, field, lambda *a: b"bad")
            with self.assertRaises(RuntimeError):
                self.artifacts(reader).compile(
                    "initialize", "sm_120", ["--gpu-architecture=sm_120"]
                )

    def test_pending_launch_blocks_artifact(self):
        art = self.artifacts()
        art.ready = lambda i: False
        with self.assertRaises(RuntimeError):
            art.compile("initialize", "sm_120", ["--gpu-architecture=sm_120"])

    def test_repeated_owner_keeps_bounded_tokens(self):
        owners = s.ReusedOwners()
        o = Owner()
        tokens = [owners.register(o, label="x", domain="opaque") for _ in range(10000)]
        self.assertEqual(set(tokens), {0})
        self.assertEqual(len(owners.entries), 1)

    def test_released_owner_rejected(self):
        owners = s.ReusedOwners()
        o = Owner()
        t = owners.register(o, label="x", domain="opaque")
        owners.released(t)
        with self.assertRaises(RuntimeError):
            owners.register(o, label="x", domain="opaque")

    def test_owner_not_retained_and_new_token_for_replacement(self):
        owners = s.ReusedOwners()
        o = Owner()
        ref = weakref.ref(o)
        t = owners.register(o, label="x", domain="opaque")
        del o
        gc.collect()
        self.assertIsNone(ref())
        self.assertFalse(owners.snapshot([t])[0]["alive"])
        new = Owner()
        self.assertNotEqual(owners.register(new, label="x", domain="opaque"), t)

    def test_descriptor_change_new_token(self):
        owners = s.ReusedOwners()
        o = Owner()
        self.assertNotEqual(
            owners.register(o, label="x", domain="host", address=1),
            owners.register(o, label="x", domain="host", address=2),
        )

    def test_borrowed_and_expired_rejections_no_charge(self):
        for text in ["borrowed", "expired"]:

            def fail():
                raise RuntimeError(text)

            s.expect_rejection(fail, text, self.b)
        self.assertEqual(self.b.charged, 0)

    def test_false_or_charged_rejection_fails(self):
        with self.assertRaises(AssertionError):
            s.expect_rejection(lambda: None, "borrowed", self.b)

        def fail():
            self.b.charged += 1
            raise RuntimeError("borrowed")

        with self.assertRaises(AssertionError):
            s.expect_rejection(fail, "borrowed", self.b)

    def test_deadline_default_and_explicit_cap(self):
        self.assertTrue(valid_bounds(180, 180, 4, 2 << 30))
        self.assertFalse(valid_bounds(181, 180, 4, 2 << 30))
        self.assertTrue(valid_bounds(600, 600, 4, 2 << 30))
        for t, c, p, m in [
            (601, 600, 4, 2 << 30),
            (600, 601, 4, 2 << 30),
            (float("nan"), 600, 4, 2 << 30),
            (True, 600, 4, 2 << 30),
            (600, 600, 33, 2 << 30),
            (600, 600, 4, 3 << 30),
        ]:
            self.assertFalse(valid_bounds(t, c, p, m))


if __name__ == "__main__":
    unittest.main(verbosity=2)
