"""CPU publication regressions with real tiny ffmpeg streams, never a GPU."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "real ffmpeg/ffprobe required")
class FallingWaterPublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        sys.path.insert(0, str(EXAMPLES))
        self.addCleanup(lambda: sys.path.remove(str(EXAMPLES)))
        spec = importlib.util.spec_from_file_location(
            "falling_water_publication_test", EXAMPLES / "render_falling_water.py"
        )
        self.entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.entry)
        self.args = argparse.Namespace(
            output=self.work,
            bank_size=3,
            mode="film",
            width=16,
            height=16,
            fps=30,
            render_profile="baseline",
            max_wall_seconds=None,
        )
        self.pending = []

    def test_two_writers_reserve_distinct_recording_directories(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        ready = Barrier(2)

        def reserve():
            ready.wait(timeout=5)
            return self.entry.capture_output_folder(self.work)

        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = (job.result() for job in [pool.submit(reserve), pool.submit(reserve)])
        self.assertEqual(len({first, second}), 2)
        self.assertIn(self.work, (first, second))
        self.assertTrue(all((p / ".capture-started").is_file() for p in (first, second)))

    def execute(self, fail_index=None):
        owner = SimpleNamespace(closed=False)
        owner.diagnostics = lambda: dict(device=dict(closed=owner.closed))
        owner.close = lambda: setattr(owner, "closed", True)
        real_encoder = self.entry.encoder

        def encoder(path, args, count):
            self.pending.append(path)
            return real_encoder(path, args, count)

        def capture(owner, scene, parked, index, args):
            self.assertFalse((self.pending[-1].parent / "native-falling-water.mp4").exists())
            if index == fail_index:
                raise RuntimeError("synthetic capture rejected; no GPU")
            rgb = np.full((16, 16, 3), (30 + index * 20, 80, 120), dtype=np.uint8).tobytes()
            ids = np.full((16, 16), 1000 + index, dtype="<u4").tobytes()
            return (
                {self.entry.Channel.RGB: rgb, self.entry.Channel.INSTANCE_ID: ids},
                np.ones((16, 16, 4), dtype="<f4"),
                dict(index=index, time_s=index / 30, capture_seconds=0.001),
            )

        with (
            patch.object(self.entry, "backend", return_value=SimpleNamespace(open_scene=lambda scene: owner)),
            patch.object(self.entry, "make_bank", return_value=(None, {}, [])),
            patch.object(self.entry, "encoder", side_effect=encoder),
            patch.object(self.entry, "capture", side_effect=capture),
        ):
            return self.entry.run_variant(self.args, None, [0, 1, 2], 4, "film")

    def inventory(self):
        return {
            str(p.relative_to(self.work)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in self.work.rglob("*")
            if p.is_file()
        }

    def test_success_publishes_only_after_real_complete_decode_and_count(self):
        seen = []
        real_run = subprocess.run
        real_probe = subprocess.check_output

        def decode(*args, **kwargs):
            self.assertFalse((self.work / "film/native-falling-water.mp4").exists())
            self.assertTrue(self.pending[-1].is_file())
            if args[0][0] == "ffmpeg":
                seen.append("decode")
            return real_run(*args, **kwargs)

        def probe(*args, **kwargs):
            self.assertFalse((self.work / "film/native-falling-water.mp4").exists())
            seen.append("count")
            return real_probe(*args, **kwargs)

        with (
            patch.object(self.entry.subprocess, "run", side_effect=decode),
            patch.object(self.entry.subprocess, "check_output", side_effect=probe),
        ):
            result = self.execute()
        self.assertEqual(seen, ["decode", "count"])
        self.assertTrue(result["completed"])
        self.assertEqual(int(result["decoded_video"]["streams"][0]["nb_read_frames"]), 3)
        self.assertTrue((self.work / "film/native-falling-water.mp4").is_file())
        self.assertFalse(self.pending[-1].exists())
        self.assertFalse((self.work / "film/failure.json").exists())

    def test_capture_failure_never_leaves_final_movie_or_completed_receipt(self):
        with self.assertRaisesRegex(RuntimeError, "capture rejected"):
            self.execute(fail_index=1)
        self.assertFalse((self.work / "film/native-falling-water.mp4").exists())
        self.assertFalse((self.work / "film/receipt.json").exists())
        failure = json.loads((self.work / "film/failure.json").read_text(encoding="utf-8"))
        self.assertFalse(failure["completed"])
        self.assertEqual(failure["accepted_frames"], 1)

    def test_real_encoded_stream_is_not_published_if_decode_fails(self):
        with patch.object(
            self.entry.subprocess,
            "run",
            side_effect=subprocess.CalledProcessError(1, ["ffmpeg", "CPU-negative"]),
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                self.execute()
        self.assertTrue(self.pending[-1].is_file())
        self.assertFalse((self.work / "film/native-falling-water.mp4").exists())
        self.assertFalse((self.work / "film/receipt.json").exists())

    def test_receipt_write_failure_does_not_publish_a_final_movie(self):
        original = self.entry.dump

        def fail(path, value):
            if Path(path).name == "receipt.json":
                raise OSError("CPU injected receipt IO failure")
            return original(path, value)

        with patch.object(self.entry, "dump", side_effect=fail):
            with self.assertRaisesRegex(OSError, "receipt IO"):
                self.execute()
        self.assertFalse((self.work / "film/native-falling-water.mp4").exists())
        self.assertFalse((self.work / "film/receipt.json").exists())

    def test_decoded_frame_count_mismatch_is_not_published(self):
        original = subprocess.check_output

        def wrong_count(*args, **kwargs):
            value = json.loads(original(*args, **kwargs))
            value["streams"][0]["nb_read_frames"] = "2"
            return json.dumps(value).encode()

        with patch.object(self.entry.subprocess, "check_output", side_effect=wrong_count):
            with self.assertRaisesRegex(RuntimeError, "frame count"):
                self.execute()
        self.assertFalse((self.work / "film/native-falling-water.mp4").exists())
        self.assertFalse((self.work / "film/receipt.json").exists())

    def test_failed_publish_removes_its_premature_receipt(self):
        with patch.object(Path, "replace", side_effect=OSError("CPU injected publish failure")):
            with self.assertRaisesRegex(OSError, "publish failure"):
                self.execute()
        self.assertFalse((self.work / "film/native-falling-water.mp4").exists())
        self.assertFalse((self.work / "film/receipt.json").exists())

    def test_same_directory_retry_preserves_complete_and_failed_artifacts(self):
        for failure in (None, 1):
            self.args.output = self.work / ("complete" if failure is None else "failed")
            if failure is None:
                self.execute()
            else:
                with self.assertRaises(RuntimeError):
                    self.execute(fail_index=failure)
            before = self.inventory()
            if failure is None:
                with self.assertRaises(RuntimeError):
                    self.execute(fail_index=1)
                self.assertFalse((self.pending[-1].parent / "native-falling-water.mp4").exists())
                self.assertFalse((self.pending[-1].parent / "receipt.json").exists())
            else:
                new = self.execute()
                self.assertTrue(Path(new["movie"]).is_file())
                self.assertFalse((Path(new["output_directory"]) / "failure.json").exists())
            after = self.inventory()
            self.assertTrue(all(after[name] == digest for name, digest in before.items()))
            self.assertTrue(self.pending[-1].parent.name.startswith("attempt-"))

    def CLI(self, mode):
        hdr = self.work / "test-only.hdr"
        hdr.write_bytes(b"CPU test; no actual HDR decoding")
        return subprocess.run(
            [
                sys.executable,
                "-B",
                str(EXAMPLES / "render_falling_water.py"),
                "--mode",
                mode,
                "--hdr",
                str(hdr),
                "--bank-size",
                "1",
                "--output",
                str(self.work),
            ],
            capture_output=True,
            text=True,
        )

    def test_CLI_preserves_completed_results_and_prints_new_actual_attempt(self):
        kept = self.work / "completed.json"
        kept.write_bytes(b"previous completed receipt")
        (self.work / "plan.json").write_bytes(b"previous matching plan")
        (self.work / "test-only.hdr").write_bytes(b"CPU test; no actual HDR decoding")
        before = self.inventory()
        run = self.CLI("prepare")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("previous_capture_preserved", run.stdout)
        after = self.inventory()
        self.assertTrue(all(after[name] == digest for name, digest in before.items()))
        attempts = list(self.work.glob("attempt-*"))
        self.assertEqual(len(attempts), 1)
        self.assertTrue((attempts[0] / "plan.json").is_file())
        self.assertFalse((attempts[0] / "completed.json").exists())

    def test_CLI_prepare_then_probe_reuses_plan_and_assets_in_same_root(self):
        run = self.CLI("prepare")
        self.assertEqual(run.returncode, 0, run.stderr)
        run = self.CLI("probe")
        self.assertEqual(run.returncode, 2)
        self.assertIn("--library is required", run.stderr)
        self.assertFalse(list(self.work.glob("attempt-*")))
        self.assertEqual(json.loads((self.work / "plan.json").read_text(encoding="utf-8"))["mode"], "probe")

    def test_CLI_allows_unrelated_existing_files(self):
        note = self.work / "notes.txt"
        note.write_bytes(b"keep this unrelated file")
        run = self.CLI("prepare")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(note.read_bytes(), b"keep this unrelated file")
        self.assertTrue((self.work / "plan.json").is_file())
        self.assertFalse(list(self.work.glob("attempt-*")))

    def test_CLI_retry_after_real_failed_attempt_preserves_its_files(self):
        with self.assertRaises(RuntimeError):
            self.execute(fail_index=1)
        before = self.inventory()
        run = self.CLI("prepare")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("previous_capture_preserved", run.stdout)
        after = self.inventory()
        self.assertTrue(all(after[name] == digest for name, digest in before.items()))
        attempts = list(self.work.glob("attempt-*"))
        self.assertEqual(len(attempts), 1)
        self.assertTrue((attempts[0] / "plan.json").is_file())
        self.assertFalse((attempts[0] / "completed.json").exists())


if __name__ == "__main__":
    unittest.main()
