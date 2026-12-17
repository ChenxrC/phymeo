"""Exercise interrupted, failed and completed local regression runs."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
progress_module = runpy.run_path(str(ROOT / "tools/regression_progress.py"))
run_logged = progress_module["run_logged"]
summarize = progress_module["summarize"]


def test_timeout_during_teardown_retains_completed_results_and_retry_id(tmp_path, capsys):
    # Never arm a process-exit timer inside the parent suite.
    probe = tmp_path / "test_probe.py"
    probe.write_text("""
import pytest
import time

def test_ok():
    pass

def test_bad():
    assert False

@pytest.fixture
def stuck():
    yield
    time.sleep(15)

def test_hang(stuck):
    pass
""", encoding="utf-8")
    log = tmp_path / "partial.jsonl"
    child = """
from pathlib import Path
import pytest
from tools.regression_progress import run_logged

def run(progress):
    return pytest.main(["-q", "-p", "no:faulthandler", "test_probe.py"], plugins=[progress])

raise SystemExit(run_logged(Path("partial.jsonl"), 1, run))
"""
    result = subprocess.run(
        [sys.executable, "-c", child], cwd=tmp_path, capture_output=True, timeout=12,
        env={**os.environ, "PYTHONPATH": str(ROOT), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": ""},
    )
    assert result.returncode != 0
    assert "in stuck" in (tmp_path / "partial.jsonl.stack").read_text(encoding="utf-8", errors="replace")
    assert summarize(log) == 2
    summary = capsys.readouterr().out
    assert "Completed 2/3" in summary
    assert "FAILED test_probe.py::test_bad" in summary
    assert '--resume-from "test_probe.py::test_hang"' in summary


@pytest.mark.parametrize("status", [0, 1, 2, 5])
def test_summary_preserves_exit_and_existing_logs(tmp_path, status):
    log = tmp_path / "local" / "shard.jsonl"

    def run(progress):
        progress.pytest_collection_finish(SimpleNamespace(items=[]))
        return status

    assert run_logged(log, None, run) == status
    assert summarize(log) == status
    original = log.read_bytes()
    with pytest.raises(FileExistsError):
        run_logged(log, None, run)
    assert log.read_bytes() == original


def test_truncated_report_is_incomplete_even_if_last_test_passed(tmp_path):
    path = tmp_path / "partial.jsonl"
    events = [{"event": "selected", "count": 1},
              {"event": "result", "node": "one", "outcome": "passed", "seconds": .1}]
    path.write_text("".join(json.dumps(row) + "\n" for row in events) + '{"event":"en', encoding="utf-8")
    assert summarize(path) == 2
