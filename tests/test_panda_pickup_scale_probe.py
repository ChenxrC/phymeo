"""Lightweight evidence accounting for the standalone single-worker probe."""
import hashlib
from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return import_module("panda_pickup_scale_probe")


def test_world_prefix_matches_the_full_smaller_bank(probe):
    rows = [dict(world=i, reset_sha256=hashlib.sha256(str(i).encode()).hexdigest()) for i in range(5)]
    large = probe.prefix_hashes(rows)
    small = probe.prefix_hashes(rows[:3])
    assert large["3"] == small["3"] == hashlib.sha256(
        b"".join(bytes.fromhex(row["reset_sha256"]) for row in rows[:3])).hexdigest()
    with pytest.raises(ValueError, match="order"):
        probe.prefix_hashes([rows[1], rows[0]])


def test_device_sampler_distinguishes_board_memory_and_live_processes(probe):
    sweep = import_module("panda_pickup_scale_sweep")
    header = "0    MTT S4000            |00000000:30:00.0    |95%   676MiB(49152MiB)\nProcesses:\n"
    reading = sweep.board_sample_from_text(header + "0    439145       /usr/bin/python3.10    676MiB\n")
    assert (reading["used_mib"], reading["total_mib"], reading["utilization_pct"]) == (676, 49152, 95)
    assert reading["processes"] == [dict(pid=439145, executable="/usr/bin/python3.10")]
    assert sweep.board_sample_from_text(header + "No running processes found")["processes"] == []
    with pytest.raises(RuntimeError, match="process row"):
        sweep.board_sample_from_text(header + "0    unknown-layout")


def test_rates_account_for_every_world_and_exclude_first_decision_from_steady(probe):
    raw = dict(steady_seconds=2., steady_decisions=3)
    stats = probe.timings(8, 4, 2, 4., 1., raw)
    assert stats["steady_physics_world_steps_per_s"] == 24.
    assert stats["end_to_end_policy_transitions_per_s"] == 32/5
    assert stats["end_to_end_physics_world_steps_per_s"] == 64/5
    assert "steady_physics_world_steps_per_s" not in probe.timings(8, 1, 2, 4., 1., {})
    with pytest.raises(ValueError, match="steady"):
        probe.timings(8, 5, 2, 4., 1., raw)


def test_cgroup_ancestor_headroom_can_be_tighter_than_host_or_leaf(probe, monkeypatch):
    files = {"/proc/meminfo": "MemAvailable: 2000 kB\nMemTotal: 3000 kB",
             "/proc/self/cgroup": "0::/batch/job",
             "/proc/self/mountinfo": "8 7 0:5 / /sys/fs/cgroup rw - cgroup2 cgroup rw",
             "/sys/fs/cgroup/batch/job/memory.max": "60000", "/sys/fs/cgroup/batch/job/memory.current": "4000",
             "/sys/fs/cgroup/batch/memory.max": "100000", "/sys/fs/cgroup/batch/memory.current": "97000",
             "/sys/fs/cgroup/batch/cpu.max": "200000 100000"}
    monkeypatch.setattr(probe, "_text", lambda p: files.get(p.as_posix(), ""))
    receipt = probe.host_snapshot()
    assert receipt["available_to_process_bytes"] == 3000
    assert receipt["cgroup_hard_limit_bytes"] == 60000
    assert receipt["cpu_quota_cores"] == 2.
