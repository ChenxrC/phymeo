"""Deterministic WDDM identity/window tests; they never spawn a sampler."""

import pytest

from phymeo.sim._device_graph_memory import parse_counter_name, summarize

NAME = "pid_42_luid_0x00000001_0x00000002_phys_0"
LUID = "0200000001000000"


def _sample(start, end, name=NAME, dedicated=100, shared=20):
    return {"status": "ok", "query_started_wall_ns": start, "query_finished_wall_ns": end,
            "rows": [{"name": name, "dedicated_bytes": dedicated, "shared_bytes": shared}]}


def test_memory_binds_actual_pid_adapter_and_complete_query_window():
    assert parse_counter_name(NAME) == (42, LUID, 0)
    samples = [_sample(0, 12, dedicated=9999), _sample(12, 20),
               _sample(21, 28, dedicated=200),
               _sample(22, 25, name=NAME.replace("pid_42", "pid_99"), dedicated=8888),
               _sample(29, 40, dedicated=7777)]
    result = summarize(samples, pid=42, luid=LUID, start_ns=10, end_ns=30, period_s=.25)
    assert result["sample_count"] == 2
    assert result["peak_dedicated_bytes"] == 200
    assert result["peak_shared_bytes"] == 20
    assert result["boundary_crossing_queries_excluded"] == 2
    assert result["max_unobserved_gap_including_endpoints_s"] == 10 / 1e9


def test_missing_or_other_adapter_is_unknown_not_zero_and_duplicates_reject():
    for luid in (None, "0300000001000000"):
        result = summarize([_sample(12, 20)], pid=42, luid=luid, start_ns=10, end_ns=30, period_s=.25)
        assert result["availability"] == "unavailable"
        assert result["peak_dedicated_bytes"] is None
    sample = _sample(12, 20)
    sample["rows"] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        summarize([sample], pid=42, luid=LUID, start_ns=10, end_ns=30, period_s=.25)


def test_counter_failure_and_backwards_clock_are_not_successful_measurements():
    samples = [_sample(20, 12), {**_sample(12, 20), "status": "error", "error": "access denied"}]
    result = summarize(samples, pid=42, luid=LUID, start_ns=10, end_ns=30, period_s=.25)
    assert result["sample_count"] == 0
    assert result["peak_dedicated_bytes"] is None
    assert "access denied" in result["errors"]
    assert any("clock" in value for value in result["errors"])


def test_sampler_configuration_rejects_invalid_period_without_starting_a_process(tmp_path):
    from phymeo.sim._device_graph_memory import WindowsProcessMemory

    for value in (0, True, float("nan"), float("inf"), .01, 61):
        with pytest.raises(ValueError):
            WindowsProcessMemory(tmp_path / "unused.jsonl", period_s=value)
    assert not (tmp_path / "unused.jsonl").exists()
