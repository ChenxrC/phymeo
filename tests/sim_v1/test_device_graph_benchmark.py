"""HOST-only protocol checks; real performance belongs to the explicit CLI."""

import json

import numpy as np
import pytest

from phymeo.sim._device_graph_benchmark import _inputs, _latency, _packet_record, run


def test_graph_benchmark_uses_frozen_models_and_distinct_bound_controls():
    models, packets = _inputs((17, 42, 91))
    assert tuple(m.world_keys[0] for m in models) == (17, 42, 91)
    for model in models:
        packet = packets[model.world_keys[0]]
        assert packet.model_id == model.model_id
        assert (model.nq, model.nv, model.nd) == (2, 2, 2)
    assert len({tuple(p.feedforward) for p in packets.values()}) == 3
    recorded = json.loads(json.dumps({w: _packet_record(p) for w, p in packets.items()}))
    assert recorded["17"]["target_q"] == [0, 0]


def test_p95_is_nearest_rank_and_bad_protocol_rejects_before_runtime():
    report = _latency(np.arange(1, 101, dtype=np.int64) * 1_000_000)
    assert report["p95_ms"] == 95
    for name in ("repetitions", "steps", "warmup", "checkpoint_repetitions"):
        for value in (0, -1, True, 1.5):
            with pytest.raises(ValueError):
                run(**{name: value})


def test_memory_attachment_uses_phase_windows_and_unknown_is_not_budget_pass():
    from phymeo.sim._device_graph_benchmark import _attach_memory

    class RecordedSampler:
        def report(self, start, end):
            return {"window_wall_time_ns": [start, end], "sample_count": 2 if start == 10 else 0,
                    "peak_dedicated_bytes": 100 if start == 10 else None,
                    "peak_shared_bytes": 20 if start == 10 else None}

    record = {"routes": {
        "direct": {"measurement_wall_time_ns": [10, 20], "owner_wall_start_ns": 1,
                   "owner_wall_end_ns": 25, "memory": {}},
        "graph": {"measurement_wall_time_ns": [30, 40], "owner_wall_start_ns": 26,
                  "owner_wall_end_ns": 45, "memory": {}},
    }}
    result = {"repetitions_data": [record]}
    _attach_memory(result, RecordedSampler(), 0, 50)
    assert record["routes"]["direct"]["memory"]["wddm_measurement"]["window_wall_time_ns"] == [10, 20]
    assert record["routes"]["graph"]["memory"]["wddm_owner_lifetime"]["window_wall_time_ns"] == [26, 45]
    assert record["memory_comparison"]["within_suggested_10_percent_budget"] is None
    assert result["process_memory_budget_status"] == "unavailable_for_one_or_more_pairs"
