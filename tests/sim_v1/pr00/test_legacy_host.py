"""Migration contract for the two existing HOST entry points (PR00, V01–V03)."""

import gzip
import json
from xml.etree import ElementTree

import numpy as np
import pytest

import phymeo as ph

from .legacy_host import HERE, capture, load_inputs


def test_frozen_scene_inputs():
    spec, path = load_inputs()
    root = ElementTree.parse(path).getroot()
    assert root.findall(".//mesh") == []
    assert [e.attrib["filename"] for e in root.iter() if "filename" in e.attrib] == []
    assert spec["asset"]["external_files"] == []
    asset = ph.load_urdf(path, gravity=spec["gravity_m_s2"])
    assert list(asset.joint_names) == spec["asset"]["joint_order"] == ["yaw", "slide"]
    assert asset.root_link == "base"
    assert list(asset.effort_limit) == spec["effort_limit"] == [12, 8]
    assert (spec["world"], spec["robot_body"]) == (17, 1)
    assert (spec["backend"], spec["precision"]) == ("host", "float64")
    assert spec["feedforward_units"] == ["N m", "N"]
    assert spec["cases"] == {"weak": [0.1, 0.2], "limit": [1, 2]}
    assert spec["dt_s"] == 0.001
    assert spec["max_attempts"] == 1000


def check_reference(live, route, case):
    with gzip.open(HERE / "reference" / f"{case}-{route}.json.gz", "rt", encoding="utf-8") as f:
        saved = json.load(f)
    assert saved.keys() == live.keys()
    assert saved["route"] == live["route"] == route
    assert saved["case"] == live["case"] == case
    assert live["accepted"] == saved["accepted"]
    assert live["failure"] == saved["failure"]
    frames, history = live["frames"], saved["frames"]
    assert len(frames) == len(history)
    assert [row["tick"] for row in frames] == [row["tick"] for row in history]
    for field in ("time_s", "q", "v", "drive_effort", "contact_effort"):
        actual = np.array([row[field] for row in frames])
        reference = np.array([row[field] for row in history])
        assert np.isfinite(actual).all() and np.isfinite(reference).all()
        np.testing.assert_allclose(actual, reference, atol=1e-10, rtol=1e-8, err_msg=field)


@pytest.mark.parametrize("case", ["weak", "limit"])
def test_host_routes_match_at_every_publication(case):
    direct, compiled = (capture(route, case) for route in ("direct", "compiled"))
    assert direct["accepted"] == compiled["accepted"]
    assert direct["frames"] == compiled["frames"]
    for route, trace in (("direct", direct), ("compiled", compiled)):
        check_reference(trace, route, case)
    frames = direct["frames"]
    assert frames[0]["q"] == frames[0]["v"] == [0.0, 0.0]
    assert [row["tick"] for row in frames] == list(range(len(frames)))
    if case == "weak":
        assert direct["failure"] is compiled["failure"] is None
        assert direct["accepted"] == [True] * 1000
        assert frames[-1]["time_s"] == pytest.approx(1.0, abs=1e-12, rel=0)
        np.testing.assert_allclose(frames[-1]["q"], [0.01746540, 0.02783448], atol=5e-9, rtol=0)
    else:
        assert direct["accepted"] == [True] * 592 + [False]
        assert frames[-1]["time_s"] == pytest.approx(0.592, abs=1e-12, rel=0)
        assert frames[-1]["q"][1] == pytest.approx(0.24975758, abs=5e-9, rel=0)
        assert direct["failure"]["attempt"] == compiled["failure"]["attempt"] == 593
        assert direct["failure"]["type"] == "ValueError"
        assert compiled["failure"]["type"] == "PhysicsStepFailure"
        assert compiled["failure"]["cause"] == direct["failure"]["message"]
        assert compiled["failure"]["accepted_worlds"] == {"17": False}
        assert compiled["failure"]["acceptance_known"] is True
        assert compiled["failure"]["physics_accepted"] is False
        assert compiled["failure"]["needs_reset"] is False
