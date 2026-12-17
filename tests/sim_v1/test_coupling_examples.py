"""Exercise the example entry points. Vendor binaries require an explicit trusted checkout."""

import os
import runpy
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

from phymeo import actuation as ac

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/coupling"


def run_script(tmp_path, name, *args):
    csv = tmp_path / "trace.csv"
    subprocess.run(
        [sys.executable, str(EXAMPLES / name), *args, "--csv", str(csv)],
        check=True,
        timeout=120,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    data = np.genfromtxt(csv, delimiter=",", names=True)
    assert all(np.isfinite(data[k]).all() for k in data.dtype.names)
    return data


def test_spring_mass(tmp_path):
    data = run_script(tmp_path, "spring_mass.py")
    assert len(data) == 201
    np.testing.assert_allclose(data["time_s"], np.arange(201) / 100)
    np.testing.assert_allclose(
        data["force_N"][1:], 20 * (0.1 - data["position_m"][:-1]) - data["speed_m_s"][:-1]
    )
    np.testing.assert_allclose(np.diff(data["speed_m_s"]), data["force_N"][:-1] * 0.01)


def test_original_six_input_wiring(tmp_path, monkeypatch):
    """Run the six-input branch with a recording test double and two actual slide joints."""
    pytest.importorskip("mujoco")
    calls = []

    class Probe(ac.ExternalBackend):
        capabilities = ac.Capabilities(substepping=True)

        def evaluate(self, inputs, memory, dt):
            assert dt == 50e-6
            assert set(inputs) == {
                "pitchPos_Input",
                "pitchV_Input",
                "liftPos_Input",
                "liftV_Input",
                "liftcmd",
                "pitchcmd",
            }
            calls.append(dict(inputs))
            return ac.ExternalResult({"pitchHyd_force_Output": 11.0, "liftHyd_force_Output": -17.0})

    case = tmp_path / "test_data/Bulldozer-4"
    archive = case / "vendor/modelica/BulldozerHydMacro.mrdf"
    archive.parent.mkdir(parents=True)
    archive.touch()
    xml = case / "models/mechanical/MechanicalPassive.xml"
    xml.parent.mkdir(parents=True)
    xml.write_text("""<mujoco><option gravity="0 0 0"/><worldbody>
        <body><joint type="slide" name="pitchSlide" ref=".15"/><geom size=".01" mass="1"/></body>
        <body pos="1 0 0"><joint type="slide" name="liftSlide" ref=".15"/><geom size=".01" mass="1"/></body>
        </worldbody><actuator><motor joint="pitchSlide"/><motor joint="liftSlide"/></actuator></mujoco>""")
    np.tile(np.array([0.5, -0.25], dtype="<f4"), 8 * 5).tofile(case / "models/commands.f32")
    trace = tmp_path / "trace.csv"
    monkeypatch.setattr(ac, "MRDF", lambda *args, **kw: nullcontext(Probe()))
    monkeypatch.syspath_prepend(str(EXAMPLES))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bulldozer.py",
            str(tmp_path),
            "--method",
            "dmdc",
            "--hydraulics",
            "original",
            "--steps",
            "5",
            "--csv",
            str(trace),
        ],
    )
    runpy.run_path(str(EXAMPLES / "bulldozer.py"), run_name="__main__")
    rows = np.genfromtxt(trace, delimiter=",", names=True)
    assert len(calls) == 4 * 8 * 5
    assert all(c["pitchcmd"] == -0.25 and c["liftcmd"] == 0.5 for c in calls)
    assert all(c == calls[i // 32 * 32] for i, c in enumerate(calls))
    assert calls[-1]["pitchV_Input"] > 0 > calls[-1]["liftV_Input"]
    np.testing.assert_allclose(rows["pitch_applied_N"][:4], 0)
    np.testing.assert_allclose(rows["pitch_applied_N"][4:], -11)
    np.testing.assert_allclose(rows["lift_applied_N"][4:], 17)


@pytest.mark.parametrize("case", ["mrdf", "fmu", "mean", "closure4", "dualwheel"])
def test_legacy_case(tmp_path, case):
    root = os.environ.get("PHYMEO_LEGACY_CASES")
    if not root:
        pytest.skip("set PHYMEO_LEGACY_CASES to a trusted checkout to run vendor models")
    if case in ("mrdf", "fmu"):
        rows = run_script(tmp_path, "robotr3.py", root, "--drive", case)
        assert len(rows) == 24
        for j in range(1, 7):
            np.testing.assert_allclose(rows[f"axis{j}_applied_Nm"][1:], rows[f"axis{j}_Nm"][:-1])
    elif case == "dualwheel":
        rows = run_script(tmp_path, "dualwheel.py", root)
        assert len(rows) == 100
        np.testing.assert_allclose(rows["controller_s"], rows["time_s"] - 0.001, atol=1e-12)
        np.testing.assert_allclose(
            [rows[f"duty{i}"][0] for i in range(1, 11)], [0.5] * 6 + [0.0] * 4
        )
        for axis in ("left_wheel", "right_wheel", "left_hip", "right_hip"):
            np.testing.assert_allclose(rows[f"{axis}_applied_Nm"][1:], rows[f"{axis}_Nm"][:-1])
        assert min(rows["left_normal_N"].max(), rows["right_normal_N"].max()) > 0
        assert np.any(rows["left_iq_A"]) and np.any(rows["right_iq_A"])
    else:
        rows = run_script(tmp_path, "bulldozer.py", root, "--method", case)
        assert len(rows) == 32 * 4
        np.testing.assert_array_equal(rows["world"], np.tile(np.arange(4), 32))
        for axis in ("pitch", "lift"):
            applied = rows[f"{axis}_applied_N"]
            if case == "mean":
                np.testing.assert_allclose(applied, rows[f"{axis}_mean_N"])
            else:
                previous = rows[f"{axis}_end_N"][:-4]
                np.testing.assert_allclose(applied[4:84], previous[:80])
                assert not np.allclose(applied[84:], previous[80:])
    np.testing.assert_allclose(rows["time_s"], rows["drive_s"])
