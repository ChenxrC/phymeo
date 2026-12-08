"""H08 real device acceptance, including a compiler-blocked new process."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from phymeo.sim._aot import AotDevice, ModelBundle
from phymeo.sim._aot_smoke import inputs, packet, run
from phymeo.sim._publication import KnownRejection


@pytest.mark.tyx
def test_real_export_and_strict_process_1000_steps(tyx_mode, tmp_path):
    if tyx_mode != "cuda":
        pytest.skip("native CUDA AOT validation")
    # Build target is explicit. This fixture's declared device is the RTX4060.
    target = os.environ.get("PHYMEO_AOT_TARGET", "sm_89")
    root = tmp_path / "bundle"
    reference = tmp_path / "reference.json"
    built = run(
        "export",
        bundle_path=root,
        output=reference,
        target=target,
        steps=1000,
        cache_root=tmp_path / "cache",
    )
    output = tmp_path / "consumer.json"
    source = str(Path(__file__).resolve().parents[2] / "src")
    code = "import sys; sys.path.insert(0, sys.argv.pop(1)); from phymeo.sim._aot_smoke import main; main()"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            code,
            source,
            "consume",
            "--bundle",
            str(root),
            "--reference",
            str(reference),
            "--output",
            str(output),
            "--expected-sha256",
            built["manifest_sha256"],
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    consumed = json.loads(output.read_text(encoding="utf-8"))
    assert consumed["all_steps_all_four_fields_bitwise_equal"]
    assert consumed["reset_replay_exact"] and not consumed["imported_tyx"]
    assert consumed["runtime"]["runtime_compilations"] == 0
    assert consumed["runtime"]["submitted_kernels"] == 6000
    assert consumed["closed_runtime"]["owned_device_bytes"] == 0
    bundle = ModelBundle.load(root)
    model, arm = inputs()
    with AotDevice(model, bundle, joint_limits="metadata_only") as device:
        before = device.read_frame()
        other_model, other_arm = inputs()
        with pytest.raises(ValueError, match="model|layout"):
            device.advance(packet(other_model, other_arm, 0), 1 / 1024)
        assert device.read_frame() == before
        with pytest.raises(KnownRejection):
            device.advance(packet(model, arm, 0), 1e20)
        assert device.read_frame() == before and not device.needs_reset
        recovered = device.advance(packet(model, arm, 0), 1 / 1024)
        assert recovered.tick == 1
        assert np.isfinite(recovered.q).all()
    assert device.diagnostics()["owned_device_bytes"] == 0
