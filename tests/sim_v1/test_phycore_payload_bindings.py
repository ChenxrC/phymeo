"""The bundled CUDA Host retains its caller's bindings across a stream change."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from phymeo import sim


@pytest.mark.cuda
def test_bundled_host_owns_runtime_bindings(monkeypatch):
    manifest = os.environ.get("PHYMEO_PHYCORE_SOURCES")
    if not manifest:
        pytest.skip("requires the codedev CUDA payload")
    path = Path(manifest)
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if payload["schema_version"] != 4:
        pytest.skip("requires explicit Host bindings")

    import tyx as tx

    from phymeo._multibody import _binding

    modules = _binding.host_modules()
    monkeypatch.setattr(_binding, "host_modules", lambda: modules)
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    model = builder.finalize(device="cuda:0")
    yaw = model.lookup(arm, "joint", "yaw")
    control = model.control()
    control.set_external_joint_effort(yaw, 2.)
    with sim.solvers.SolverPhyCore(model) as solver:
        runtime = solver._owner.runtime
        assert Path(runtime._native.__file__).samefile(path.parent / payload["native_host"]["path"])
        modules.clear()
        other = tx.CudaStream(device=0)
        try:
            assert runtime.bind_stream(int(other.handle), owner=other)
            out = model.state()
            result = solver.step(model.state(), out, control, dt=.001)
            assert result.status is sim.StepStatus.ACCEPTED, result.reason
            np.testing.assert_allclose(out.joint_qd, [.007398843, -.004161849], atol=1e-7)
        finally:
            runtime.bind_stream()
            other.destroy()
