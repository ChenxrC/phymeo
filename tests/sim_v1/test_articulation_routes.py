"""Compare each public physical step with the immutable, independently captured PR00 frames."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from phymeo import sim
from phymeo.sim import arm_host

HERE = Path(__file__).resolve().parent / "pr00"


def setup_arm(case="weak"):
    spec = json.loads((HERE / "inputs.json").read_bytes())
    path = Path(arm_host.__file__).with_name("arm.urdf")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["asset"]["sha256"]
    builder = sim.ModelBuilder(world_key=spec["world"], gravity=spec["gravity_m_s2"])
    arm = builder.add_urdf(path, name="arm")
    builder.set_initial_state(arm, q=spec["q0"], qd=spec["v0"])
    builder.set_drive(arm, **{k: spec[k] for k in ("kp", "kd", "effort_limit")})
    model = builder.finalize()
    control = model.control()
    control.set_joint_targets(arm, q=spec["target_q"], feedforward=spec["cases"][case])
    return model, control


def compare(frame, expected):
    assert frame.world_keys == (17,)
    assert frame.stamps[0].world_key == 17 and frame.stamps[0].tick == expected["tick"]
    assert frame.time == (expected["time_s"],)
    for actual, key in ((frame.joint_q, "q"), (frame.joint_qd, "v"),
                        (frame.drive_effort, "drive_effort"), (frame.contact_effort, "contact_effort")):
        np.testing.assert_allclose(actual, expected[key], atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("route,baseline", [("host_robot", "direct"), ("host_batch", "compiled")])
@pytest.mark.parametrize("case", ["weak", "limit"])
def test_all_public_steps_match_own_legacy_path(route, baseline, case):
    with gzip.open(HERE / "reference" / f"{case}-{baseline}.json.gz", "rt") as f:
        expected = json.load(f)
    model, control = setup_arm(case)
    a, out = model.state(), model.state()
    with sim.solvers.SolverArticulation(model, adapter=route) as solver:
        compare(solver.observe(), expected["frames"][0])
        for i, accepted in enumerate(expected["accepted"], 1):
            previous_out = out.snapshot()
            receipt = solver.step(a, out, control, dt=0.001)
            assert receipt.acceptance_known and receipt.accepted == (accepted,)
            assert receipt.reset_required == (False,)
            if accepted:
                a, out = out, a
                compare(a.snapshot(), expected["frames"][i])
            else:
                assert i == expected["failure"]["attempt"] == 593
                assert receipt.reason
                assert previous_out.stamps == out.stamps
                np.testing.assert_array_equal(previous_out.joint_q, out.joint_q)
                compare(a.snapshot(), expected["frames"][-1])
            compare(solver.observe(), expected["frames"][i if accepted else -1])


def test_unknown_advance_requires_reset_and_old_frames_cannot_be_replayed(monkeypatch):
    model, control = setup_arm()
    a, out = model.state(), model.state()
    with sim.solvers.SolverArticulation(model) as solver:
        advance = solver._backend.advance

        def lose_readback(*args):
            advance(*args)
            raise OSError("lost readback after physical step")

        with monkeypatch.context() as m:
            m.setattr(solver._backend, "advance", lose_readback)
            receipt = solver.step(a, out, control, dt=0.001)
        assert receipt.status is sim.StepStatus.UNKNOWN and receipt.reset_required == (True,)
        assert solver.observe().stamps[0].tick == 0 and out.stamps == ()
        with pytest.raises(RuntimeError):
            solver.step(a, out, control, dt=0.001)
        fresh = solver.reset()
        with pytest.raises(ValueError):
            solver.step(a, out, control, dt=0.001)
        assert solver.step(fresh, out, control, dt=0.001).accepted == (True,)
        assert solver.observe().stamps[0].generation == 1
    with pytest.raises(RuntimeError, match="closed"):
        solver.observe()


@pytest.mark.parametrize("options,code", [
    ({"precision": "float32"}, "E_PRECISION"), ({"require_all": True}, "E_REQUIRE_ALL"),
    ({"contact_mode": "internal"}, "E_CONTACT_MODE")])
def test_unsupported_bind_options_diagnosed_before_step(options, code):
    model, _ = setup_arm()
    with pytest.raises(ValueError, match=code):
        sim.solvers.SolverArticulation(model, options=sim.SolverOptions(**options))
