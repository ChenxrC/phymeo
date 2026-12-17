"""Exercise the optional external solver through the installed Phymeo API."""

import numpy as np
import pytest

from phymeo import MuJoCoTyxSolver, Stepper


def test_external_public_api():
    from typing import get_args, get_type_hints

    import phymeo
    from phymeo.backends.mujoco_tyx import MuJoCoTyxSolver as LegacySolver

    assert LegacySolver is MuJoCoTyxSolver
    for name in ("ArticulationModel", "ArticulationState", "ArticulationInputs",
                 "DeviceArticulationState", "DeviceArticulationInputs", "DeviceStepReport"):
        assert name in phymeo.__all__ and getattr(phymeo, name).__name__ == name
    assert phymeo.DeviceStepReport in get_args(get_type_hints(phymeo.StepResult)["report"])


@pytest.mark.cuda
@pytest.mark.tyx
def test_direct_and_resident_transactions():
    mj = pytest.importorskip("mujoco")
    if mj.__version__ != "3.8.0":
        pytest.skip("external solver profile requires MuJoCo 3.8.0")
    pytest.importorskip("tyx")
    import mujoco_tyx
    model = mj.MjModel.from_xml_string("""
        <mujoco><option timestep=".002"/><worldbody><body>
          <joint name="axis" damping=".1"/><geom type="capsule" fromto="0 0 0 1 0 0" size=".03"/>
        </body></worldbody><actuator><motor joint="axis"/></actuator></mujoco>""")
    actions = np.array([[0.5], [-0.75]], dtype=np.float32)
    with MuJoCoTyxSolver(model, nworld=2, nconmax=8, njmax=32) as solver:
        assert solver._mjw is mujoco_tyx
        gate = Stepper(solver, allow_unmeasured=True)
        dt = solver.model.timestep
        host = solver.initial_state()
        inputs = solver.default_inputs()
        inputs.ctrl[:] = actions
        for _ in range(24):
            result = gate.step(solver.model, host, inputs, dt)
            assert result.report.accepted
            host = result.state
        assert host.qvel[0, 0] > 0 > host.qvel[1, 0]

        live = solver.device_state()
        controls = solver.device_inputs()
        with solver._tx.use_stream(live.stream):
            controls.ctrl.assign(actions)
        checkpoint = live.checkpoint()
        denied = Stepper(solver).step(solver.model, live, controls, dt)
        assert not denied.report.accepted
        for _ in range(6):
            ticket = gate.step_device_frame(solver.model, live, controls, dt, substeps=4)
        assert ticket.report.resolve().accepted
        assert ticket.report.diagnostics()["accepted"] == 24
        observed = live.readback()
        for key in ("qpos", "qvel", "time", "qacc_warmstart"):
            np.testing.assert_array_equal(getattr(observed, key), getattr(host, key))

        frame = solver.device_observations("xpos", "nacon").refresh()
        assert frame.status.numpy()[0] == 0
        assert np.isfinite(frame.xpos.numpy()).all()
        assert np.count_nonzero(frame.nacon.numpy()) == 0
        np.testing.assert_array_equal(live.readback().time, observed.time)
        with solver._tx.use_stream(live.stream):
            from tyx.compat import warp as wp

            mask = wp.array([True, False], dtype=wp.bool, device="cuda:0")
        live.restore(checkpoint, mask=mask)
        partial = live.readback()
        for key in ("qpos", "qvel", "time", "qacc_warmstart"):
            np.testing.assert_array_equal(getattr(partial, key)[0], getattr(solver.initial_state(), key)[0])
            np.testing.assert_array_equal(getattr(partial, key)[1], getattr(observed, key)[1])
        live.restore(checkpoint)
        np.testing.assert_array_equal(live.readback().time, solver.initial_state().time)
        with pytest.raises(RuntimeError, match="stale"):
            ticket.report.resolve()
        with solver._tx.use_stream(live.stream):
            controls.ctrl.assign(np.full_like(actions, np.nan))
        rejected = gate.step(solver.model, live, controls, dt)
        assert not rejected.report.resolve().accepted
        np.testing.assert_array_equal(live.readback().qpos, solver.initial_state().qpos)
        live.restore(checkpoint)
        assert gate.step(solver.model, live, controls, dt).report.resolve().accepted
