"""Model, control and publication contract for the public multibody solver."""
import os
from pathlib import Path

import numpy as np
import pytest

from phymeo import sim


def test_frozen_model_shared_by_bindings_and_uncertain_step_requires_reset(tmp_path, monkeypatch):
    pytest.importorskip("tyx")
    pytest.importorskip("mujoco_tyx")
    from tyx.compat import warp as wp

    path = tmp_path / "arm.urdf"
    path.write_bytes((Path(sim.__file__).parent / "arm.urdf").read_bytes())
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_urdf(path, name="arm", actuated_joints=("slide", "yaw"))
    builder.set_drive(arm, kp=(0, 8), kd=(0, 1), effort_limit=(8, 12))
    model = builder.finalize()
    path.unlink()
    control = model.control()
    control.set_joint_targets(arm, q=(0., .5), feedforward=(0., 1.), effort_limit=(8., 2.))
    with wp.use_cpu_mode("cpu_cpp"):
        native = sim.solvers.SolverArticulation(model)
        try:
            tyx = sim.solvers.SolverPhyCore(model)
            assert isinstance(tyx, sim.Solver) and tyx.backend == "mujoco_tyx"
            try:
                arm_out, tyx_out = model.state(), model.state()
                a = native.step(model.state(), arm_out, control, dt=.001)
                b = tyx.step(model.state(), tyx_out, control, dt=.001)
                assert a.status == b.status == sim.StepStatus.ACCEPTED
                np.testing.assert_array_equal(tyx_out.drive_effort, (2., 0.))
                np.testing.assert_allclose(arm_out.joint_qd, tyx_out.joint_qd, rtol=1e-5, atol=1e-7)
                with pytest.raises(ValueError):
                    tyx.step(arm_out, model.state(), control, dt=.001)
                observation = tyx.observe_constraints(tyx_out)
                assert observation.contacts is None and observation.sample_time == 0.
                with pytest.raises(ValueError, match="current accepted step"):
                    tyx.observe_constraints(arm_out)
                advance = tyx._owner.advance
                def fail_after_advance(effort):
                    advance(effort)
                    raise RuntimeError("injected readback failure")
                monkeypatch.setattr(tyx._owner, "advance", fail_after_advance)
                unknown = tyx.step(tyx_out, model.state(), control, dt=.001)
                assert unknown.status == sim.StepStatus.UNKNOWN
                assert unknown.reset_required == (True,)
                with pytest.raises(RuntimeError):
                    tyx.step(tyx_out, model.state(), control, dt=.001)
                with pytest.raises(ValueError, match="current accepted step"):
                    tyx.observe_constraints(tyx_out)
                state = tyx.reset()
                replay = model.state()
                assert all(tyx.step(state, replay, control, dt=.001).accepted)
                np.testing.assert_array_equal(replay.joint_qd, tyx_out.joint_qd)
            finally:
                tyx.close()
        finally:
            native.close()

def test_scalar_mjcf_binding_uses_frozen_model_after_file_removal(tmp_path):
    pytest.importorskip("mujoco_tyx")
    from tyx.compat import warp as wp

    source = Path(__file__).resolve().parents[1] / "reference_newton/robot/arm.mjcf.xml"
    path = tmp_path / "arm.xml"
    path.write_bytes(source.read_bytes())
    builder = sim.ModelBuilder()
    arm = builder.add_mjcf(path, name="arm", actuated_joints=("slide",))
    builder.set_initial_state(arm, q=(.1, .02), qd=(0., .01))
    model = builder.finalize()
    path.unlink()
    with wp.use_cpu_mode("cpu_llvm"), sim.solvers.SolverPhyCore(model) as solver:
        state, out = model.state(), model.state()
        np.testing.assert_array_equal(state.joint_q, (.1, .02))
        assert solver.step(state, out, model.control(), dt=.001).status == sim.StepStatus.ACCEPTED


def test_phycore_rejects_invalid_selection_before_loading_a_backend():
    builder = sim.ModelBuilder()
    builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    cpu = builder.finalize()
    cuda = builder.finalize(device="cuda:0")
    assert cpu.fingerprint == cuda.fingerprint and cpu.build_key != cuda.build_key
    with pytest.raises(ValueError, match="CUDA model"):
        sim.solvers.SolverPhyCore(cpu, use_mujoco_tyx=False)
    with pytest.raises(ValueError, match="payload"):
        sim.solvers.SolverPhyCore(cpu, payload=object())
    with pytest.raises(TypeError, match="bool"):
        sim.solvers.SolverPhyCore(cuda, use_mujoco_tyx="False")
    with pytest.raises(TypeError, match="sort_constraints"):
        sim.solvers.SolverPhyCore(cuda, sort_constraints="False")
    for tyx_model in (cpu, cuda):
        with pytest.raises(ValueError, match="native PhyCore CUDA"):
            sim.solvers.SolverPhyCore(tyx_model, use_mujoco_tyx=True, sort_constraints=True)
    with pytest.raises(ValueError, match="directly"):
        sim.solvers.SolverPhyCore(cuda, execution_options={"sort_constraints": True})
    with pytest.raises(TypeError, match="finalized"):
        sim.solvers.SolverPhyCore(builder)
    with pytest.raises(ValueError, match="dt"):
        sim.solvers.SolverPhyCore(cuda, timestep=0)

@pytest.mark.cuda
def test_same_cuda_model_and_control_switch_engine():
    if not os.environ.get("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("requires native PhyCore CUDA payload")
    pytest.importorskip("tyx")
    builder = sim.ModelBuilder()
    arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"), actuated_joints=("yaw",))
    model = builder.finalize(device="cuda:0")
    control = model.control()
    control.set_joint_targets(arm, feedforward=[2.])
    endpoints = []
    for options, expected in (({}, "phycore_cuda"), ({"use_mujoco_tyx": True}, "mujoco_tyx"),
                              ({"sort_constraints": True}, "phycore_cuda")):
        with sim.solvers.SolverPhyCore(model, **options) as solver:
            assert solver.backend == expected and isinstance(solver, sim.Solver)
            assert solver.sort_constraints is options.get("sort_constraints", False)
            assert solver._owner.runtime.configuration_info()["sort_constraints"] is solver.sort_constraints
            out = model.state()
            result = solver.step(model.state(), out, control, dt=.001)
            assert result.status is sim.StepStatus.ACCEPTED, result.reason
            endpoints.append(out)
        with pytest.raises(RuntimeError, match="closed"):
            solver.step(endpoints[-1], model.state(), control, dt=.001)
    assert endpoints[0].time == endpoints[1].time == (.001,)
    np.testing.assert_allclose(endpoints[0].joint_qd, endpoints[1].joint_qd, atol=2e-7)
    np.testing.assert_allclose(endpoints[0].joint_q, endpoints[1].joint_q, atol=4e-8)
    np.testing.assert_array_equal(endpoints[0].joint_q, endpoints[2].joint_q)
    np.testing.assert_array_equal(endpoints[0].joint_qd, endpoints[2].joint_qd)

@pytest.mark.parametrize("mode", ["cpu_cpp", "cpu_llvm", pytest.param("phycore_cuda", marks=pytest.mark.cuda),
                                  pytest.param("tyx_cuda", marks=pytest.mark.cuda)])
@pytest.mark.tyx
def test_named_external_load_is_held_and_independent_of_drive_limit(mode):
    from contextlib import nullcontext

    tx = pytest.importorskip("tyx")
    from tyx.compat import warp as wp

    cpu = mode.startswith("cpu")
    if not cpu and not tx.cuda.is_available():
        pytest.skip("requires CUDA hardware")
    if mode == "phycore_cuda" and not os.environ.get("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("requires native PhyCore CUDA payload")
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"), actuated_joints=("slide", "yaw"))
    builder.set_drive(arm, kp=0., kd=0., effort_limit=.5)
    model = builder.finalize(device="cpu" if cpu else "cuda:0")
    yaw = model.lookup(arm, "joint", "yaw")
    control = model.control()
    with wp.use_cpu_mode(mode) if cpu else nullcontext():
        with sim.solvers.SolverPhyCore(model, use_mujoco_tyx=mode != "phycore_cuda") as solver:
            def step(state):
                out = model.state()
                result = solver.step(state, out, control, dt=.001)
                assert result.status == sim.StepStatus.ACCEPTED, result.reason
                return out

            control.set_external_joint_effort(yaw, 2.)
            first = step(model.state())
            np.testing.assert_array_equal(first.drive_effort, [0., 0.])
            np.testing.assert_array_equal(solver.observe_constraints(first).generalized_force, [0., 0.])
            assert first.joint_qd[0] > 0.
            assert step(first).joint_qd[0] > first.joint_qd[0]
            # Reset restores the physics; the application still owns its held Control.
            np.testing.assert_array_equal(step(solver.reset()).joint_qd, first.joint_qd)
            control.set_joint_targets(arm, feedforward=(0., 8.))
            mixed = step(solver.reset())
            np.testing.assert_array_equal(mixed.drive_effort, [.5, 0.])
            mixed_load = solver.observe_joint_effort(mixed, yaw)
            assert (mixed_load.external, mixed_load.drive, mixed_load.constraint) == (2., .5, 0.)
            np.testing.assert_allclose(mixed.joint_qd, 1.25 * first.joint_qd, atol=2.e-8)
            control.set_external_joint_effort(yaw, 0.)
            assert solver.observe_joint_effort(mixed, yaw) == mixed_load
            only_drive = step(solver.reset())
            assert solver.observe_joint_effort(only_drive, yaw).external == 0.
            np.testing.assert_allclose(only_drive.joint_qd, .25 * first.joint_qd, atol=2.e-8)
            control.set_external_joint_effort(yaw, 2.)
            control.clear()
            np.testing.assert_array_equal(step(solver.reset()).joint_qd, [0., 0.])

@pytest.mark.tyx
def test_passive_scalar_joint_can_receive_external_load():
    pytest.importorskip("tyx")
    from tyx.compat import warp as wp

    builder = sim.ModelBuilder(gravity=(0., 0., 0.))
    arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"), actuated_joints=("slide",))
    model = builder.finalize()
    control = model.control()
    yaw = model.lookup(arm, "joint", "yaw")
    control.set_external_joint_effort(yaw, 2.)
    held = control.freeze()
    with pytest.raises(ValueError):
        control.set_external_joint_effort(yaw, np.nan)
    assert control.freeze() is held
    with wp.use_cpu_mode("cpu_cpp"), sim.solvers.SolverPhyCore(model) as solver:
        state = model.state()
        control.set_external_joint_effort(yaw, 1.e40)
        assert solver.step(state, model.state(), control, dt=.001).status == sim.StepStatus.REJECTED
        control.set_external_joint_effort(yaw, 2.)
        out = model.state()
        result = solver.step(state, out, control, dt=.001)
        assert result.status == sim.StepStatus.ACCEPTED and out.joint_qd[0] > 0.
        np.testing.assert_array_equal(out.drive_effort, [0., 0.])
    with sim.solvers.SolverArticulation(model) as other:
        with pytest.raises(ValueError, match="external joint effort"):
            other.step(model.state(), model.state(), control, dt=.001)
