"""Common robot/cloth publication, real reciprocal loads and complete recovery."""

import numpy as np
import pytest

from phymeo.core.capabilities import SolverFailure
from phymeo.core.robot import RobotInputs
from phymeo.core.scene import SceneInputs, StepSettings
from phymeo.core.state import StepInputs
from phymeo.experiments.convex_tool_transfer import LIMITS, H, build_tool_transfer
from phymeo.sim._coupled_cloth import ClothCoupling, CoupledClothSolver


def setup():
    case = build_tool_transfer()
    declaration = ClothCoupling(case.program, case.initial, world_key=17,
                                effort_limits={"arm": LIMITS},
                                settings=StepSettings(substeps=1, record_substeps=True))
    return case, declaration


def test_real_common_midpoint_and_reciprocal_moment_match_existing_stepper():
    case, declaration = setup()
    model = declaration.model
    with CoupledClothSolver(declaration) as new, case.program.stepper(declaration.settings) as old:
        a, b, control = model.state(), model.state(), model.control()
        old_state = case.initial
        force = np.array([0., 10.])
        control.set_joint_targets(declaration.robots["arm"], feedforward=force)
        for tick in range(4):
            robot_inputs = RobotInputs.zeros(len(force))
            robot_inputs.effort[:] = force
            expected = old.step(old_state, SceneInputs({
                "arm": robot_inputs, "sheet": StepInputs.zeros(len(case.mass))}), H)
            assert expected.report.accepted
            result = new.step(a, b, control, H)
            assert result.accepted == (True,), result.reason
            obs = new.observe()
            assert obs.frame.stamps == b.stamps and obs.frame.time == ((tick + 1) * H,)
            for name, fields in (("arm", ("q", "v")), ("sheet", ("position", "velocity"))):
                for field in fields:
                    np.testing.assert_array_equal(getattr(obs.native.domains[name], field),
                                                   getattr(expected.state.domains[name], field))
            middle = obs.diagnostics["substeps"][0]["hull_tools"]
            sheet_entry = old_state.domains["sheet"]
            midpoint_nodes = sheet_entry.position + (H / 2) * sheet_entry.velocity
            total_force = middle["nodal_force_n"].sum(axis=0)
            total_moment = np.cross(midpoint_nodes, middle["nodal_force_n"]).sum(axis=0)
            for row in middle["contacts"]:
                total_force += row["force_on_tool_n"]
                for site in row["sites"]:
                    f = np.array(site["force_on_tool_n"])
                    total_moment += np.cross(site["applied_tool_point_m"], f)
            np.testing.assert_allclose(total_force, 0., atol=3e-11)
            np.testing.assert_allclose(total_moment, 0., atol=3e-11)
            np.testing.assert_allclose(middle["nodal_force_n"].sum(axis=0) +
                                       sum((r["force_on_tool_n"] for r in middle["contacts"]), np.zeros(3)),
                                       0., atol=3e-11)
            old_state, a, b = expected.state, b, a


@pytest.mark.parametrize("side", ["arm", "sheet"])
def test_either_domain_failure_preserves_complete_confirmation(monkeypatch, side):
    case, declaration = setup()
    with CoupledClothSolver(declaration) as solver:
        m = declaration.model
        a, b, control = m.state(), m.state(), m.control()
        assert solver.step(a, b, control, H).accepted == (True,)
        before = solver.observe()
        original = case.program.accelerations
        def fail(state, *args, **kwargs):
            if side == "arm":
                state.domains[side].q[:] += .001
            else:
                state.domains[side].position[:] += .001
            raise SolverFailure(f"injected {side} candidate failure")
        monkeypatch.setattr(case.program, "accelerations", fail)
        result = solver.step(b, a, control, H)
        assert result.accepted == (False,) and result.reset_required == (False,)
        after = solver.observe()
        np.testing.assert_array_equal(after.frame.joint_q, before.frame.joint_q)
        np.testing.assert_array_equal(after.native.domains["sheet"].position,
                                       before.native.domains["sheet"].position)
        monkeypatch.setattr(case.program, "accelerations", original)
        assert solver.step(b, a, control, H).accepted == (True,)


def test_loaded_checkpoint_restores_all_domains_and_replays_same_step():
    _, declaration = setup()
    with CoupledClothSolver(declaration) as solver:
        m = declaration.model
        a, b, control = m.state(), m.state(), m.control()
        assert solver.step(a, b, control, H).accepted == (True,)
        checkpoint = solver.checkpoint()
        loaded = solver.observe()
        assert len(loaded.diagnostics["substeps"][0]["hull_tools"]["contacts"]) > 0
        assert solver.step(b, a, control, H).accepted == (True,)
        expected = solver.observe()
        restored = solver.restore(checkpoint)
        assert restored.stamps[0].tick == 1 and restored.stamps[0].generation == 1
        np.testing.assert_array_equal(solver.observe().native.domains["sheet"].velocity,
                                       loaded.native.domains["sheet"].velocity)
        with pytest.raises(ValueError):
            solver.step(b, m.state(), control, H)
        assert solver.step(restored, m.state(), control, H).accepted == (True,)
        actual = solver.observe()
        np.testing.assert_array_equal(actual.frame.joint_q, expected.frame.joint_q)
        np.testing.assert_array_equal(actual.native.domains["sheet"].position,
                                       expected.native.domains["sheet"].position)


@pytest.mark.slow
def test_whole_legacy_release_trajectory_uses_same_real_controls():
    from phymeo.experiments.convex_tool_transfer import run_tool_transfer

    case, declaration = setup()
    trace = run_tool_transfer(case)
    assert trace["status"] == "completed"
    with CoupledClothSolver(declaration) as solver:
        m = declaration.model
        a, b, control = m.state(), m.state(), m.control()
        for row in trace["frames"][1:]:
            control.set_joint_targets(declaration.robots["arm"], feedforward=row["motor_n"])
            result = solver.step(a, b, control, H)
            assert result.accepted == (True,), result.reason
            obs = solver.observe()
            np.testing.assert_array_equal(obs.frame.joint_q, row["q"])
            np.testing.assert_array_equal(obs.native.domains["sheet"].position, row["nodes_m"])
            a, b = b, a
        assert trace["events"][-1]["kind"] == "independent_flight"
        assert not solver.observe().diagnostics["substeps"][0]["hull_tools"]["contacts"]


def test_checkpoint_changed_particles_and_invalid_external_load_cannot_publish():
    _, declaration = setup()
    with CoupledClothSolver(declaration) as solver:
        m = declaration.model
        a, b, control = m.state(), m.state(), m.control()
        assert solver.step(a, b, control, H).accepted == (True,)
        before = solver.observe()
        checkpoint = solver.checkpoint()
        checkpoint.native.domains["sheet"].position[0, 0] += .001
        with pytest.raises(ValueError, match="checkpoint contents"):
            solver.restore(checkpoint)
        rejected = solver.step(b, a, control, H, particle_force=np.zeros((1, 3)))
        assert rejected.accepted == (False,) and rejected.reset_required == (False,)
        np.testing.assert_array_equal(solver.observe().native.domains["sheet"].position,
                                       before.native.domains["sheet"].position)
