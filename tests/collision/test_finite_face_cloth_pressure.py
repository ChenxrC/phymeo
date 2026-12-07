"""Independent finite-foundation checks; original V21 inputs and gates are unchanged.

These tests distinguish normalized *whole-material* pressure from the legacy
nearest-support spring. Their analytic values do not call product quadrature.
The original four V21 tests remain the trajectory/loaded-checkpoint/rollback
acceptance gates, rather than being replaced by these static force checks.
"""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

import phymeo as ph
from phymeo.constraints.cloth_material import ClothMaterial
from phymeo.core.scene import fingerprint
from phymeo.dynamics.robot_kinematics import forward_kinematics
from phymeo.solvers.cloth_tool_contact import LinkHullTool

BOX = np.array(list(product((-1 / 4, 1 / 4), (-1 / 4, 1 / 4), (-1 / 8, 1 / 8))))
NODES = np.array([[-1 / 8, -1 / 8, 3 / 16], [1 / 8, -1 / 8, 3 / 16], [0, 1 / 8, 3 / 16]])
RHO, WIDTH, K = 1 / 64, 3 / 32, 128.0
COMPRESSION = WIDTH + RHO - (3 / 16 - 1 / 8)


def _case(
    nodes=None, *, distribution="finite_face_pressure", velocity=None, friction=0.0,
    damping=0.0, angle=0.0, speed=0.0, revolute=False, origin=(0.0, 0.0, 0.0), operator=None,
):
    nodes = NODES.copy() if nodes is None else np.asarray(nodes, dtype=float)
    robot = ph.RobotModel(
        np.array([-1]), ("revolute" if revolute else "prismatic",),
        np.array([origin], dtype=float), np.array([[0.0, 0.0, 0.0, 1.0]]),
        np.array([[0.0, 1.0, 0.0] if revolute else [0.0, 0.0, 1.0]]),
        np.array([2.0]), np.array([[0.04, -0.03, 0.02]]), np.array([[0.2, 0.25, 0.3]]),
        np.zeros(3),
    )
    rs = ph.RobotState(np.array([angle]), np.array([speed]))
    fk = forward_kinematics(robot, rs.q)
    x = nodes @ fk.rotation[0].T + fk.position[0]
    v = np.zeros_like(x) if velocity is None else np.asarray(velocity) @ fk.rotation[0].T
    cloth = ph.ParticleModel(np.ones(3), np.zeros(3))
    scene = ph.SceneModel((
        ph.DomainBinding("sheet", "particles", cloth), ph.DomainBinding("arm", "robot", robot),
    ))
    edges = np.array([[0, 1], [1, 2], [2, 0]])
    material = ClothMaterial(ph.DistanceConstraints(
        edges, np.linalg.norm(x[edges[:, 1]] - x[edges[:, 0]], axis=1), np.full(3, 0.25),
    ))
    surface = ph.TrianglePrismSurface("cloth", "sheet", (0, 1, 2), half_thickness_m=RHO)
    tool = LinkHullTool(
        "tray", "arm", 0, BOX, ph.NormalLayer(WIDTH, K, damping, friction, 0.025),
        load_distribution=distribution,
    )
    program = ph.CompliantClothContactProgram(
        scene, "sheet", material, (surface,), x, (), link_hull_tools=(tool,),
        link_hull_operator=operator,
    )
    state = ph.SceneState({"sheet": ph.ParticleState(x, v), "arm": rs})
    inputs = ph.SceneInputs({"sheet": ph.StepInputs.zeros(3), "arm": ph.RobotInputs.zeros(1)})
    return program, state, inputs


def _normal_force(observation):
    return sum(row["force_n"] for row in observation["contacts"])


def _top_projection_ratio(nodes):
    # Independent physical area ratio. Test fixtures freeze their initial
    # triangle's actual area; finite pressure uses its projection on the tray.
    cross = np.cross(nodes[1] - nodes[0], nodes[2] - nodes[0])
    return abs(cross[2]) / np.linalg.norm(cross)


def test_full_flat_triangle_has_analytic_load_and_all_three_material_nodes():
    program, state, _ = _case()
    observation = program.observe_hull_tools(state)
    (row,) = observation["contacts"]
    assert row["load_distribution"] == "finite_face_pressure"
    assert len(row["sites"]) > 3
    assert sum(site["fraction"] for site in row["sites"]) == pytest.approx(1, abs=2e-14)
    assert row["force_n"] == pytest.approx(K * COMPRESSION, abs=2e-12)
    assert row["potential_j"] == pytest.approx(K * COMPRESSION**2 / 2, abs=2e-14)
    np.testing.assert_allclose(observation["nodal_force_n"], [[0, 0, 2]] * 3, atol=2e-12)
    np.testing.assert_allclose(row["force_on_tool_n"], [0, 0, -6], atol=2e-12)
    for site in row["sites"]:
        assert site["middle_gap_m"] == pytest.approx(1 / 16, abs=2e-14)
        assert len(site["cloth_weights"]) == 3
        assert site["applied_cloth_point_m"] == site["applied_tool_point_m"]


@pytest.mark.parametrize("epsilon", [1e-4, 1e-6, 1e-8])
def test_two_sides_of_nearest_vertex_tie_match_independent_material_moments(epsilon):
    observations = []
    for sign in (-1, 1):
        nodes = NODES.copy()
        nodes[:, 2] += sign * epsilon * np.array([-0.5, 0.5, 0.0])
        program, state, _ = _case(nodes)
        observation = program.observe_hull_tools(state)
        compression = WIDTH + RHO - (nodes[:, 2] - 1 / 8)
        # Uniform triangle moments: E[lambda_i^2]=1/6, E[lambda_i*lambda_j]=1/12.
        expected = K * (compression.sum() + compression) / 12
        expected *= _top_projection_ratio(nodes)
        np.testing.assert_allclose(observation["nodal_force_n"][:, 2], expected, atol=2e-12)
        assert _normal_force(observation) == pytest.approx(
            6 * _top_projection_ratio(nodes), abs=2e-12
        )
        observations.append(observation)
    delta = observations[1]["nodal_force_n"] - observations[0]["nodal_force_n"]
    assert np.max(abs(delta)) == pytest.approx(
        K * epsilon / 12 * _top_projection_ratio(nodes), rel=1e-6, abs=2e-12
    )


def test_loaded_tie_is_continuous_with_nonuniform_velocity_damping_and_friction():
    velocity = np.array([[0.010, 0.002, 0.015], [-0.005, 0.003, -0.010], [0.004, -0.001, 0.005]])
    previous = None
    for epsilon in (1e-4, 1e-6, 1e-8):
        results = []
        for sign in (-1, 1):
            nodes = NODES.copy()
            nodes[:, 2] += sign * epsilon * np.array([-0.5, 0.5, 0.0])
            program, state, _ = _case(nodes, velocity=velocity, damping=6, friction=0.75)
            obs = program.observe_hull_tools(state)
            results.append(
                np.r_[obs["nodal_force_n"].ravel(), obs["contacts"][0]["force_on_tool_n"]]
            )
        difference = np.max(abs(results[1] - results[0]))
        assert 0 < difference < 2 * K * epsilon
        if previous is not None:
            assert difference <= 0.02 * previous + 2e-12
        previous = difference


def test_rotating_tool_reciprocity_common_point_torque_and_real_power():
    velocity = np.array([[0.03, 0.01, -0.02], [-0.02, 0.01, 0.01], [0.01, -0.02, 0.0]])
    program, state, _ = _case(
        velocity=velocity, friction=0.75, damping=6, angle=0.27, speed=0.4,
        revolute=True, origin=(0.3, -0.2, 0.1),
    )
    obs = program.observe_hull_tools(state)
    (row,) = obs["contacts"]
    robot = program.robots["arm"].model
    fk = forward_kinematics(robot, state.domains["arm"].q)
    x, v = state.domains["sheet"].position, state.domains["sheet"].velocity
    node_force = obs["nodal_force_n"]
    force = row["force_on_tool_n"]
    moment = row["torque_about_com_nm"]
    np.testing.assert_allclose(node_force.sum(0) + force, 0, atol=2e-12)
    np.testing.assert_allclose(
        np.cross(x, node_force).sum(0) + moment + np.cross(fk.com_position[0], force),
        0, atol=2e-12,
    )
    expected_tau = fk.axis[0] @ (moment + np.cross(fk.com_position[0] - fk.position[0], force))
    assert obs["efforts"]["arm"][0] == pytest.approx(expected_tau, abs=2e-12)
    assert row["power_w"] == pytest.approx(
        np.sum(node_force * v) + expected_tau * 0.4, abs=2e-12,
    )
    normal = -fk.rotation[0][:, 2]
    for site in row["sites"]:
        point = np.array(site["applied_tool_point_m"])
        assert site["applied_cloth_point_m"] == site["applied_tool_point_m"]
        va = sum(weight * v[i] for i, weight in site["cloth_weights"])
        vb = np.cross(0.4 * fk.axis[0], point - fk.position[0])
        relative = vb - va
        rate = normal @ relative
        magnitude = (
            K * (WIDTH + RHO - site["middle_gap_m"])
            * site["fraction"] * max(0, 1 - 6 * rate)
        )
        tangent = relative - rate * normal
        expected = magnitude * (normal - 0.75 * tangent / max(0.025, np.linalg.norm(tangent)))
        np.testing.assert_allclose(site["force_on_tool_n"], expected, atol=2e-12)


@pytest.mark.parametrize("overlap", [0.05, 0.005, 0.0005, 0.0, -0.0005])
def test_leaving_finite_edge_loses_area_without_rescaling_or_point_fallback(overlap):
    nodes = np.array([
        [0.25 - overlap, 0.0, 3 / 16],
        [0.50 - overlap, -0.1, 3 / 16],
        [0.50 - overlap, 0.1, 3 / 16],
    ])
    program, state, _ = _case(nodes)
    obs = program.observe_hull_tools(state)
    # Similar-triangle area ratio; the spring compression is constant everywhere.
    expected = 6 * (max(0, overlap) / 0.25) ** 2
    assert _normal_force(obs) == pytest.approx(expected, rel=1e-10, abs=2e-12)
    assert obs["nodal_force_n"][:, 2].sum() == pytest.approx(expected, abs=2e-12)
    if overlap <= 0:
        assert not obs["contacts"]
        legacy, old, _ = _case(nodes, distribution="nearest_support")
        # The explicit legacy rounded-edge/point layer remains available.
        assert _normal_force(legacy.observe_hull_tools(old)) > 5


@pytest.mark.parametrize("epsilon", [1e-3, 1e-5, 1e-7, 0.0])
def test_partial_entry_through_layer_boundary_integrates_local_gap(epsilon):
    nodes = NODES.copy()
    nodes[:, 2] = 1 / 8 + WIDTH + RHO + epsilon * np.array([-1.0, 1.0, 1.0])
    program, state, _ = _case(nodes)
    obs = program.observe_hull_tools(state)
    # One quarter of the material area is active; its mean compression is epsilon/3.
    assert _normal_force(obs) == pytest.approx(
        K * epsilon / 12 * _top_projection_ratio(nodes), abs=2e-12
    )


def test_pressure_density_uses_frozen_reference_area_not_current_covered_area():
    program, state, _ = _case()
    state.domains["sheet"].position[:, 0] *= 2
    obs = program.observe_hull_tools(state)
    (row,) = obs["contacts"]
    assert row["reference_area_m2"] == pytest.approx(1 / 32, abs=2e-14)
    assert row["stiffness_pa_per_m"] == pytest.approx(4096, abs=2e-12)
    assert _normal_force(obs) == pytest.approx(12, abs=2e-12)
    assert sum(site["fraction"] for site in row["sites"]) == pytest.approx(2, abs=2e-14)
    np.testing.assert_allclose(obs["nodal_force_n"][:, 2], 4, atol=2e-12)


def test_vertical_material_face_has_one_side_pressure_and_edge_on_face_has_none():
    vertical = np.array([[5 / 16, -0.1, -0.05], [5 / 16, 0.1, -0.05], [5 / 16, 0, 0.05]])
    program, state, _ = _case(vertical)
    obs = program.observe_hull_tools(state)
    (row,) = obs["contacts"]
    assert row["force_n"] == pytest.approx(6, abs=2e-12)
    np.testing.assert_allclose(row["force_on_tool_n"], [-6, 0, 0], atol=2e-12)
    # All projections onto the side lie on its top edge. Its pressure area is
    # exactly zero, while the middle triangle remains strictly outside the core.
    grazing = np.array([[5 / 16, -0.1, 1 / 8], [0.35, -0.1, 1 / 8], [5 / 16, 0.1, 1 / 8]])
    for epsilon in (0.0, 1e-6, -1e-6):
        nodes = grazing.copy()
        nodes[1, 2] += epsilon
        program, state, _ = _case(nodes)
        obs = program.observe_hull_tools(state)
        assert _normal_force(obs) <= 2 * K * abs(epsilon) + 2e-12
        if epsilon == 0:
            assert not obs["contacts"]


def test_material_thickness_and_failed_integration_do_not_publish_query_or_frame(monkeypatch):
    from phymeo.solvers._finite_face_layer import _Facet

    program, state, inputs = _case()
    signature = fingerprint(state)
    with program.hull_tools.workspace() as workspace:
        program.observe_hull_tools(state, _work=workspace)
        confirmed = workspace.last_result

        def fail(*args):
            raise ph.SolverFailure("injected finite material integration failure")

        with monkeypatch.context() as patch:
            patch.setattr(_Facet, "weights", fail)
            with pytest.raises(ph.SolverFailure, match="injected"):
                program.observe_hull_tools(state, _work=workspace)
            assert workspace.last_result is confirmed
            with program.stepper(ph.StepSettings(substeps=1, record_substeps=True)) as stepper:
                output = stepper.step(state, inputs, 1 / 512)
            assert not output.report.accepted and "injected" in output.report.reason
            assert fingerprint(output.state) == signature
        assert fingerprint(state) == signature
        bad = NODES.copy()
        bad[:, 2] = 1 / 8 + RHO / 2
        inside = ph.SceneState({
            "sheet": ph.ParticleState(bad, np.zeros_like(bad)), "arm": state.domains["arm"],
        })
        with pytest.raises(ph.SolverFailure, match="thickness|clearance"):
            program.observe_hull_tools(inside, _work=workspace)
        assert workspace.last_result is confirmed


def test_explicit_selection_and_invalid_models_do_not_change_legacy_registration():
    tool = LinkHullTool("tray", "arm", 0, BOX, ph.NormalLayer(WIDTH, K))
    assert tool.load_distribution == "nearest_support"
    pressure = replace(tool, load_distribution="finite_face_pressure")
    assert fingerprint(tool) != fingerprint(pressure)
    with pytest.raises(ValueError, match="distribution"):
        replace(tool, load_distribution="guessed-shape")


def test_original_positive_width_and_strict_core_clearance_contracts_are_retained():
    with pytest.raises(ValueError, match="calibration"):
        ph.NormalLayer(0.0, K)
    with pytest.raises(ValueError, match="positive"):
        ph.TrianglePrismSurface("cloth", "sheet", (0, 1, 2), half_thickness_m=0.0)
    for middle_gap in (0.0, RHO):
        nodes = NODES.copy()
        nodes[:, 2] = 1 / 8 + middle_gap
        program, state, _ = _case(nodes)
        with pytest.raises(ph.SolverFailure, match="core|thickness|clearance"):
            program.observe_hull_tools(state)


def test_legacy_nearest_support_still_has_the_reproduced_point_switch():
    forces = []
    for sign in (-1, 1):
        nodes = NODES.copy()
        nodes[:, 2] += sign * 1e-8 * np.array([-0.5, 0.5, 0.0])
        program, state, _ = _case(nodes, distribution="nearest_support")
        obs = program.observe_hull_tools(state)
        assert _normal_force(obs) == pytest.approx(K * (COMPRESSION + 0.5e-8), abs=2e-12)
        forces.append(obs["nodal_force_n"])
    assert np.max(abs(forces[1] - forces[0])) > 5.9


def test_finite_pressure_keeps_swept_material_guard_between_clear_endpoints():
    program, first, _ = _case()
    nodes = NODES.copy()
    nodes[:, 2] *= -1
    last = ph.SceneState({
        "sheet": ph.ParticleState(nodes, np.zeros_like(nodes)), "arm": first.domains["arm"],
    })
    assert program.observe_hull_tools(first)["contacts"]
    assert program.observe_hull_tools(last)["contacts"]
    signature = fingerprint((first, last))
    with pytest.raises(ph.SolverFailure, match="clearance"):
        program.hull_tools.check_path(first, last)
    assert fingerprint((first, last)) == signature


@pytest.mark.tyx
def test_selected_pressure_uses_one_real_native_batch_and_matches_host(tyx_mode, tmp_path, monkeypatch):
    nodes = NODES.copy()
    nodes[:, 2] += [0.001, -0.001, 0.0]
    velocity = np.array([[0.01, 0.002, 0.015], [-0.005, 0.003, -0.01], [0.004, -0.001, 0.005]])
    host, state, _ = _case(nodes, velocity=velocity, friction=0.75, damping=6)
    expected = host.observe_hull_tools(state)
    with ph.TyxNormalLayer(tyx_mode, cache_root=tmp_path / "cache") as layer:
        original = layer.evaluate
        captured = []

        def record_and_evaluate(rows):
            captured.append(np.array(rows, copy=True))
            return original(rows)

        monkeypatch.setattr(layer, "evaluate", record_and_evaluate)
        program, state, _ = _case(
            nodes, velocity=velocity, friction=0.75, damping=6, operator=layer
        )
        actual = program.observe_hull_tools(state)
        assert actual["geometry_backend"] == "host" and actual["force_backend"] == tyx_mode
        assert layer.stats()["completed_launches"] == 1
        assert layer.stats()["sites"] == sum(len(row["sites"]) for row in actual["contacts"])
        assert len(captured) == 1
        _assert_regularized_native_response(actual, expected, captured[0])


def _stretched_case(operator=None):
    reference = NODES.copy()
    reference[:, :2] *= 0.1
    velocity = np.tile([0.01, 0.0, -0.02], (3, 1))
    program, state, _ = _case(
        reference, velocity=velocity, friction=0.75, damping=6, operator=operator
    )
    # A real 100x current projected area / frozen reference area. Geometry and
    # nodal velocities are still the actual sampled state, without stepping.
    state.domains["sheet"].position[:] = NODES
    return program, state


def _assert_stretched_physics(observation):
    (row,) = observation["contacts"]
    assert max(site["fraction"] for site in row["sites"]) > 1
    assert sum(site["fraction"] for site in row["sites"]) == pytest.approx(100, abs=2e-12)
    # Independent constant-pressure integral. Closing speed changes the normal
    # load by 1.12; the nonzero regularized tangential speed gives mu*v/slip=.3.
    magnitude = K * COMPRESSION * 100 * (1 + 6 * 0.02)
    force = magnitude * np.array([0.75 * 0.01 / 0.025, 0, -1])
    center = NODES.mean(axis=0)
    com = np.array([0.04, -0.03, 0.02])
    np.testing.assert_allclose(row["force_on_tool_n"], force, rtol=2e-14, atol=5e-10)
    np.testing.assert_allclose(
        row["torque_about_com_nm"], np.cross(center - com, force), rtol=2e-14, atol=5e-10
    )
    np.testing.assert_allclose(
        observation["nodal_force_n"], np.tile(-force / 3, (3, 1)), rtol=2e-14, atol=5e-10
    )
    assert observation["efforts"]["arm"][0] == pytest.approx(force[2], abs=5e-10)
    assert row["power_w"] == pytest.approx(force @ np.array([-0.01, 0, 0.02]), abs=5e-10)


def test_single_site_area_ratio_above_one_has_analytic_damped_friction_wrench():
    program, state = _stretched_case()
    _assert_stretched_physics(program.observe_hull_tools(state))


def _bounded_native(value, expected, budget, units):
    difference = abs(np.asarray(value) - expected)
    assert np.all(difference <= budget), (
        f"native FP32 bound [{units}]: error={difference}, budget={budget}"
    )


def _assert_native_material_maps(actual, host, rows, site_budget_n):
    """Push absolute per-site bounds through the real HOST FP64 maps, including cancellation."""
    (actual_row,), (host_row,) = actual["contacts"], host["contacts"]
    force_budget_n = site_budget_n.sum(axis=0) + 5e-10
    _bounded_native(
        actual_row["force_on_tool_n"], host_row["force_on_tool_n"], force_budget_n, "N"
    )
    torque_budget_nm = np.zeros(3)
    node_budget_n = np.zeros((3, 3))
    for a, h, budget in zip(actual_row["sites"], host_row["sites"], site_budget_n, strict=True):
        assert a["cloth_weights"] == h["cloth_weights"]
        assert a["applied_tool_point_m"] == h["applied_tool_point_m"]
        assert a["fraction"] == h["fraction"]
        x, y, z = abs(np.asarray(h["applied_tool_point_m"]) - [0.04, -0.03, 0.02])
        bx, by, bz = budget
        torque_budget_nm += [y * bz + z * by, z * bx + x * bz, x * by + y * bx]
        for node, weight in h["cloth_weights"]:
            node_budget_n[node] += weight * budget
    _bounded_native(
        actual_row["torque_about_com_nm"], host_row["torque_about_com_nm"],
        torque_budget_nm + 5e-10, "N m",
    )
    _bounded_native(
        actual["nodal_force_n"], host["nodal_force_n"], node_budget_n + 5e-10, "N per node"
    )
    _bounded_native(
        actual["efforts"]["arm"], host["efforts"]["arm"], force_budget_n[2], "N drive"
    )
    power_budget_w = float(np.sum(site_budget_n * abs(rows[:, 3:6]))) + 5e-10
    _bounded_native(actual_row["power_w"], host_row["power_w"], power_budget_w, "W")


def _assert_regularized_native_response(actual, host, rows):
    """Independent signed FP32 intervals, not relative tolerance on a small nodal residual.

    For this fixture n=(0,0,-1), t_z=0 exactly and the slip regularization
    branch is separated from its threshold. All actual force operations reduce
    to signed subtraction/product/division. Expand each result by u/(1-u) times
    its largest endpoint; this contains round-to-nearest FP32 arithmetic, even
    when normal damping or gap subtraction cancels. Packed inputs are exact
    interval endpoints. No device result is used to size the intervals.
    """
    p = np.asarray(rows, dtype=np.float32).astype(np.float64)
    np.testing.assert_array_equal(p[:, :3], np.tile([0, 0, -1], (len(rows), 1)))
    assert np.all(np.hypot(p[:, 3], p[:, 4]) < 0.5 * p[:, 12])
    u = np.finfo(np.float32).eps / 2

    def exact(value):
        value = np.asarray(value, dtype=np.float64)
        return value, value

    def rounded(lo, hi):
        margin = u / (1 - u) * np.maximum(abs(lo), abs(hi))
        return lo - margin, hi + margin

    def subtract(a, b):
        return rounded(a[0] - b[1], a[1] - b[0])

    def multiply(a, b):
        ends = np.array([a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]])
        return rounded(ends.min(axis=0), ends.max(axis=0))

    def positive(a):
        return np.maximum(0, a[0]), np.maximum(0, a[1])

    compression = positive(subtract(exact(p[:, 6]), exact(p[:, 7])))
    damping = positive(subtract(exact(1), multiply(exact(p[:, 10]), exact(-p[:, 5]))))
    magnitude = multiply(multiply(multiply(exact(p[:, 8]), compression), exact(p[:, 9])), damping)
    factor = multiply(exact(p[:, 11]), magnitude)
    force_ranges = []
    for component in (3, 4):
        # scale=slip exactly and denominator=1: the measured branch has a
        # factor-two margin, so rounding the unused sqrt cannot select it.
        value = p[:, component] / p[:, 12]
        quotient = rounded(value, value)
        product_range = multiply(factor, quotient)
        force_ranges.append((-product_range[1], -product_range[0]))
    force_ranges.append((-magnitude[1], -magnitude[0]))
    lo = np.column_stack([r[0] for r in force_ranges])
    hi = np.column_stack([r[1] for r in force_ranges])
    actual_forces = np.array([site["force_on_tool_n"] for site in actual["contacts"][0]["sites"]])
    host_forces = np.array([site["force_on_tool_n"] for site in host["contacts"][0]["sites"]])
    _bounded_native(actual_forces, (lo + hi) / 2, (hi - lo) / 2 + 1e-12, "N per site")
    # Difference from HOST includes input packing and signed interval arithmetic;
    # summation uses absolute site bounds, so cancellation never shrinks a gate.
    budget_n = np.maximum(abs(lo - host_forces), abs(hi - host_forces)) + 1e-12
    _assert_native_material_maps(actual, host, rows, budget_n)


def _assert_fp32_stretched_physics(actual, host, rows):
    """A priori FP32 budget for this axis-aligned, regularized-slip fixture.

    TyxNormalLayer packs its inputs and outputs as FP32, while the material
    maps are HOST FP64. On these rows the dot product is a sign change, the
    dyadic gap subtraction is exact, and tangent z cancels exactly. Damping
    uses at most two rounded operations; magnitude three; tangent x uses one
    division and two multiplications. Thus gamma_8 bounds arithmetic error
    relative to the exact law on *packed* inputs (FMA only removes roundings).
    Input packing error is computed independently, not inferred from output.
    The unitful per-site N bounds are then pushed through linear material and
    moment maps. This is not a relaxed HOST or V21 trajectory tolerance.
    """
    (actual_row,), (host_row,) = actual["contacts"], host["contacts"]
    packed = np.asarray(rows, dtype=np.float32).astype(np.float64)
    np.testing.assert_array_equal(packed[:, :3], np.tile([0, 0, -1], (len(rows), 1)))
    assert np.all(packed[:, 9] == 1), "this fixture must exercise per-site area ratio > 1"
    assert np.all(packed[:, 4] == 0)
    assert np.all(abs(packed[:, 3]) < packed[:, 12])  # fixed regularized-slip branch
    compression = packed[:, 6] - packed[:, 7]
    np.testing.assert_array_equal(compression, np.full(len(rows), COMPRESSION))
    rate = -packed[:, 5]
    damping = 1 - packed[:, 10] * rate
    assert np.all(damping > 1)  # no cancellation in 1 + positive closing-speed term
    magnitude = packed[:, 8] * compression * packed[:, 9] * damping
    packed_ideal = np.column_stack((
        -packed[:, 11] * magnitude * packed[:, 3] / packed[:, 12],
        np.zeros(len(rows)), -magnitude,
    ))
    u = np.finfo(np.float32).eps / 2
    gamma8 = 8 * u / (1 - 8 * u)
    arithmetic_n = gamma8 * abs(packed_ideal) + 1e-12
    host_forces = np.array([site["force_on_tool_n"] for site in host_row["sites"]])
    actual_forces = np.array([site["force_on_tool_n"] for site in actual_row["sites"]])
    site_budget_n = abs(packed_ideal - host_forces) + arithmetic_n
    assert all(site["fraction"] > 1 for site in actual_row["sites"])
    _bounded_native(actual_forces, packed_ideal, arithmetic_n, "N per site")
    _assert_native_material_maps(actual, host, rows, site_budget_n)


@pytest.mark.tyx
def test_native_large_area_ratio_scales_normal_damping_friction_force_and_torque(
    tyx_mode, tmp_path, monkeypatch
):
    host, state = _stretched_case()
    expected = host.observe_hull_tools(state)
    _assert_stretched_physics(expected)
    with ph.TyxNormalLayer(tyx_mode, cache_root=tmp_path / "cache") as layer:
        original = layer.evaluate
        captured = []

        def record_and_evaluate(rows):
            captured.append(np.array(rows, copy=True))
            return original(rows)

        monkeypatch.setattr(layer, "evaluate", record_and_evaluate)
        program, state = _stretched_case(layer)
        actual = program.observe_hull_tools(state)
        assert len(captured) == 1
        _assert_fp32_stretched_physics(actual, expected, captured[0])
        assert layer.stats()["completed_launches"] == 1
