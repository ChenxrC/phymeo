"""V21/H07 preregistered continuous tangential-contact acceptance.

These are the accepted, pre-run gates for this bounded HOST scene, not numbers
prescribed by the HTML (which requires a convergence trend). No product solver
is changed. The ordinary 4-node soft sheet, rectangular tray and mu=.75 use
their real common midpoint program, for T=1/16 s at h=1/512, h/2 and h/4.

The two prismatic commands are forces in N: horizontal .5 and vertical robot
gravity bias plus .048 kg * 8 m/s^2. On common coarse time samples, each fine
error must be <= .6 * coarse error + its roundoff floor; smooth second-order
midpoint evolution would give about .25. H-vs-H/4 absolute gates are 10 um,
1 mm/s and 1e-5 N s for positions, velocities and accumulated contact impulses.
Floors are 1e-11 m, 1e-10 m/s and 1e-12 N s. Material penetration <=1e-10 m;
the compliant layer's compression is not material penetration. Reciprocal
force/moment gates retain the prior 3e-11 N / N m budget. The independent
momentum identities use 3e-11 N s. No observed failure changes these gates.

Run with pytest -s (and optionally --junitxml) to retain V21_METRICS JSON from
the same execution. Assertion messages retain the failing field and value.
"""

import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass

import numpy as np
import pytest

from phymeo.core.capabilities import SolverFailure
from phymeo.core.scene import StepSettings
from phymeo.dynamics.robot_kinematics import forward_kinematics
from phymeo.experiments.convex_tool_transfer import LIMITS, H, build_tool_transfer
from phymeo.sim._coupled_cloth import ClothCoupling, CoupledClothSolver

STEPS = 32
CHECKPOINT_STEP = 16
RATE = 0.6
GATES = {
    "position_m": (1e-5, 1e-11),
    "velocity_m_s": (1e-3, 1e-10),
    "contact_impulse_ns": (1e-5, 1e-12),
}
FORCE_GATE = 3e-11
MOMENT_GATE = 3e-11
MOMENTUM_GATE = 3e-11
PENETRATION_GATE = 1e-10
TANGENTIAL_IMPULSE_MIN = 1e-6


def _emit(event, values, record_property=None):
    encoded = json.dumps({"event": event, **values}, sort_keys=True, allow_nan=False)
    print("V21_METRICS " + encoded, flush=True)
    if record_property is not None:
        record_property("v21_" + event, encoded)


def _maxabs(value):
    value = np.asarray(value)
    assert np.isfinite(value).all(), "nonfinite V21 physical evidence"
    return float(np.max(np.abs(value), initial=0.0))


def _exact(actual, expected, path="value"):
    """Independent recursive comparison, including all native history/diagnostics."""
    if isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray), path
        assert actual.dtype == expected.dtype, path
        assert np.isfinite(actual).all(), path
        np.testing.assert_array_equal(actual, expected, err_msg=path)
    elif is_dataclass(expected):
        assert type(actual) is type(expected), path
        for field in fields(expected):
            _exact(
                getattr(actual, field.name), getattr(expected, field.name), path + "." + field.name
            )
    elif isinstance(expected, Mapping):
        assert isinstance(actual, Mapping) and actual.keys() == expected.keys(), path
        for key in expected:
            _exact(actual[key], expected[key], path + f"[{key!r}]")
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(expected), path
        for i, (left, right) in enumerate(zip(actual, expected, strict=True)):
            _exact(left, right, path + f"[{i}]")
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def _setup():
    assert H == 1 / 512
    case = build_tool_transfer()
    assert case.grid == (2, 2) and case.footprint == "rectangle" and case.friction == 0.75
    assert case.robot.joint_types == ("prismatic", "prismatic")
    np.testing.assert_array_equal(case.robot.joint_axis, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_array_equal(case.robot.gravity, [0.0, 0.0, -8.0])
    np.testing.assert_allclose(case.mass.sum(), 0.048, rtol=0.0, atol=1e-15)
    # The horizontal slider translates both robot masses; the vertical slider
    # translates only its child mass. No rotational generalized coordinate.
    inertia = np.diag([case.robot.mass.sum(), case.robot.mass[1]])
    gravity_bias = np.array([0.0, case.robot.mass[1] * 8.0])
    np.testing.assert_allclose(case.drive_mass, inertia, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(case.gravity_bias, gravity_bias, rtol=0.0, atol=1e-14)
    command = np.array([0.5, case.gravity_bias[1] + 0.048 * 8.0])
    assert np.all(abs(command) < LIMITS), "this gate requires unsaturated actual forces"
    declaration = ClothCoupling(
        case.program,
        case.initial,
        world_key=17,
        effort_limits={"arm": LIMITS},
        settings=StepSettings(substeps=1, record_substeps=True),
    )
    return case, declaration, command, inertia, gravity_bias


def _control(declaration, command):
    control = declaration.model.control()
    control.set_joint_targets(declaration.robots["arm"], feedforward=command)
    return control


def _clearance(case, q, nodes):
    """Conservative independent material gap for the admitted horizontal tray.

    A linear triangular face reaches its minimum z at a vertex. Subtracting
    the full half-thickness bounds every possible normal thickness projection.
    Keep all vertices well inside the finite rectangular footprint, so an
    infinite support plane cannot stand in for a missed side/edge contact.
    """
    pose = forward_kinematics(case.robot, q)
    np.testing.assert_array_equal(pose.rotation[1], np.eye(3))
    tool = case.local_vertices @ pose.rotation[1].T + pose.position[1]
    half = case.program.surfaces[0].half_thickness_m
    assert all(surface.half_thickness_m == half for surface in case.program.surfaces)
    margins = np.minimum(
        nodes[:, :2] - tool[:, :2].min(axis=0), tool[:, :2].max(axis=0) - nodes[:, :2]
    )
    margin = float(margins.min())
    assert margin > 2 * half, f"finite tray coverage lost: margin={margin} m"
    gap = float((nodes[:, 2] - half - tool[:, 2].max()).min())
    assert np.isfinite(gap)
    return gap, margin


def _step_evidence(case, command, inertia, gravity_bias, before, after, dt):
    old_arm, arm = before.native.domains["arm"], after.native.domains["arm"]
    old_sheet, sheet = before.native.domains["sheet"], after.native.domains["sheet"]
    rows = after.diagnostics["substeps"]
    assert len(rows) == 1 and after.diagnostics["substep_dt_s"] == dt
    assert after.diagnostics["force_time_origin_s"] == before.frame.time[0]
    assert after.diagnostics["force_phase"] == "substep-midpoint"
    hull = rows[0]["hull_tools"]
    assert hull["contacts"], f"lost continuous support at t={after.frame.time[0]} s"
    nodal = np.asarray(hull["nodal_force_n"])
    cloth_force = nodal.sum(axis=0)
    tool_force = sum((row["force_on_tool_n"] for row in hull["contacts"]), np.zeros(3))
    assert cloth_force[2] > 0.0, "contact must carry a real normal load"
    midpoint_nodes = old_sheet.position + (dt / 2) * old_sheet.velocity
    midpoint_q = old_arm.q + (dt / 2) * old_arm.v
    cloth_moment = np.cross(midpoint_nodes, nodal).sum(axis=0)
    tool_moment = sum(
        (
            np.cross(site["applied_tool_point_m"], site["force_on_tool_n"])
            for row in hull["contacts"]
            for site in row["sites"]
        ),
        np.zeros(3),
    )
    # Actual applied impulse versus independent momentum equations, including
    # gravity/motor loads. Internal elastic forces must sum to zero on the sheet.
    cloth_delta = (case.mass[:, None] * (sheet.velocity - old_sheet.velocity)).sum(axis=0)
    robot_delta = inertia @ (arm.v - old_arm.v)
    residuals = {
        "force_residual_n": _maxabs(cloth_force + tool_force),
        "moment_residual_nm": _maxabs(cloth_moment + tool_moment),
        "cloth_momentum_residual_ns": _maxabs(
            cloth_delta - dt * (case.mass.sum() * case.robot.gravity + cloth_force)
        ),
        "robot_momentum_residual_ns": _maxabs(
            robot_delta - dt * (command + hull["efforts"]["arm"] - gravity_bias)
        ),
    }
    for name, gate in (
        ("force_residual_n", FORCE_GATE),
        ("moment_residual_nm", MOMENT_GATE),
        ("cloth_momentum_residual_ns", MOMENTUM_GATE),
        ("robot_momentum_residual_ns", MOMENTUM_GATE),
    ):
        assert residuals[name] <= gate, (
            f"{name}={residuals[name]} > {gate}, t={after.frame.time[0]}"
        )
    clearances = [
        _clearance(case, q, nodes)
        for q, nodes in (
            (old_arm.q, old_sheet.position),
            (midpoint_q, midpoint_nodes),
            (arm.q, sheet.position),
        )
    ]
    gap = min(item[0] for item in clearances)
    penetration = max(0.0, -gap)
    assert penetration <= PENETRATION_GATE, (
        f"material penetration={penetration} m > {PENETRATION_GATE}, t={after.frame.time[0]}"
    )
    np.testing.assert_array_equal(after.frame.drive_effort, command)
    np.testing.assert_array_equal(after.frame.contact_effort, hull["efforts"]["arm"])
    return {
        **residuals,
        "min_gap_m": gap,
        "max_penetration_m": penetration,
        "min_footprint_margin_m": min(item[1] for item in clearances),
        "contact_impulse_ns": dt * np.r_[cloth_force, tool_force],
        "contact_moment_impulse_nms": dt * np.r_[cloth_moment, tool_moment],
        "robot_contact_impulse_ns": dt * np.asarray(hull["efforts"]["arm"]),
    }


def _physical_equal(case, actual, expected):
    # Model/runtime/generation identities may differ across a clean reference
    # owner or an authorized restore. All physical values and physical times may not.
    for field in ("world_keys", "time", "joint_q", "joint_qd", "drive_effort", "contact_effort"):
        _exact(getattr(actual.frame, field), getattr(expected.frame, field), "frame." + field)
    assert actual.frame.stamps[0].tick == expected.frame.stamps[0].tick
    _exact(actual.native, expected.native, "native")
    _exact(actual.diagnostics, expected.diagnostics, "diagnostics")
    for field in ("position", "rotation"):
        left = forward_kinematics(case.robot, actual.native.domains["arm"].q)
        right = forward_kinematics(case.robot, expected.native.domains["arm"].q)
        _exact(getattr(left, field)[1], getattr(right, field)[1], "tool." + field)


def _run(dt, steps):
    case, declaration, command, inertia, bias = _setup()
    with CoupledClothSolver(declaration) as solver:
        a, b, control = (
            declaration.model.state(),
            declaration.model.state(),
            _control(declaration, command),
        )
        observations, evidence = [solver.observe()], []
        impulses = [np.zeros(6)]
        for tick in range(1, steps + 1):
            receipt = solver.step(a, b, control, dt)
            assert receipt.accepted == (True,), f"h={dt}, tick={tick}: {receipt.reason}"
            observed = solver.observe()
            assert observed.frame.time == (tick * dt,) and observed.frame.stamps == b.stamps
            row = _step_evidence(case, command, inertia, bias, observations[-1], observed, dt)
            observations.append(observed)
            evidence.append(row)
            impulses.append(impulses[-1] + row["contact_impulse_ns"])
            a, b = b, a
    impulses = np.asarray(impulses)
    tangential = abs(float(impulses[-1, 0] - impulses[steps // 2, 0]))
    summary = {
        "dt_s": dt,
        "steps": steps,
        "duration_s": steps * dt,
        "command_n": command.tolist(),
        "tail_tangential_impulse_ns": tangential,
        "min_gap_m": min(row["min_gap_m"] for row in evidence),
        "min_footprint_margin_m": min(row["min_footprint_margin_m"] for row in evidence),
    }
    for name in (
        "max_penetration_m",
        "force_residual_n",
        "moment_residual_nm",
        "cloth_momentum_residual_ns",
        "robot_momentum_residual_ns",
    ):
        summary[name] = max(row[name] for row in evidence)
    _emit("trajectory", summary)
    assert tangential > TANGENTIAL_IMPULSE_MIN, (
        f"not a loaded tangential trajectory: {tangential} N s <= {TANGENTIAL_IMPULSE_MIN}"
    )
    return {
        "observations": observations,
        "evidence": evidence,
        "impulses": impulses,
        "summary": summary,
    }


@pytest.fixture(scope="module")
def v21_traces():
    return tuple(_run(H / factor, STEPS * factor) for factor in (1, 2, 4))


def _aligned(trace, stride):
    observations = trace["observations"][::stride]
    return {
        "position_m": np.asarray(
            [
                np.r_[obs.native.domains["arm"].q, obs.native.domains["sheet"].position.ravel()]
                for obs in observations
            ]
        ),
        "velocity_m_s": np.asarray(
            [
                np.r_[obs.native.domains["arm"].v, obs.native.domains["sheet"].velocity.ravel()]
                for obs in observations
            ]
        ),
        "contact_impulse_ns": trace["impulses"][::stride],
    }


@pytest.mark.slow
def test_v21_continuous_load_converges_and_stays_outside_material(v21_traces, record_property):
    coarse, medium, fine = (
        _aligned(trace, factor) for trace, factor in zip(v21_traces, (1, 2, 4), strict=True)
    )
    results = {}
    for field, (absolute_gate, floor) in GATES.items():
        e_coarse = _maxabs(coarse[field] - medium[field])
        e_fine = _maxabs(medium[field] - fine[field])
        absolute = _maxabs(coarse[field] - fine[field])
        results[field] = {
            "h_h2_error": e_coarse,
            "h2_h4_error": e_fine,
            "h_h4_error": absolute,
            "ratio": None if e_coarse == 0 else e_fine / e_coarse,
            "ratio_gate": RATE,
            "roundoff_floor": floor,
            "absolute_gate": absolute_gate,
        }
    _emit(
        "refinement",
        {"fields": results, "trajectories": [t["summary"] for t in v21_traces]},
        record_property,
    )
    for field, values in results.items():
        assert values["h2_h4_error"] <= RATE * values["h_h2_error"] + values["roundoff_floor"], (
            f"{field}: failed preregistered convergence: {values}"
        )
        assert values["h_h4_error"] <= values["absolute_gate"], (
            f"{field}: failed preregistered absolute budget: {values}"
        )


def test_v21_loaded_checkpoint_replays_all_domains_and_impulses(v21_traces, record_property):
    reference = v21_traces[0]
    case, declaration, command, inertia, bias = _setup()
    with CoupledClothSolver(declaration) as solver:
        model = declaration.model
        a, b, control = model.state(), model.state(), _control(declaration, command)
        for tick in range(1, CHECKPOINT_STEP + 1):
            receipt = solver.step(a, b, control, H)
            assert receipt.accepted == (True,), receipt.reason
            _physical_equal(case, solver.observe(), reference["observations"][tick])
            a, b = b, a
        loaded = solver.observe()
        loaded_impulse = abs(float(reference["impulses"][CHECKPOINT_STEP, 0]))
        assert loaded_impulse > TANGENTIAL_IMPULSE_MIN, (
            f"checkpoint tangential impulse={loaded_impulse}"
        )
        assert loaded.native.domains["arm"].q[0] != 0.0
        assert np.any(loaded.native.domains["sheet"].velocity[:, 0] != 0.0)
        assert loaded.diagnostics["substeps"][0]["hull_tools"]["contacts"]
        assert not loaded.native.history and case.program.capabilities.history == "none"
        checkpoint = solver.checkpoint()
        packet_before = control.freeze()
        continuation = []
        for tick in range(CHECKPOINT_STEP + 1, STEPS + 1):
            receipt = solver.step(a, b, control, H)
            assert receipt.accepted == (True,), receipt.reason
            observed = solver.observe()
            _physical_equal(case, observed, reference["observations"][tick])
            continuation.append(observed)
            a, b = b, a
        stale = a
        a = solver.restore(checkpoint)
        _physical_equal(case, solver.observe(), loaded)
        assert a.stamps[0].generation == loaded.frame.stamps[0].generation + 1
        assert a.stamps[0].runtime_id == loaded.frame.stamps[0].runtime_id
        assert a.stamps[0].tick == CHECKPOINT_STEP
        with pytest.raises(ValueError):
            solver.step(stale, model.state(), control, H)
        b = model.state()
        cumulative = reference["impulses"][CHECKPOINT_STEP].copy()
        previous = solver.observe()
        for tick, expected in enumerate(continuation, CHECKPOINT_STEP + 1):
            receipt = solver.step(a, b, control, H)
            assert receipt.accepted == (True,), receipt.reason
            actual = solver.observe()
            _physical_equal(case, actual, expected)
            row = _step_evidence(case, command, inertia, bias, previous, actual, H)
            _exact(row, reference["evidence"][tick - 1], f"replayed step {tick}")
            cumulative += row["contact_impulse_ns"]
            _exact(cumulative, reference["impulses"][tick], f"cumulative impulse at {tick}")
            previous, a, b = actual, b, a
        _exact(control.freeze(), packet_before, "held control")
        _emit(
            "loaded_restore",
            {
                "checkpoint_tick": CHECKPOINT_STEP,
                "replayed_steps": len(continuation),
                "loaded_tangential_impulse_ns": loaded_impulse,
                "new_generation": a.stamps[0].generation,
                "full_native_and_loads_exact": True,
                "final_contact_impulse_ns": cumulative.tolist(),
            },
            record_property,
        )


@pytest.mark.parametrize("side", ["arm", "sheet"])
def test_v21_failure_after_true_exchange_cannot_publish_either_side(
    v21_traces,
    monkeypatch,
    side,
    record_property,
):
    reference = v21_traces[0]
    case, declaration, command, _, _ = _setup()
    with CoupledClothSolver(declaration) as solver:
        model = declaration.model
        a, b, control = model.state(), model.state(), _control(declaration, command)
        for _ in range(CHECKPOINT_STEP):
            receipt = solver.step(a, b, control, H)
            assert receipt.accepted == (True,), receipt.reason
            a, b = b, a
        before, input_before, output_before, packet_before = (
            solver.observe(),
            a.snapshot(),
            b.snapshot(),
            control.freeze(),
        )
        factory = case.program.create_workspace
        reached = []

        def create(*args, **kwargs):
            workspace = factory(*args, **kwargs)
            result = workspace.result

            def fail_after_exchange():
                # result() is after predict(), which has evaluated real entry and
                # midpoint loads and advanced both domains. Do not replace those
                # computations with a pre-solve exception or fabricated reaction.
                candidate = result()
                expected = reference["observations"][CHECKPOINT_STEP + 1]
                _exact(candidate, expected.native, "complete pre-fault candidate")
                _exact(
                    workspace.diagnostics(),
                    expected.diagnostics["substeps"][0],
                    "actual exchanged loads",
                )
                hull = workspace.diagnostics()["hull_tools"]
                assert abs(float(hull["nodal_force_n"][:, 0].sum())) > 0.0
                assert abs(float(hull["efforts"]["arm"][0])) > 0.0
                reached.append(
                    {
                        "cloth_impulse_ns": (H * hull["nodal_force_n"].sum(axis=0)).tolist(),
                        "tool_impulse_ns": (
                            H * sum((r["force_on_tool_n"] for r in hull["contacts"]), np.zeros(3))
                        ).tolist(),
                    }
                )
                if side == "arm":
                    candidate.domains[side].q[:] += 0.001
                    candidate.domains[side].v[:] += 0.001
                else:
                    candidate.domains[side].position[:] += 0.001
                    candidate.domains[side].velocity[:] += 0.001
                raise SolverFailure(f"V21 injected {side} failure after real midpoint exchange")

            workspace.result = fail_after_exchange
            return workspace

        with monkeypatch.context() as scope:
            scope.setattr(case.program, "create_workspace", create)
            rejected = solver.step(a, b, control, H)
        assert len(reached) == 1, "fault must follow exactly one true coupled candidate"
        assert rejected.acceptance_known and rejected.accepted == (False,)
        assert (
            rejected.reset_required == (False,)
            and "after real midpoint exchange" in rejected.reason
        )
        _exact(solver.observe(), before, "complete confirmation after rejection")
        _exact(a.snapshot(), input_before, "input buffer after rejection")
        _exact(b.snapshot(), output_before, "output buffer after rejection")
        _exact(control.freeze(), packet_before, "control after rejection")
        recovered = solver.step(a, b, control, H)
        assert recovered.accepted == (True,), recovered.reason
        _physical_equal(case, solver.observe(), reference["observations"][CHECKPOINT_STEP + 1])
        _emit(
            "post_exchange_failure_" + side,
            {
                "fault_tick": CHECKPOINT_STEP + 1,
                "actual_exchange": reached[0],
                "confirmation_and_controls_exact": True,
                "clean_retry_exact": True,
                "recovered_tick": b.stamps[0].tick,
            },
            record_property,
        )
