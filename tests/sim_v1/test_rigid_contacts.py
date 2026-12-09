"""Actual old-engine contact response and PR05 packet admission, without mocks."""

from dataclasses import replace

import numpy as np
import pytest

from phymeo.core.rigid import RigidBodyInputs, RigidBodyModel, RigidBodyState
from phymeo.geometry.plane import Plane as OldPlane
from phymeo.geometry.sphere import SphereShapes
from phymeo.sim import ModelBuilder
from phymeo.sim._rigid import (
    Box,
    ContactMaterial,
    Plane,
    RigidBody,
    Shape,
    ShapeMass,
    Sphere,
)
from phymeo.sim._rigid_contact import RigidPair, validate_rigid_pairs
from phymeo.sim._rigid_runtime import RigidHostSolver
from phymeo.solvers.rigid_sphere_plane import RigidSpherePlaneSolver


def fixture(*, mode="internal", excluded=False, material=None, capacity=4, height=.101):
    builder = ModelBuilder(world_key=17, gravity=(0, 0, -10))
    ball = builder.add_body(RigidBody((Shape("ball", Sphere(.1)),),
                                    ShapeMass(3 / (4 * np.pi * .1**3))),
                            name="ball", base_position=(0, 0, height), linear_velocity=(0, 0, -1))
    ground = builder.add_body(RigidBody(
        (Shape("ground", Plane(), mass=False),), fixed=True), name="ground")
    pair = builder.add_pair(builder.lookup(ball, "collider", "ball"),
                            builder.lookup(ground, "collider", "ground"), mode=mode,
                            excluded=excluded, material=material or ContactMaterial())
    model = builder.finalize()
    solver = RigidHostSolver(model, contact_capacity=capacity)
    return model, solver, pair


def test_internal_matches_existing_sphere_plane_solver_and_reports_balanced_force():
    model, solver, _ = fixture()
    a, b, control = model.state(), model.state(), model.control()
    old_model = RigidBodyModel(np.ones(1), np.full((1, 3), .004), np.array([0., -10, 0]))
    old = RigidBodyState(np.array([[0., .101, 0]]), np.array([[0., 0, 0, 1]]),
                         np.array([[0., -1., 0]]), np.zeros((1, 3)))
    expected = RigidSpherePlaneSolver(SphereShapes(np.array([.1])), OldPlane()).step(
        old_model, old, RigidBodyInputs.zeros(1), .01)
    try:
        receipt = solver.step(a, b, control, .01)
        assert receipt.accepted == (True,)
        np.testing.assert_allclose(b.joint_q[2], expected.state.position[0, 1], atol=1e-15)
        np.testing.assert_allclose(b.joint_qd[2], expected.state.velocity[0, 1], atol=1e-14)
        np.testing.assert_allclose(b.contact_effort, [0, 0, 110, 0, 0, 0], atol=1e-12)
        row = receipt.diagnostics["rigid_contacts"][0]
        np.testing.assert_array_equal(np.array(row["force_on_first"]) + row["force_on_second"], 0)
        assert row["response_owner"] == "solve_contact_impulses"
    finally:
        solver.close()


@pytest.mark.parametrize("mode,excluded", [("none", False), ("internal", True)])
def test_disabled_pairs_have_no_query_or_force(mode, excluded):
    model, solver, _ = fixture(mode=mode, excluded=excluded)
    try:
        a, b = model.state(), model.state()
        assert solver.step(a, b, model.control(), .01).accepted == (True,)
        assert b.joint_q[2] < .1
        np.testing.assert_array_equal(b.contact_effort, np.zeros(6))
        assert solver.diagnostics["response_calls"] == 0
    finally:
        solver.close()


def test_external_packet_is_consumed_once_and_invalid_packets_preserve_frames():
    model, solver, _ = fixture(mode="external")
    a, b, c = model.state(), model.state(), model.control()
    try:
        packet = solver.detect_contacts(a, c, .01)
        assert len(packet.contacts) == 1
        before = b.snapshot()
        for invalid in (replace(packet, world_key=18), replace(packet, tick=1),
                        replace(packet, contacts=packet.contacts * 2)):
            result = solver.step(a, b, c, .01, contacts=invalid)
            assert result.accepted == (False,)
            assert result.reset_required == (False,)
            np.testing.assert_array_equal(b.joint_q, before.joint_q)
            assert solver.diagnostics["response_calls"] == 0
        result = solver.step(a, b, c, .01, contacts=packet)
        assert result.accepted == (True,)
        assert solver.diagnostics["response_calls"] == 1
        assert solver.diagnostics["query_calls"] == 1  # The external witness is used, never redetected.
        second = solver.step(b, a, c, .01, contacts=packet)
        assert second.accepted == (False,)
        assert second.diagnostics["rigid_contacts"] == ()
        assert solver.diagnostics["response_calls"] == 1
        assert b.time == (.01,)
    finally:
        solver.close()


def test_capacity_failure_and_reset_invalidate_packet_without_publication():
    model, solver, _ = fixture(mode="external", capacity=0)
    try:
        with pytest.raises(ValueError, match="capacity"):
            solver.detect_contacts(model.state(), model.control(), .01)
        assert solver.diagnostics["response_calls"] == 0
    finally:
        solver.close()
    model, solver, _ = fixture(mode="external")
    try:
        packet = solver.detect_contacts(model.state(), model.control(), .01)
        current = solver.reset()
        assert solver.step(current, model.state(), model.control(), .01, contacts=packet).accepted == (False,)
    finally:
        solver.close()


def test_pair_validation_rejects_forged_source_and_duplicate_order():
    model, solver, pair = fixture()
    solver.close()
    with pytest.raises(ValueError, match="source"):
        validate_rigid_pairs(model.instances, (replace(pair, first=replace(pair.first, local_index=5)),))
    with pytest.raises(ValueError, match="duplicate"):
        validate_rigid_pairs(model.instances, (pair, RigidPair(pair.second, pair.first)))


def test_material_and_unknown_modes_are_never_silently_downgraded():
    with pytest.raises(ValueError, match="material|friction"):
        fixture(material=ContactMaterial(friction=.2))
    with pytest.raises(ValueError, match="mode"):
        fixture(mode="automatic")


def test_box_response_capability_rejected_before_any_step():
    builder = ModelBuilder(world_key=17)
    first = builder.add_body(RigidBody((Shape("box", Box((.2, .2, .2))),), ShapeMass(125)),
                             base_position=(0, 0, .1), name="box")
    second = builder.add_body(RigidBody(
        (Shape("p", Plane(), mass=False),), fixed=True), name="floor")
    builder.add_pair(builder.lookup(first, "collider", "box"), builder.lookup(second, "collider", "p"))
    model = builder.finalize()
    with pytest.raises(ValueError, match="sphere.*plane"):
        RigidHostSolver(model)


def test_external_and_internal_use_the_same_physical_impulse_and_observation():
    internal_model, internal, _ = fixture()
    external_model, external, _ = fixture(mode="external")
    try:
        result = []
        for model, owner in ((internal_model, internal), (external_model, external)):
            a, b, control = model.state(), model.state(), model.control()
            np.testing.assert_array_equal(owner.observe().joint_q, model.initial_q)
            packet = owner.detect_contacts(a, control, .01) if owner is external else None
            receipt = owner.step(a, b, control, .01, contacts=packet)
            assert receipt.accepted == (True,)
            np.testing.assert_array_equal(owner.observe().joint_q, b.joint_q)
            np.testing.assert_array_equal(owner.observe().contact_effort, b.contact_effort)
            result.append((b.joint_q.copy(), b.joint_qd.copy(), b.contact_effort.copy()))
        for actual, expected in zip(result[1], result[0], strict=True):
            np.testing.assert_array_equal(actual, expected)
    finally:
        internal.close()
        external.close()


def test_frozen_pair_policy_cannot_be_overridden_at_runtime():
    model, solver, pair = fixture(excluded=True)
    solver.close()
    with pytest.raises(TypeError, match="pairs"):
        RigidHostSolver(model, pairs=(replace(pair, excluded=False),))


def test_external_query_rejects_old_input_and_foreign_runtime_packet():
    model, solver, _ = fixture(mode="external")
    other = RigidHostSolver(model)
    try:
        a, b, control = model.state(), model.state(), model.control()
        foreign = other.detect_contacts(model.state(), control, .01)
        before = solver.observe()
        rejected = solver.step(a, b, control, .01, contacts=foreign)
        assert rejected.accepted == (False,)
        np.testing.assert_array_equal(solver.observe().joint_q, before.joint_q)
        packet = solver.detect_contacts(a, control, .01)
        assert solver.step(a, b, control, .01, contacts=packet).accepted == (True,)
        with pytest.raises(ValueError, match="current authorized"):
            solver.detect_contacts(a, control, .01)
    finally:
        solver.close()
        other.close()


def test_internal_capacity_rejects_before_any_impulse_and_preserves_confirmation():
    model, solver, _ = fixture(capacity=0)
    try:
        a, b = model.state(), model.state()
        before = solver.observe()
        receipt = solver.step(a, b, model.control(), .01)
        assert receipt.accepted == (False,)
        assert receipt.reset_required == (False,)
        assert solver.diagnostics["response_calls"] == 0
        np.testing.assert_array_equal(solver.observe().joint_q, before.joint_q)
        np.testing.assert_array_equal(b.joint_q, model.initial_q)
    finally:
        solver.close()
