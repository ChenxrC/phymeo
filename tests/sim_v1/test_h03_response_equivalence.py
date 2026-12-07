"""HV03 public prediction/response/version evidence against the legacy solver.

Only admitted COM-sphere/fixed-horizontal-plane dynamics are compared. The old
Y-up and new Z-up coordinates are related by a proper basis rotation, not by
renaming a box contact or fabricating a load from its geometric gap.
"""

import numpy as np
import pytest

import phymeo as ph
from phymeo import sim

H = 1 / 32
GROUND = .5
# Maps old world/body bases to new world/body bases. Both bodies start at identity
# and have zero spin, so identity orientation remains the same in either basis.
ROTATE = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])


def scene(count=1, *, reverse=False, mode="external", world=17):
    builder = sim.ModelBuilder(world_key=world, gravity=(0, 0, -8))
    plane_body = sim.RigidBody((sim.Shape("ground", sim.Plane(), mass=False),), fixed=True)
    ground = builder.add_body(plane_body, name="ground", base_position=(0, 0, GROUND)) if reverse else None
    radii = np.array([.125, .0625][:count])
    masses = np.array([2., 4.][:count])
    handles = []
    positions = []
    velocities = []
    for i, (radius, mass) in enumerate(zip(radii, masses, strict=True)):
        moment = .4 * mass * radius**2
        body = sim.RigidBody((
            sim.Shape("display", sim.Box((.5, .5, .5)), visual=True, collision=False, mass=False),
            sim.Shape("ball", sim.Sphere(radius)),
            # Unregistered second collider verifies pair routing, not an implicit
            # all-shapes response. It has no mass and contributes no invented load.
            sim.Shape("spare", sim.Sphere(radius), position=(2, 0, 0), mass=False),
        ), sim.ExplicitMass(mass, inertia_com=np.eye(3) * moment))
        position = (float(i), 0., GROUND + radius + 1 / 64)
        velocity = (.25, -.125, -.5)
        handles.append(builder.add_body(body, name=f"ball{i}", base_position=position,
                                        linear_velocity=velocity))
        positions.append(position)
        velocities.append(velocity)
    if ground is None:
        ground = builder.add_body(plane_body, name="ground", base_position=(0, 0, GROUND))
    for handle in handles:
        a = builder.lookup(handle, "collider", "ball")
        b = builder.lookup(ground, "collider", "ground")
        endpoints = (b, a) if reverse else (a, b)
        builder.add_pair(*endpoints, mode=mode)
    model = builder.finalize()
    old_model = ph.RigidBodyModel(1 / masses, (.4 * masses * radii**2)[:, None] * np.ones((1, 3)),
                                 np.array([0., -8., 0.]))
    old_state = ph.RigidBodyState(np.asarray(positions) @ ROTATE, np.tile([0., 0, 0, 1], (count, 1)),
                                np.asarray(velocities) @ ROTATE, np.zeros((count, 3)))
    return model, handles, radii, masses, old_model, old_state


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_public_prediction_step_and_read_match_legacy_same_frame_impulse(count, reverse):
    model, handles, radii, masses, old_model, old_state = scene(count, reverse=reverse)
    old_solver = ph.RigidSpherePlaneSolver(ph.SphereShapes(radii), ph.Plane(height=GROUND))
    inputs = ph.RigidBodyInputs.zeros(count)
    a, b, control = model.state(), model.state(), model.control()
    with sim.RigidHostSolver(model) as solver, sim.CollisionPipeline(model) as pipe:
        contacts = pipe.contacts()
        for step in range(3):
            free = ph.RigidSemiImplicitSolver().step(old_model, old_state, inputs, H)
            expected = old_solver.step(old_model, old_state, inputs, H)
            assert free.report.accepted and expected.report.accepted
            before = solver.observe()
            report = pipe.predict(a, contacts, solver=solver, control=control, dt=H)
            assert report.status == "ok" and contacts.valid and len(contacts.rows) == count
            assert report.phase == "solver_prediction" and report.model_id == model.model_id
            assert report.worlds == (17,) and report.intervals == ((step * H, (step + 1) * H),)
            assert report.stamps == before.stamps
            stamp, = report.stamps
            assert stamp.tick == stamp.epoch == step and stamp.generation == 0
            for row, radius, y in zip(contacts.rows, radii, free.state.position[:, 1], strict=True):
                assert row.gap_m == pytest.approx(y - radius - GROUND, abs=1e-15)
                assert row.normal == (0., 0., 1.)
            # Queries carry geometry, not loads or a new physical publication.
            np.testing.assert_array_equal(solver.observe().joint_q, before.joint_q)
            np.testing.assert_array_equal(solver.observe().contact_effort, before.contact_effort)
            assert solver.diagnostics["response_calls"] == count * step
            receipt = solver.step(a, b, control, H, contacts=contacts)
            assert receipt.accepted == (True,) and receipt.acceptance_known
            assert not contacts.valid and contacts.rows == ()
            committed = receipt.progress[0].stamp
            assert committed.runtime_id == stamp.runtime_id and committed.world_key == stamp.world_key
            assert committed.generation == stamp.generation
            assert committed.tick == committed.epoch == step + 1
            assert receipt.progress[0].start_tick == step and receipt.advanced_dt == (H,)
            observed = b.read(fields=["joint_q", "joint_qd", "contact_effort"], worlds=[17])
            assert observed.stamps == (committed,) and observed.time == ((step + 1) * H,)
            for i, handle in enumerate(handles):
                q, v = model.q_slice(handle), model.v_slice(handle)
                expected_position = ROTATE @ expected.state.position[i]
                expected_velocity = ROTATE @ expected.state.velocity[i]
                expected_impulse = masses[i] * ROTATE @ (expected.state.velocity[i] - free.state.velocity[i])
                np.testing.assert_allclose(observed.joint_q[q][:3], expected_position, rtol=0, atol=2e-14)
                np.testing.assert_array_equal(observed.joint_q[q][3:], [0, 0, 0, 1])
                np.testing.assert_allclose(observed.joint_qd[v][:3], expected_velocity, rtol=0, atol=2e-14)
                np.testing.assert_array_equal(observed.joint_qd[v][3:], [0, 0, 0])
                np.testing.assert_allclose(observed.contact_effort[v][:3] * H, expected_impulse, rtol=0, atol=2e-13)
                np.testing.assert_allclose(observed.contact_effort[v][3:], [0, 0, 0], rtol=0, atol=1e-13)
            for evidence in receipt.diagnostics["rigid_contacts"]:
                assert evidence["response_owner"] == "solve_contact_impulses"
                assert evidence["detection_owner"] == "external-packet"
                np.testing.assert_array_equal(np.asarray(evidence["force_on_first"]) + evidence["force_on_second"], [0, 0, 0])
            assert solver.diagnostics["query_calls"] == solver.diagnostics["response_calls"] == count * (step + 1)
            a, b, old_state = b, a, expected.state


def test_runtime_generation_epoch_interval_and_workspace_fail_closed():
    model, *_ = scene()
    equivalent, *_ = scene()
    assert model.physical_fingerprint == equivalent.physical_fingerprint
    a, b, control = model.state(), model.state(), model.control()
    with (sim.RigidHostSolver(model) as owner, sim.RigidHostSolver(model) as other,
          sim.CollisionPipeline(model) as pipe, sim.CollisionPipeline(model) as other_pipe):
        previous, current = pipe.contacts(), pipe.contacts()
        first = pipe.predict(a, previous, solver=owner, control=control, dt=H)
        report = pipe.predict(a, current, solver=owner, control=control, dt=H)
        assert first.stamps == report.stamps and not previous.valid and current.valid
        for recipient, dt in ((other, H), (owner, 2 * H)):
            before = recipient.observe()
            source = model.state() if recipient is other else a
            receipt = recipient.step(source, b, control, dt, contacts=current)
            assert receipt.status is sim.StepStatus.REJECTED and receipt.reset_required == (False,)
            assert recipient.diagnostics["response_calls"] == 0
            np.testing.assert_array_equal(recipient.observe().joint_q, before.joint_q)
            assert b.stamps == () and current.valid
        assert owner.step(a, b, control, H, contacts=current).accepted == (True,)
        committed = b.stamps
        # Old source-state query clears the output before failing authority checks.
        pipe.predict(b, current, solver=owner, control=control, dt=H)
        with pytest.raises(ValueError, match="current authorized"):
            pipe.predict(a, current, solver=owner, control=control, dt=H)
        assert current.report is None and not current.valid
        pipe.predict(b, current, solver=owner, control=control, dt=H)
        with pytest.raises(ValueError, match="E_WORKSPACE"):
            other_pipe.predict(b, current, solver=owner, control=control, dt=H)
        assert not current.valid and current.report is None
        pipe.predict(b, current, solver=owner, control=control, dt=H)
        with pytest.raises(ValueError, match="E_MODEL"):
            pipe.predict(equivalent.state(), current, solver=owner, control=equivalent.control(), dt=H)
        assert not current.valid and current.report is None
        pipe.predict(b, current, solver=owner, control=control, dt=H)
        fresh = owner.reset()
        assert not current.valid and fresh.stamps[0].generation == committed[0].generation + 1
        reset_out = model.state()
        rejected = owner.step(fresh, reset_out, control, H, contacts=current)
        assert rejected.accepted == (False,) and owner.diagnostics["response_calls"] == 1
        report = pipe.predict(fresh, current, solver=owner, control=control, dt=H)
        assert report.stamps == fresh.stamps and report.stamps[0].tick == report.stamps[0].epoch == 0
        assert owner.step(fresh, reset_out, control, H, contacts=current).accepted == (True,)


@pytest.mark.parametrize("capacity", [0, 1])
def test_public_prediction_capacity_never_truncates_two_physical_contacts(capacity):
    model, *_ = scene(2)
    a, b, control = model.state(), model.state(), model.control()
    with (sim.RigidHostSolver(model) as solver,
          sim.CollisionPipeline(model, limits=sim.ContactBufferLimits(contacts=capacity)) as pipe):
        out = pipe.contacts()
        report = pipe.predict(a, out, solver=solver, control=control, dt=H)
        assert report.status == "capacity_exceeded" and report.required_contacts == 2
        assert report.overflow == ((17, "contacts"),) and out.rows == () and not out.valid
        receipt = solver.step(a, b, control, H, contacts=out)
        assert receipt.accepted == (False,) and solver.diagnostics["response_calls"] == 0
        assert b.stamps == () and solver.observe().stamps[0].tick == 0


@pytest.mark.parametrize("moving,support", [
    (sim.Box((.25, .25, .25)), sim.Plane()),
    (sim.Sphere(.125), sim.Sphere(.125)),
    (sim.Sphere(.125), sim.Box((.25, .25, .25))),
    (sim.Box((.25, .25, .25)), sim.Box((.25, .25, .25))),
])
def test_geometry_support_does_not_invent_an_unsupported_response(moving, support):
    builder = sim.ModelBuilder()
    a = builder.add_body(sim.RigidBody((sim.Shape("moving", moving),), sim.ShapeMass(1)), name="a")
    b = builder.add_body(sim.RigidBody((sim.Shape("support", support, mass=False),), fixed=True), name="b")
    builder.add_pair(builder.lookup(a, "collider", "moving"), builder.lookup(b, "collider", "support"), mode="external")
    model = builder.finalize()
    with pytest.raises(ValueError, match="only sphere-plane response"):
        sim.RigidHostSolver(model)
    assert model.state().stamps == ()
