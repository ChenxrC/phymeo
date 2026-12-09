from dataclasses import replace

import numpy as np
import pytest

from phymeo import sim
from phymeo.geometry.compact_contacts import ContactBufferLimits


def scene(*, height=0.25, geometry=None, mode="external"):
    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, 0))
    solid = sim.RigidBody((sim.Shape("solid", geometry or sim.Sphere(0.125)),), sim.ShapeMass(100))
    ball = builder.add_body(
        solid, name="moving", base_position=(0, 0, height), linear_velocity=(0, 0, -1)
    )
    ground = builder.add_body(
        sim.RigidBody((sim.Shape("plane", sim.Plane(), mass=False),), fixed=True), name="ground"
    )
    builder.add_pair(
        builder.lookup(ball, "collider", "solid"),
        builder.lookup(ground, "collider", "plane"),
        mode=mode,
    )
    return builder.finalize()


def test_discrete_and_sweep_expose_different_geometry_and_time():
    model = scene()
    with sim.CollisionPipeline(model) as now, sim.CollisionPipeline(model, mode="sweep") as swept:
        a = model.state()
        out, crossing = now.contacts(), swept.contacts()
        assert not out.valid
        assert now.collide(a, out).required_contacts == 0
        assert out.valid and not out.rows
        dynamic, fixed = swept.keys
        motion = sim.TranslationSweep(0.25, {dynamic: (0, 0, -0.25), fixed: (0, 0, 0)})
        result = swept.collide(a, crossing, motion=motion)
        assert result.required_contacts == 1 and result.intervals == ((0.0, 0.25),)
        (entry,) = crossing.rows
        lo, hi = entry.sweep.first_t
        assert lo <= 0.5 <= hi
        assert (hi - lo) * 0.25 < 1e-6
        assert (entry.first, entry.second) == (dynamic, fixed)
        for invalid in (
            None,
            sim.TranslationSweep(0.25, {dynamic: (0, 0, -0.25)}),
            sim.TranslationSweep(0.25, {dynamic: (0, 0, -0.25), fixed: (0, 0, 1)}),
        ):
            with pytest.raises(ValueError, match="E_MOTION"):
                swept.collide(a, crossing, motion=invalid)
            assert not crossing.valid and not crossing.rows
            swept.collide(a, crossing, motion=motion)
        with pytest.raises(ValueError, match="E_WORKSPACE"):
            now.collide(a, crossing)
        assert not crossing.valid
        with pytest.raises(ValueError, match="E_MODEL"):
            swept.collide(scene().state(), crossing, motion=motion)
        assert not crossing.valid
    assert not out.valid


def test_box_contact_and_two_inhabited_worlds_keep_source_keys_and_shape_witness():
    model = scene(height=0.125, geometry=sim.Box((0.5, 0.25, 0.25)))
    other = {row.handle: replace(row.handle, world=5) for row in model.instances}
    second = [replace(row, handle=other[row.handle]) for row in model.instances]
    (pair,) = model.rigid_pairs
    other_pair = replace(
        pair,
        first=replace(pair.first, asset=other[pair.first.asset]),
        second=replace(pair.second, asset=other[pair.second.asset]),
    )
    combined = sim.Model(
        model.builder_id,
        (17, 5),
        (*model.instances, *second),
        gravity=model.gravity,
        rigid_pairs=(pair, other_pair),
    )
    with sim.CollisionPipeline(combined) as pipe:
        out = pipe.contacts()
        result = pipe.collide(combined.state(), out)
        assert result.worlds == (17, 5) and result.required_contacts == 2
        for world, row in zip(result.worlds, out.rows, strict=True):
            assert row.first.world == row.second.world == world
            assert row.convex is not None and row.witness.gap_m == 0
    with sim.CollisionPipeline(combined, limits=ContactBufferLimits(contacts=0)) as pipe:
        out = pipe.contacts()
        result = pipe.collide(combined.state(), out)
        assert result.overflow == ((17, "contacts"), (5, "contacts"))
        assert result.required_contacts == 2 and not out.valid and not out.rows


@pytest.mark.parametrize("routing", ["none", "internal"])
def test_geometry_external_pipeline_honors_declared_routing(routing):
    model = scene(height=0.125, mode=routing)
    with sim.CollisionPipeline(model) as pipe:
        assert pipe.collide(model.state(), pipe.contacts()).required_contacts == 0


def test_rejected_candidate_and_unsupported_sweep_keep_diagnostics_without_a_load():
    model = scene(height=.125)
    with sim.CollisionPipeline(model, policy=sim.CollisionPolicy(candidate_capacity=0)) as pipe:
        out = pipe.contacts()
        report = pipe.collide(model.state(), out)
        assert report.required_contacts is None and report.overflow == ((17, "candidates"),)
        assert report.buffers[0].required_candidates == 1 and not out.valid
    box = scene(height=.125, geometry=sim.Box((.5, .25, .25)))
    with sim.CollisionPipeline(box, mode="sweep") as pipe:
        out = pipe.contacts()
        body, plane = pipe.keys
        report = pipe.collide(box.state(), out, motion=sim.TranslationSweep(
            .1, {body: (.1, 0, 0), plane: (0, 0, 0)}))
        assert report.status == "unresolved" and not out.valid
        diagnostic, = report.buffers[0].diagnostics
        assert diagnostic.reason == "plane_hull_motion_or_rounding" and out.rows == ()


def test_external_solver_consumes_only_its_own_prediction_once():
    model = scene(height=0.13)
    a, b, control = model.state(), model.state(), model.control()
    with (
        sim.RigidHostSolver(model) as solver,
        sim.RigidHostSolver(model) as other,
        sim.CollisionPipeline(model) as pipe,
    ):
        out = pipe.contacts()
        assert pipe.collide(a, out).required_contacts == 0
        assert not solver.step(a, b, control, 0.02, contacts=out).accepted[0]
        result = pipe.predict(a, out, solver=solver, control=control, dt=0.02)
        assert result.phase == "solver_prediction" and result.intervals == ((0.0, 0.02),)
        assert result.stamps[0].generation == result.stamps[0].epoch == 0
        assert len(out.rows) == 1 and out.rows[0].gap_m < 0
        assert not other.step(model.state(), model.state(), control, 0.02, contacts=out).accepted[0]
        assert solver.step(a, b, control, 0.02, contacts=out).accepted == (True,)
        assert not out.valid
        assert b.contact_effort[2] > 0 and abs(b.joint_qd[2]) < 1e-12
        np.testing.assert_array_equal(solver.observe().joint_qd, b.joint_qd)
        assert solver.diagnostics["response_calls"] == solver.diagnostics["query_calls"] == 1
        assert pipe.collide(b, out).stamps == b.stamps
        pipe.predict(b, out, solver=solver, control=control, dt=0.02)
        fresh = solver.reset()
        assert not out.valid
        assert not solver.step(fresh, model.state(), control, 0.02, contacts=out).accepted[0]


@pytest.mark.parametrize("solver_capacity, output_capacity", [(0, 4), (4, 0)])
def test_prediction_overflow_invalidates_previous_success(solver_capacity, output_capacity):
    model = scene(height=0.25)
    a, b, control = model.state(), model.state(), model.control()
    with (
        sim.RigidHostSolver(model, contact_capacity=solver_capacity) as solver,
        sim.CollisionPipeline(model, limits=ContactBufferLimits(contacts=output_capacity)) as pipe,
    ):
        out = pipe.contacts()
        assert pipe.predict(a, out, solver=solver, control=control, dt=0.01).required_contacts == 0
        assert out.valid
        result = pipe.predict(a, out, solver=solver, control=control, dt=0.25)
        assert result.status == "capacity_exceeded" and result.required_contacts == 1
        assert result.overflow == ((17, "contacts"),) and not out.valid
        assert not solver.step(a, b, control, 0.01, contacts=out).accepted[0]
        assert solver.diagnostics["response_calls"] == 0
