"""H03/HV03: independently authored old/new public geometry contracts.

No sim private lowering is used to construct the legacy oracle. Contacts remain
geometry; none of these tests labels a box witness as a physical force.
"""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from itertools import product

import numpy as np
import pytest

import phymeo as ph
from phymeo import sim

SIZE = (.5, .25, .25)
RADIUS = .125
CASES = {
    "sphere-plane": ("sphere", "plane", (0, 0, .125), (0, 0, .375), (0, 0, -.5), .5),
    "sphere-sphere": ("sphere", "sphere", (.25, 0, 0), (.75, 0, 0), (-1.5, 0, 0), 1 / 3),
    "box-box": ("box", "box", (.5, 0, 0), (1, 0, 0), (-2, 0, 0), .25),
    "sphere-box": ("sphere", "box", (.375, 0, 0), (.75, 0, 0), (-1.5, 0, 0), .25),
    "box-plane": ("box", "plane", (0, 0, .125), (0, 0, .125), (.25, 0, 0), None),
}


def equal_evidence(actual, expected):
    """Compare full typed evidence, including patches/material IDs and intervals."""
    if is_dataclass(expected):
        assert type(actual) is type(expected)
        for field in fields(expected):
            equal_evidence(getattr(actual, field.name), getattr(expected, field.name))
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, Mapping):
        assert actual.keys() == expected.keys()
        for key in expected:
            equal_evidence(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            equal_evidence(a, b)
    else:
        assert actual == expected


def geometry(kind):
    return {"sphere": sim.Sphere(RADIUS), "box": sim.Box(SIZE), "plane": sim.Plane()}[kind]


def legacy_shape(kind, key, position):
    if kind == "box":
        points = np.asarray(list(product((-.25, .25), (-.125, .125), (-.125, .125))))
        shape = ph.CollisionShape(key, "hull", tuple(range(8)))
    else:
        points = np.zeros((1, 3))
        shape = (ph.CollisionShape(key, "sphere", (0,), radius=RADIUS) if kind == "sphere"
                 else ph.CollisionShape(key, "plane", (0,), normal=(0, 0, 1)))
    return shape, points + np.asarray(position)


def fixture(case, *, swept=False, reverse=False, mode="external", excluded=False):
    left, right, sampled, start, delta, _ = CASES[case]
    position = start if swept else sampled
    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, 0))
    # Visual-only shape intentionally precedes the collider: lookup uses collider
    # ordinals, never the all-shapes catalog ordinal or a guessed body index.
    moving = sim.RigidBody((sim.Shape("display", sim.Box(SIZE), visual=True, collision=False, mass=False),
                           sim.Shape("moving", geometry(left))), sim.ShapeMass(1))
    fixed = sim.RigidBody((sim.Shape("support", geometry(right), mass=False),), fixed=True)
    objects = [("moving", moving, position), ("support", fixed, (0, 0, 0))]
    handles = {}
    for name, body, pose in reversed(objects) if reverse else objects:
        handles[name] = builder.add_body(body, name=name, base_position=pose)
    first = builder.lookup(handles["moving"], "collider", "moving")
    second = builder.lookup(handles["support"], "collider", "support")
    builder.add_pair(first, second, mode=mode, excluded=excluded)
    shapes, paths, moves = [], {}, {}
    for kind, name, pose in ((left, "moving", position), (right, "support", (0, 0, 0))):
        key = ph.CollisionKey(17, handles[name].index, 0)
        shape, points = legacy_shape(kind, key, pose)
        displacement = delta if name == "moving" else (0, 0, 0)
        shapes.append(shape)
        # Dyadic coordinates encode a true translation even in endpoint form.
        # The sim hull route uses RigidTurn; this is an independent representation.
        paths[key] = ph.CollisionMotion(points, points + displacement if swept else None)
        moves[key] = displacement
    omit = ((shapes[0].key, shapes[1].key),) if excluded or mode != "external" else ()
    return builder.finalize(), ph.CollisionModel(tuple(shapes), omit), paths, moves


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("reverse", [False, True])
def test_discrete_geometry_matches_full_legacy_witness_and_material_keys(case, reverse):
    model, legacy, paths, _ = fixture(case, reverse=reverse)
    policy = ph.CollisionPolicy()
    with ph.CollisionWorkspace(legacy) as old, sim.CollisionPipeline(model) as pipe:
        expected = ph.compact_contacts(ph.detect(legacy, paths, policy, old))
        state, out = model.state(), pipe.contacts()
        report = pipe.collide(state, out)
        assert report.status == "ok" and out.valid and report.required_contacts == 1
        assert report.model_id == model.model_id and report.worlds == (17,)
        assert report.stamps == () and report.intervals == ((0., 0.),)
        equal_evidence(report.buffers[0], expected)
        row, = out.rows
        assert row.witness is not None and abs(row.witness.gap_m) < 1e-12
        assert row.first.body != row.second.body and row.first.shape == row.second.shape == 0
        assert state.stamps == () and state.contact_effort is None


@pytest.mark.parametrize("case", [name for name in CASES if name != "box-plane"])
@pytest.mark.parametrize("reverse", [False, True])
def test_explicit_translation_sweep_matches_legacy_and_keeps_time_bracket(case, reverse):
    model, legacy, paths, moves = fixture(case, swept=True, reverse=reverse)
    with ph.CollisionWorkspace(legacy) as old, sim.CollisionPipeline(model, mode="sweep") as pipe:
        expected = ph.compact_contacts(ph.detect(legacy, paths, ph.CollisionPolicy(), old))
        out = pipe.contacts()
        report = pipe.collide(model.state(), out, motion=sim.TranslationSweep(.25, moves))
        assert report.status == "ok" and out.valid and report.phase == "sweep"
        equal_evidence(report.buffers[0], expected)
        row, = out.rows
        assert row.status == "hit" and row.sweep is not None
        low, high = row.sweep.first_t
        assert low <= CASES[case][-1] <= high
        assert report.intervals == ((0, .25),) and high - low < 1e-4


def test_box_plane_sweep_preserves_unsupported_evidence_without_discrete_downgrade():
    model, legacy, paths, moves = fixture("box-plane", swept=True)
    with ph.CollisionWorkspace(legacy) as old, sim.CollisionPipeline(model, mode="sweep") as pipe:
        out = pipe.contacts()
        stationary = sim.TranslationSweep(.25, dict.fromkeys(pipe.keys, (0, 0, 0)))
        assert pipe.collide(model.state(), out, motion=stationary).status == "ok" and out.valid
        expected = ph.compact_contacts(ph.detect(legacy, paths, ph.CollisionPolicy(), old))
        report = pipe.collide(model.state(), out, motion=sim.TranslationSweep(.25, moves))
        assert report.status == "unresolved" and not out.valid and out.rows == ()
        equal_evidence(report.buffers[0], expected)
        diagnostic, = report.buffers[0].diagnostics
        assert diagnostic.status == "unsupported" and diagnostic.reason == "plane_hull_motion_or_rounding"
        # A geometric witness does not grant a box a sphere response implementation.
        with pytest.raises(ValueError, match="only sphere-plane response"):
            sim.RigidHostSolver(model)


def test_diagnostic_capacity_preserves_required_count_without_false_clear_result():
    model, legacy, paths, moves = fixture("box-plane", swept=True)
    limits = ph.ContactBufferLimits(diagnostics=0)
    with (ph.CollisionWorkspace(legacy) as old,
          sim.CollisionPipeline(model, mode="sweep", limits=limits) as pipe):
        expected = ph.compact_contacts(ph.detect(legacy, paths, ph.CollisionPolicy(), old), limits)
        out = pipe.contacts()
        report = pipe.collide(model.state(), out, motion=sim.TranslationSweep(.25, moves))
        equal_evidence(report.buffers[0], expected)
        assert report.status == "capacity_exceeded" and report.overflow == ((17, "diagnostics"),)
        assert report.buffers[0].required_diagnostics == 1 and not out.valid and out.rows == ()


@pytest.mark.parametrize("mode,excluded", [("none", False), ("internal", False), ("external", True)])
def test_pair_routing_matches_legacy_filtering_without_invented_contact(mode, excluded):
    model, legacy, paths, _ = fixture("sphere-plane", mode=mode, excluded=excluded)
    with ph.CollisionWorkspace(legacy) as old, sim.CollisionPipeline(model) as pipe:
        expected = ph.compact_contacts(ph.detect(legacy, paths, ph.CollisionPolicy(), old))
        out = pipe.contacts()
        report = pipe.collide(model.state(), out)
        equal_evidence(report.buffers[0], expected)
        assert out.valid and out.rows == () and report.required_contacts == 0


@pytest.mark.parametrize("candidates,contacts", [(0, 2), (2, 0)])
def test_capacity_matches_legacy_and_never_truncates(candidates, contacts):
    model, legacy, paths, _ = fixture("box-plane")
    policy = ph.CollisionPolicy(candidate_capacity=candidates)
    limits = ph.ContactBufferLimits(contacts=contacts)
    with (ph.CollisionWorkspace(legacy) as old,
          sim.CollisionPipeline(model, policy=policy, limits=limits) as pipe):
        expected = ph.compact_contacts(ph.detect(legacy, paths, policy, old), limits)
        out = pipe.contacts()
        report = pipe.collide(model.state(), out)
        equal_evidence(report.buffers[0], expected)
        assert report.status == "capacity_exceeded" and not out.valid and out.rows == ()
        assert report.required_contacts == (None if candidates == 0 else 1)


def test_sweep_owns_source_vectors_and_failed_attempt_clears_previous_output():
    model, _, _, moves = fixture("sphere-plane", swept=True)
    vectors = {key: np.array(value, dtype=float) for key, value in moves.items()}
    motion = sim.TranslationSweep(.25, vectors)
    for value in vectors.values():
        value[:] = 99
        value.shape = (1, 3)
    assert all(type(value) is tuple for value in motion.displacements.values())
    with sim.CollisionPipeline(model, mode="sweep") as pipe:
        out = pipe.contacts()
        assert pipe.collide(model.state(), out, motion=motion).status == "ok" and out.valid
        for missing in (None, {}, sim.TranslationSweep(.25, {})):
            with pytest.raises(ValueError, match="E_MOTION"):
                pipe.collide(model.state(), out, motion=missing)
            assert out.report is None and not out.valid and out.rows == ()
            pipe.collide(model.state(), out, motion=motion)


def test_two_worlds_match_independent_legacy_queries_and_keep_slot_order():
    model, legacy, paths, _ = fixture("sphere-plane")
    handles = {row.handle: replace(row.handle, world=5) for row in model.instances}
    extra = []
    for row in model.instances:
        q = row.q.copy()
        if len(q):
            q[2] += .25  # World 17 touches; world 5 is genuinely separated.
        extra.append(replace(row, handle=handles[row.handle], q=q))
    pair, = model.rigid_pairs
    other_pair = replace(pair, first=replace(pair.first, asset=handles[pair.first.asset]),
                         second=replace(pair.second, asset=handles[pair.second.asset]))
    combined = sim.Model(model.builder_id, (17, 5), (*model.instances, *extra),
                         gravity=model.gravity, rigid_pairs=(pair, other_pair))
    other_shapes, other_paths = [], {}
    for shape in legacy.shapes:
        key = replace(shape.key, world=5)
        other_shapes.append(replace(shape, key=key))
        other_paths[key] = ph.CollisionMotion(paths[shape.key].start + ((0, 0, .25) if shape.kind == "sphere" else (0, 0, 0)))
    references = ((legacy, paths), (ph.CollisionModel(tuple(other_shapes)), other_paths))
    with sim.CollisionPipeline(combined) as pipe:
        out = pipe.contacts()
        report = pipe.collide(combined.state(), out)
        assert report.worlds == (17, 5) and report.required_contacts == 1 and out.valid
        assert report.intervals == ((0., 0.), (0., 0.))
        for buffer, (source, motion) in zip(report.buffers, references, strict=True):
            with ph.CollisionWorkspace(source) as old:
                expected = ph.compact_contacts(ph.detect(source, motion, ph.CollisionPolicy(), old))
            equal_evidence(buffer, expected)
        assert all(row.first.world == row.second.world == 17 for row in out.rows)


@pytest.mark.parametrize("swept", [False, True])
def test_compact_workspace_retains_physical_witness_registrations(swept):
    from phymeo.geometry.compact_contacts import CompactWorldContactWorkspace

    _, model, paths, _ = fixture("sphere-box", swept=swept)
    policy = ph.CollisionPolicy()
    with (ph.CollisionWorkspace(model) as full,
          CompactWorldContactWorkspace(((17, model),)) as compact):
        expected = ph.compact_contacts(ph.detect(model, paths, policy, full))
        actual = compact.detect({17: paths}, {17: policy})[17]
        equal_evidence(actual, expected)
        row, = actual.contacts
        assert tuple(shape.key for shape in row.witness_shapes) == (row.first, row.second)
        assert row.witness_shapes == model.shapes
