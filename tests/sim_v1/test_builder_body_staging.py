"""H01 body/shape authoring, analytic mass, and a real existing HOST response.

These tests do not treat successful mass authoring as arbitrary solver support.
The installed-wheel runner executes the exact original fragment with device=cpu.
"""

from dataclasses import FrozenInstanceError, replace
import importlib.util
from pathlib import Path

import numpy as np
import pytest

import phymeo as ph
from phymeo import sim
from phymeo.sim import _rigid


def properties(model, body):
    return model.instance(body).record.asset.properties


def test_original_body_fragment_runs_without_rewriting_calls():
    path = Path(__file__).with_name("h01") / "run_original.py"
    spec = importlib.util.spec_from_file_location("h01_body_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run_original_body()
    assert result["source_variant"].startswith("verbatim body fragment")
    assert result["device"] == "cpu" and (result["nq"], result["nv"], result["nd"]) == (7, 6, 0)
    assert result["initial_q"] == [0, 0, 1, 0, 0, 0, 1]
    assert result["mass_kg"] == pytest.approx(1)
    assert result["shape_names"] == ["box_collision"]
    np.testing.assert_allclose(result["inertia_com_kg_m2"], np.eye(3) / 150, rtol=1e-14, atol=0)


def test_pose_and_both_box_constructors_own_inputs_and_keep_type_identity():
    xyz, xyzw, half = np.array([1., 2., 3.]), np.array([0., 0., 0., 1.]), np.array([.1, .2, .3])
    pose, box = ph.Pose(xyz, xyzw), ph.Box(half_extents=half)
    xyz[:] = xyzw[:] = half[:] = 99
    assert ph.Pose is sim.Pose and type(box) is sim.Box
    assert pose.position == (1, 2, 3) and pose.rotation_xyzw == (0, 0, 0, 1)
    assert box == ph.Box(size=(.2, .4, .6)) == ph.Box((.2, .4, .6))
    assert box.half_extents == (.1, .2, .3)
    assert replace(box, size=(2, 4, 6)).size == (2, 4, 6)
    with pytest.raises(ValueError, match="exactly one"):
        ph.Box((1, 1, 1), half_extents=(.5, .5, .5))
    with pytest.raises(FrozenInstanceError):
        pose.position = (0, 0, 0)


def test_shape_mass_uses_relative_densities_then_scales_total_mass_and_inertia():
    builder = ph.ModelBuilder()
    body = builder.add_body(name="composite", mass_properties=ph.ShapeMass(target_mass=8))
    builder.add_shape(body, ph.Box((1, 1, 1)), name="left", density=1,
                      pose=ph.Pose((-1, 0, 0)))
    builder.add_shape(body, ph.Box((1, 1, 1)), name="right", density=3,
                      pose=ph.Pose((1, 0, 0)))
    builder.add_shape(body, ph.Box((10, 10, 10)), name="display", visual=True,
                      collision=False, mass=False)
    builder.add_shape(body, ph.Sphere(2), name="collision_copy", mass=False)
    actual = properties(builder.finalize(), body)
    assert actual.mass == 8
    np.testing.assert_allclose(actual.com, [.5, 0, 0], rtol=0, atol=1e-15)
    # Unscaled: M=4, Ixx=4/6, Iyy=Izz=4/6+3. target_mass doubles all moments.
    np.testing.assert_allclose(actual.inertia_com, np.diag([4/3, 22/3, 22/3]), rtol=1e-14, atol=0)


def test_body_density_fallback_and_shape_override_preserve_old_complete_form():
    old = ph.RigidBody((ph.Shape("a", ph.Box((1, 1, 1))),), ph.ShapeMass(2))
    assert old.properties.mass == 2
    builder = ph.ModelBuilder()
    first = builder.add_body(old, name="complete", base_position=(0, 0, 1))
    second = builder.add_body(name="staged", mass_properties=ph.ShapeMass(2))
    builder.add_shape(second, ph.Box((1, 1, 1)), name="fallback")
    builder.add_shape(second, ph.Box((1, 1, 1)), name="override", density=3,
                      pose=ph.Pose((2, 0, 0)))
    model = builder.finalize()
    assert properties(model, first).mass == 2 and properties(model, second).mass == 5
    np.testing.assert_allclose(properties(model, second).com, [1.2, 0, 0])
    assert model.initial_q[2] == 1


def test_failed_freeze_can_be_repaired_without_changing_prior_models_or_handles():
    builder = ph.ModelBuilder(world_key=17)
    body = builder.add_body(name="repair", pose=ph.Pose((0, 0, 1)))
    with pytest.raises(ValueError, match="repair.*Shape"):
        builder.finalize()
    shape = builder.add_shape(body, ph.Box((1, 1, 1)), name="solid")
    with pytest.raises(ValueError, match="repair.*mass|repair.*ExplicitMass"):
        builder.finalize()
    builder.set_mass_properties(body, ph.ShapeMass())
    with pytest.raises(ValueError, match="repair.*density"):
        builder.finalize()
    builder.set_shape_density(shape, 2)
    first = builder.finalize()
    before = first.physical_fingerprint
    assert properties(first, body).mass == 2
    builder.set_shape(shape, geometry=ph.Box((2, 1, 1)), density=3)
    builder.set_mass_properties(body, ph.ShapeMass(target_mass=9))
    builder.set_initial_state(body, q=[1, 2, 3, 0, 0, 0, 1], qd=[1, 0, 0, 0, 0, .5])
    second = builder.finalize()
    assert first.physical_fingerprint == before and properties(first, body).mass == 2
    assert properties(second, body).mass == 9
    np.testing.assert_array_equal(first.initial_q, [0, 0, 1, 0, 0, 0, 1])
    np.testing.assert_array_equal(second.initial_q, [1, 2, 3, 0, 0, 0, 1])
    np.testing.assert_array_equal(second.initial_qd, [1, 0, 0, 0, 0, .5])
    assert first.lookup(body, "shape", "solid") == second.lookup(body, "shape", "solid") == shape
    with pytest.raises(ValueError):
        builder.set_shape(shape, density=-1, geometry=ph.Box((3, 3, 3)))
    assert builder.finalize().physical_fingerprint == second.physical_fingerprint


def test_failed_shape_geometry_mass_range_can_be_corrected():
    builder = ph.ModelBuilder()
    body = builder.add_body(name="range", mass_properties=ph.ShapeMass(1))
    shape = builder.add_shape(body, ph.Box((1e200, 1e200, 1e200)), name="huge")
    with pytest.raises(ValueError, match="range.*finite"):
        builder.finalize()
    builder.set_shape(shape, geometry=ph.Box((1, 1, 1)))
    assert properties(builder.finalize(), body).mass == 1


def test_explicit_mass_takes_precedence_and_composite_inertia_is_cached_at_freeze(monkeypatch):
    builder = ph.ModelBuilder()
    body = builder.add_body(name="explicit", mass_properties=ph.ExplicitMass(
        5, com=(.1, .2, .3), inertia_com=np.diag([2, 3, 4])))
    builder.add_shape(body, ph.Box((1, 1, 1)), name="shape", density=999)
    calls = []
    integrate = _rigid._compute_mass_properties

    def counted(value):
        calls.append(value)
        return integrate(value)

    monkeypatch.setattr(_rigid, "_compute_mass_properties", counted)
    model = builder.finalize()
    assert len(calls) == 1
    actual = properties(model, body)
    assert actual.mass == 5 and actual.com == (.1, .2, .3)
    np.testing.assert_array_equal(actual.inertia_com, np.diag([2, 3, 4]))
    for _ in range(3):
        assert _rigid.mass_properties(model.instance(body).record.asset) == actual
    assert len(calls) == 1


def test_shape_catalog_handles_resolve_to_collision_ordinals_and_real_host_response():
    builder = ph.ModelBuilder(world_key=17, gravity=(0, 0, -10))
    body = builder.add_body(name="sphere", pose=ph.Pose((0, 0, .1001)),
                            mass_properties=ph.ShapeMass(target_mass=1))
    display = builder.add_shape(body, ph.Box((1, 1, 1)), name="display", visual=True,
                                collision=False, mass=False)
    sphere = builder.add_shape(body, ph.Sphere(.1), name="sphere", density=1000)
    fixed = builder.add_body(name="floor", motion="static")
    floor = builder.add_shape(fixed, sim.Plane(), name="plane", mass=False)
    assert sphere.local_index == 1 and floor.local_index == 0
    assert builder.lookup(body, "collider", "sphere").local_index == 0
    with pytest.raises(ValueError, match="non-collision"):
        builder.add_pair(display, floor)
    pair = builder.add_pair(sphere, floor, mode="external")
    assert pair.first.kind == "collider" and pair.first.local_index == 0
    with pytest.raises(ValueError, match="duplicate"):
        builder.add_pair(floor, sphere)
    model = builder.finalize()
    assert model.lookup(body, "shape", "sphere") == sphere
    assert model.nq == 7 and model.nv == 6
    with ph.RigidHostSolver(model) as solver:
        a, out, control = model.state(), model.state(), model.control()
        packet = solver.detect_contacts(a, control, .01)
        assert solver.step(a, out, control, dt=.01, contacts=packet).accepted == (True,)
        assert out.contact_effort[2] > 0 and out.joint_qd[2] == pytest.approx(0)


def test_registration_failures_are_atomic_and_ids_include_staged_and_complete_bodies():
    builder = ph.ModelBuilder(world_key=17)
    with pytest.raises(ValueError, match="E_MOTION"):
        builder.add_body(name="bad", motion="kinematic")
    with pytest.raises(ValueError):
        builder.add_body(name="bad", motion="static", linear_velocity=(1, 0, 0))
    with pytest.raises(ValueError):
        builder.add_body(name="bad", world=True)
    staged = builder.add_body(name="staged", mass_properties=ph.ShapeMass(1))
    assert staged.index == 0
    with pytest.raises(ValueError):
        builder.add_shape(staged, ph.Box((1, 1, 1)), name="bad", density=-1)
    with pytest.raises(ValueError):
        builder.add_shape(staged, sim.Plane(), name="bad")
    shape = builder.add_shape(staged, ph.Box((1, 1, 1)), name="solid")
    assert shape.local_index == 0
    with pytest.raises(ValueError, match="duplicate"):
        builder.add_shape(staged, ph.Box((1, 1, 1)), name="solid")
    complete = builder.add_body(ph.RigidBody((ph.Shape("s", ph.Sphere(.1)),), ph.ShapeMass(1)))
    another = builder.add_body(name="later", motion="static")
    builder.add_shape(another, sim.Plane(), name="p", mass=False)
    assert (complete.index, another.index) == (1, 2)
    assert [row.handle.index for row in builder.finalize().instances] == [0, 1, 2]
    foreign = ph.ModelBuilder().add_body(name="foreign")
    with pytest.raises(ValueError):
        builder.add_shape(foreign, ph.Box((1, 1, 1)), name="foreign")
    forged = sim.SourceHandle(staged, "shape", "solid", 9)
    with pytest.raises(ValueError):
        builder.set_shape_density(forged, 2)


@pytest.mark.parametrize("factory", [
    lambda: ph.Box(half_extents=(0, 1, 1)),
    lambda: ph.Box(half_extents=(1e308, 1, 1)),
    lambda: ph.ShapeMass(target_mass=0),
    lambda: ph.ShapeMass(target_mass=True),
    lambda: ph.ShapeMass(target_mass=float("inf")),
    lambda: ph.Shape("display", ph.Box((1, 1, 1)), mass=False, density=1),
    lambda: ph.Pose(rotation_xyzw=(0, 0, 0, 0)),
])
def test_invalid_extended_declarations_fail_explicitly(factory):
    with pytest.raises((ValueError, TypeError)):
        factory()
