"""PR05 mass declarations checked against independent closed-form tensors."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from phymeo.sim._rigid import (
    Box,
    ContactMaterial,
    ExplicitMass,
    Plane,
    RigidBody,
    Shape,
    ShapeMass,
    Sphere,
    mass_properties,
    rigid_asset_record,
)


def test_cube_explicit_and_density_match_one_over_150():
    shape = Shape("collision", Box((.2, .2, .2)))
    by_density = mass_properties(RigidBody((shape,), ShapeMass(125.0)))
    explicit = mass_properties(RigidBody((shape,), ExplicitMass(1., inertia_com=np.eye(3) / 150)))
    for actual in (by_density, explicit):
        assert actual.mass == pytest.approx(1.)
        np.testing.assert_array_equal(actual.com, (0., 0., 0.))
        np.testing.assert_allclose(actual.inertia_com, np.eye(3) / 150, rtol=1e-14, atol=0)


def test_offset_two_boxes_parallel_axis_and_display_does_not_duplicate_mass():
    solid = Shape("left", Box((.2, .2, .2)), position=(-.3, 0, 0))
    right = Shape("right", Box((.2, .2, .2)), position=(.1, 0, 0))
    display = Shape("display", Box((.2, .2, .2)), position=(-.3, 0, 0),
                    collision=False, visual=True, mass=False)
    result = mass_properties(RigidBody((solid, right, display), ShapeMass(125)))
    assert result.mass == pytest.approx(2.)
    np.testing.assert_allclose(result.com, (-.1, 0, 0), atol=1e-16)
    np.testing.assert_allclose(result.inertia_com,
                               np.diag([2 / 150, 2 / 150 + .08, 2 / 150 + .08]), atol=1e-16)


def test_rotated_unequal_box_tensor_and_off_diagonal_explicit_data_owned():
    q = (0., 0., np.sin(np.pi / 8), np.cos(np.pi / 8))
    result = mass_properties(RigidBody((Shape("box", Box((1, 2, 3)), orientation=q),), ShapeMass(1)))
    c = np.sqrt(.5)
    rotation = np.array([[c, -c, 0], [c, c, 0], [0, 0, 1]])
    expected = rotation @ np.diag([6.5, 5, 2.5]) @ rotation.T
    np.testing.assert_allclose(result.inertia_com, expected, atol=2e-15)
    tensor = expected.copy()
    declared = ExplicitMass(6, inertia_com=tensor)
    tensor[:] = 999
    np.testing.assert_array_equal(declared.inertia_com, expected)
    with pytest.raises(FrozenInstanceError):
        declared.mass = 10


@pytest.mark.parametrize("make", [
    lambda: Box((0, 1, 1)), lambda: Sphere(float("nan")),
    lambda: ShapeMass(-1), lambda: ExplicitMass(True, inertia_com=np.eye(3)),
    lambda: ExplicitMass(1, inertia_com=np.diag([1, 1, 3])),
    lambda: ExplicitMass(1, inertia_com=[[1, .1, 0], [0, 1, 0], [0, 0, 1]]),
    lambda: RigidBody((Shape("p", Plane()),), ShapeMass(1)),
    lambda: RigidBody((Shape("b", Box((1, 1, 1)), mass=False),), ShapeMass(1)),
    lambda: ContactMaterial(friction=-.1),
])
def test_invalid_or_unsupported_mass_is_rejected(make):
    with pytest.raises((TypeError, ValueError)):
        make()


def test_record_has_free_coordinate_layout_and_role_catalogs():
    body = RigidBody((Shape("s", Sphere(.1)), Shape("v", Box((1, 1, 1)),
                     visual=True, collision=False, mass=False)), ShapeMass(1000))
    record = rigid_asset_record(body, gravity=(0, 0, -9.81))
    assert (record.nq, record.nv, record.nd) == (7, 6, 0)
    assert record.names["collider"] == ("s",)
    assert record.names["visual"] == ("v",)
    fixed = rigid_asset_record(RigidBody((Shape("p", Plane(), mass=False),), fixed=True))
    assert (fixed.nq, fixed.nv, fixed.nd) == (0, 0, 0)
