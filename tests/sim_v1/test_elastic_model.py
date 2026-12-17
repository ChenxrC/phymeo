"""Authoring and immutable layout, independent of the execution device."""

import numpy as np
import pytest

from phymeo import sim

MATERIAL = dict(density=1000., young_modulus=32000., poisson_ratio=.3)
TET = np.array([[0, 0, 0], [.1, 0, 0], [0, .1, 0], [0, 0, .1]])
SHEET = np.array([[0, 0, 0], [.1, 0, 0], [0, .1, 0], [.1, .1, 0]])
TRIS = [[0, 1, 2], [1, 3, 2]]


def test_topology_mass_and_atomic_validation():
    b = sim.ModelBuilder()
    for idx in ([[0, 1, 1, 3]], [[0, 1, 2, 4]], [[0, 1, 2, 3], [1, 2, 3, 0]]):
        with pytest.raises(ValueError):
            b.add_soft_mesh(TET, idx, **MATERIAL)
    with pytest.raises(ValueError):
        b.add_soft_mesh(SHEET, [[0, 1, 2, 3]], **MATERIAL)
    with pytest.raises(ValueError):
        b.add_cloth_mesh(SHEET, TRIS, thickness=0, **MATERIAL)
    nodes = b.add_soft_mesh(np.vstack([TET, [0, 0, -.1]]), [[0, 1, 2, 3], [0, 1, 2, 4]], **MATERIAL)
    assert nodes[0].index == 0
    b.add_cloth_mesh(SHEET, TRIS, thickness=.01, **MATERIAL)
    layout = b.finalize().particles
    solid, cloth = layout.meshes
    assert solid.surface.shape == (6, 3)
    assert not any(set(f) == {0, 1, 2} for f in solid.surface)
    np.testing.assert_array_equal(cloth.surface, np.array(TRIS) + 5)
    mass = 1 / layout.model.inverse_mass
    assert mass[:5].sum() == pytest.approx(1/3)
    assert mass[5:].sum() == pytest.approx(.1)
    with pytest.raises(ValueError):
        solid.elements[0, 0] = 42


def test_replicated_hinges_are_local_and_rest_is_immutable():
    b = sim.ModelBuilder()
    x = SHEET.copy()
    x[3, 2] = .01
    with pytest.raises(ValueError, match="flat rest"):
        b.add_cloth_mesh(x, TRIS, thickness=.01, bending_stiffness=.1, **MATERIAL)
    x[3, 2] = 0.
    b.add_cloth_mesh(x, TRIS, thickness=.01, bending_stiffness=.1, **MATERIAL)
    x[:] = 1.
    worlds = sim.ModelBuilder()
    worlds.replicate(b, copy_count=2)
    layout = worlds.finalize(device="cpu").particles
    for offset, sheet in zip((0, 4), layout.meshes, strict=True):
        nodes, gradient, _ = sheet.hinges[0]
        np.testing.assert_array_equal(np.sort(nodes), np.arange(offset, offset + 4))
        np.testing.assert_allclose(sheet.rest, SHEET)
        with pytest.raises(ValueError):
            gradient[0] = 0.


@pytest.mark.parametrize("field", ["contact_distance", "self_contact_distance", "friction"])
def test_mesh_contact_data_cannot_silently_underflow(field):
    b = sim.ModelBuilder()
    with pytest.raises(ValueError, match=field):
        b.add_cloth_mesh(SHEET, TRIS, thickness=.01, **MATERIAL, **{field: 1.e-60})
    assert b.add_cloth_mesh(SHEET, TRIS, thickness=.01, **MATERIAL)[0].index == 0


def test_solver_must_preserve_explicit_material_and_topology():
    b = sim.ModelBuilder()
    b.add_particle((0, 0, 0), inverse_mass=1., mpm_material={"young_modulus": 2500.})
    with pytest.raises(ValueError, match="MPM material"):
        sim.solvers.SolverXPBD(b.finalize())
    b.add_cloth_mesh(SHEET, TRIS, thickness=.01, **MATERIAL)
    with pytest.raises(ValueError, match="MPM material"):
        b.finalize()
    b = sim.ModelBuilder()
    b.add_soft_mesh(TET, [[0, 1, 2, 3]], **MATERIAL)
    with pytest.raises(ValueError, match="elastic mesh"):
        sim.solvers.SolverImplicitMPM(b.finalize(device="cuda:0"))
