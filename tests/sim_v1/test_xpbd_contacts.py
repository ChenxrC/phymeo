import numpy as np
import pytest

from phymeo import sim


@pytest.fixture
def device(tyx_mode):
    if tyx_mode not in ("cpu_llvm", "cuda"):
        pytest.skip("public SolverXPBD uses compiled CPU or CUDA")
    return "cpu" if tyx_mode == "cpu_llvm" else "cuda:0"


@pytest.mark.parametrize("mu,e,jn,jt", [
    (0, 1, 2, 0), (0, 0, 1, 0), (0.25, 0.5, 1.5, -0.375), (2, 0.5, 1.5, -0.5),
])
def test_oblique_collision_against_impulse_law(device, mu, e, jn, jt):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.set_particle_contact_material(friction=mu, restitution=e)
    # Predicted centers are 0.75 m apart. Split the 0.25 m penetration equally.
    b.add_particle((-0.5, -0.125, 0), velocity=(1, 1, 0), inverse_mass=1, radius=0.5)
    b.add_particle((0.5, 0, 0), velocity=(-1, 0, 0), inverse_mass=1, radius=0.5)
    model = b.finalize(device=device)
    with sim.solvers.SolverXPBD(model) as solver:
        assert "particle_contact" in solver.capabilities.features
        out = model.state()
        result = solver.step(model.state(), out, model.control(), dt=0.125)
        assert all(result.accepted)
        contact, = result.diagnostics["contacts"]
        assert (contact.world, contact.particle_a, contact.particle_b) == (0, 0, 1)
        np.testing.assert_allclose(contact.normal, [-1, 0, 0])
        np.testing.assert_allclose(contact.separation, 0)
        np.testing.assert_allclose(contact.normal_impulse, jn)
        np.testing.assert_allclose(contact.tangent_impulse, [0, jt, 0])
        np.testing.assert_allclose(out.position[:, 0], [-0.5, 0.5])
        np.testing.assert_allclose(out.velocity, [[1-jn, 1+jt, 0], [-1+jn, -jt, 0]])
        if e > 0:
            next_step = solver.step(out, model.state(), model.control(), dt=0.125)
            assert all(next_step.accepted) and next_step.diagnostics["contacts"] == ()
            assert result.diagnostics["contacts"] == (contact,)


def test_sphere_floor_reports_only_its_world_and_applies_friction(device):
    b = sim.ModelBuilder(world_key=7, gravity=(0, 0, -8))
    b.add_world(9)
    b.add_ground_plane(world=7, height=0.25)
    b.set_particle_contact_material(world=7, friction=0.25, restitution=0)
    for key in (7, 9):
        b.add_particle((0, 0, 0.75), world=key, inverse_mass=0.5, radius=0.5, velocity=(1, 0, 0))
    model = b.finalize(device=device)
    with sim.solvers.SolverXPBD(model) as solver:
        out = model.state()
        result = solver.step(model.state(), out, model.control(), dt=0.125)
    assert all(result.accepted)
    contact, = result.diagnostics["contacts"]
    assert (contact.world, contact.particle_a, contact.particle_b) == (7, 0, None)
    np.testing.assert_allclose(contact.normal, [0, 0, 1])
    np.testing.assert_allclose(contact.normal_impulse, 2)
    np.testing.assert_allclose(contact.tangent_impulse, [-0.5, 0, 0])
    np.testing.assert_allclose(out.velocity, [[0.75, 0, 0], [1, 0, -1]])
    np.testing.assert_allclose(out.position[:, 2], [0.75, 0.625])


def test_second_world_rejection_discards_first_world_contacts(device):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_ground_plane()
    b.add_particle((0, 0, 0.25), inverse_mass=1, radius=0.5)
    b.add_world(3)
    for x in (0, 0.5):
        b.add_particle((x, 0, 0), world=3, inverse_mass=0, radius=0.5)
    model = b.finalize(device=device)
    with sim.solvers.SolverXPBD(model, iterations=2) as solver:
        out = model.state()
        result = solver.step(model.state(), out, model.control(), dt=0.125)
    assert not all(result.accepted) and result.diagnostics["contacts"] == ()
    assert "world 3" in result.reason
    np.testing.assert_array_equal(out.position, model.state().position)


def test_bad_particle_material_and_radius():
    b = sim.ModelBuilder()
    for mu, e in [(-1, 0), (0, 1.1), (0, -0.1), (float("nan"), 0)]:
        with pytest.raises(ValueError):
            b.set_particle_contact_material(friction=mu, restitution=e)
    with pytest.raises(ValueError):
        b.add_particle((0, 0, 0), inverse_mass=1, radius=-1)
