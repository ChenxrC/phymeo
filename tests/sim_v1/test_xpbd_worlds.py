import numpy as np
import pytest

from phymeo import sim


@pytest.fixture
def device(tyx_mode):
    if tyx_mode not in ("cpu_llvm", "cuda"):
        pytest.skip("public XPBD uses a compiled device")
    return "cpu" if tyx_mode == "cpu_llvm" else "cuda:0"


def test_world_authoring_guards():
    b = sim.ModelBuilder(world_key=7)
    with pytest.raises(ValueError, match="unknown"):
        b.add_ground_plane(world=1)
    b.add_world(12)
    with pytest.raises(ValueError, match="duplicate"):
        b.add_world(12)
    a = b.add_particle((0, 0, 0), inverse_mass=1)
    c = b.add_particle((1, 0, 0), inverse_mass=1, world=12)
    with pytest.raises(ValueError, match="different worlds"):
        b.add_distance_constraint(a, c, rest_length=1)
    b.add_ground_plane(world=7)
    with pytest.raises(ValueError, match="already"):
        b.add_ground_plane(world=7)


def test_particles_follow_the_public_builder_world_order():
    builder = sim.ModelBuilder(world_keys=(17, 3))
    builder.add_world(42, gravity=(0, 0, -4))
    for world in (42, 17, 3):
        builder.add_particle((0, 0, 1), inverse_mass=1, world=world)
    model = builder.finalize(device="cuda")
    assert model.world_keys == (17, 3, 42)
    assert model.particles.world_indices == ((1,), (2,), (0,))
    assert model.particles.world_gravity[2] == (0, 0, -4)


@pytest.mark.tyx
def test_shared_particle_ground_applies_to_copies_and_accepts_a_local_override(device):
    template = sim.ModelBuilder()
    template.add_particle((0, 0, .30), inverse_mass=1, velocity=(0, 0, -1), radius=.1)
    builder = sim.ModelBuilder()
    builder.add_ground_plane(height=.25)
    with pytest.raises(ValueError, match="already"):
        builder.add_ground_plane()
    assert builder.replicate(template, copy_count=3) == (0, 1, 2)
    builder.add_ground_plane(world=1, height=-1.)
    model = builder.finalize(device=device)
    assert model.particles.ground_heights == (.25, -1., .25)
    with sim.solvers.SolverXPBD(model) as solver:
        out = model.state()
        receipt = solver.step(model.state(), out, model.control(), dt=.01)
        assert all(receipt.accepted)
        hits = receipt.diagnostics["contacts"]
        assert sorted(c.world for c in hits if c.particle_b is None and c.normal_impulse > 0) == [0, 2]
        np.testing.assert_allclose(out.position[:, 2], [.35, .289019, .35], atol=1e-6)


@pytest.mark.tyx
def test_overlapping_worlds_with_interleaved_particles(device):
    b = sim.ModelBuilder(world_key=17, gravity=(0, 0, -8))
    b.add_world(103, gravity=(0, 0, -4))
    b.add_ground_plane(world=17, height=0.5)
    pairs = {17: [], 103: []}
    for x in (0, 1.25):
        for key in pairs:
            pairs[key].append(b.add_particle((x, 0, 1.125), inverse_mass=1, world=key))
    for a, c in pairs.values():
        b.add_distance_constraint(a, c, rest_length=1)
    model = b.finalize(device=device)
    state, out, control = model.state(), model.state(), model.control()
    control.force[[0, 2], 1] = 2
    with sim.solvers.SolverXPBD(model) as solver:
        for i in range(8):
            result = solver.step(state, out, control, dt=0.125)
            assert all(result.accepted)
            state, out = out, state
            t = i + 1
            np.testing.assert_allclose(state.position[[1, 3], 2], 1.125 - 4 * 0.125**2*t*(t+1)/2)
            assert np.all(state.position[[0, 2], 2] >= 0.5)
            for a, c in pairs.values():
                np.testing.assert_allclose(state.position[c.index] - state.position[a.index], [1, 0, 0])
    np.testing.assert_allclose(state.position[:, 2], [0.5, -1.125, 0.5, -1.125])
    np.testing.assert_allclose(state.velocity[:, 2], [0, -4, 0, -4])
    np.testing.assert_allclose(state.velocity[:, 1], [2, 0, 2, 0])


@pytest.mark.tyx
def test_rejected_world_preserves_input_and_all_worlds_can_retry(device):
    b = sim.ModelBuilder(world_key=7)
    b.add_world(42)
    b.add_particle((0, 0, 1), inverse_mass=1)
    b.add_ground_plane(world=42)
    fixed = b.add_particle((0, 0, -1), world=42, inverse_mass=0)
    model = b.finalize(device=device)
    state, out, control = model.state(), model.state(), model.control()
    with sim.solvers.SolverXPBD(model, iterations=2) as solver:
        result = solver.step(state, out, control, dt=0.125)
        assert not all(result.accepted) and "world 42" in result.reason
        np.testing.assert_array_equal(out.position, model.state().position)
        np.testing.assert_array_equal(state.position, model.state().position)
        state.position[fixed.index, 2] = 0
        assert solver.step(state, out, control, dt=0.125).accepted == (True, True)
