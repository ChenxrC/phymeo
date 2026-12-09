from contextlib import ExitStack
from itertools import combinations

import numpy as np
import pytest

from phymeo import sim
from phymeo.backends._particle_contact_plan import ParticleContactPlan, _HashGrid, _sphere_schedule
from phymeo.constraints.coloring import color_edges


@pytest.fixture
def mode(tyx_mode):
    if tyx_mode not in ("cpu_llvm", "cuda"):
        pytest.skip("requires a compiled TYX backend")
    return tyx_mode


def test_hash_candidates_against_exhaustive_cell_and_sphere_queries(mode):
    import tyx as tx

    rng = np.random.default_rng(17)
    positions = rng.uniform(-4, 4, size=(64, 3)).astype(np.float32)
    radii = rng.choice(np.array([0, 0.125, 0.5], dtype=np.float32), size=len(positions))
    # Cross zero, an exact cell boundary, and a pair of distant aliased buckets.
    positions[:8] = [[-0.01, 0, 0], [0.01, 0, 0], [1.99, 0, 0], [2, 0, 0],
                     [128, 0, 0], [128.25, 0, 0], [-1e8, 0, 0], [-1e8, 0, 0]]
    radii[:8] = [0, 0, 0, 0.5, 0.5, 0.125, 0.125, 0.5]
    plan = ParticleContactPlan(0, np.arange(len(radii)), radii, None, (0, 0))
    with ExitStack() as resources:
        runtime = tx.Runtime(backend="cuda" if mode == "cuda" else "cpu")
        resources.callback(runtime.close)

        def buffer(value):
            if mode == "cpu_llvm":
                return np.array(value, copy=True)
            device_array = tx.cuda_array(value)
            resources.callback(device_array.free)
            return device_array

        def read(value):
            return value if mode == "cpu_llvm" else value.to_numpy()

        grid = _HashGrid(plan, buffer, read, mode, runtime)
        device_radii = buffer(radii)
        for _ in range(2):
            candidates = grid.query(buffer(positions), positions, device_radii)
            keys = {tuple(row) for row in candidates}
            cells = np.floor(np.clip(positions / 2, -262144, 262144))
            pairs = [(a, b) for a, b in combinations(range(len(radii)), 2) if radii[a] + radii[b] > 0]
            expected = {(a, b) for a, b in pairs if np.max(abs(cells[a] - cells[b])) <= 1}
            touching = {(a, b) for a, b in pairs
                        if np.linalg.norm(positions[a] - positions[b]) <= radii[a] + radii[b]}
            assert keys == expected and len(keys) == len(candidates)
            assert touching <= keys
            positions[4:6, 0] -= 128


def test_floor_projection_creates_particle_contact_outside_original_grid(mode):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_ground_plane()
    for z in (-10, 1.5):
        b.add_particle((0, 0, z), inverse_mass=1, radius=0.5)
    model = b.finalize(device="cpu" if mode == "cpu_llvm" else "cuda:0")
    with sim.solvers.SolverXPBD(model) as solver:
        out = model.state()
        result = solver.step(model.state(), out, model.control(), dt=0.125)
    assert all(result.accepted)
    assert {(c.particle_a, c.particle_b) for c in result.diagnostics["contacts"]} == {(0, None), (0, 1)}
    np.testing.assert_array_equal(out.position[:, 2], [0.5, 1.5])


def test_sparse_sphere_schedule_preserves_exhaustive_color_order():
    rng = np.random.default_rng(42)
    for n in (1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17, 31, 32, 33):
        edges = [*combinations(range(n), 2), *((i, n + i) for i in range(n))]
        full = np.asarray(edges, dtype=np.int32)
        coloring = color_edges(full)
        colors = np.empty(len(full), dtype=int)
        colors[coloring.order] = np.repeat(np.arange(len(coloring.offsets) - 1),
                                           np.diff(coloring.offsets))
        retained = rng.random(len(edges)) < 0.3
        retained[-1] = True
        rows = full[retained].copy()
        rows[rows[:, 1] >= n, 1] = -1
        order, offsets = _sphere_schedule(rows, n)
        expected = colors[retained]
        groups = [np.flatnonzero(expected == k).tolist() for k in np.unique(expected)]
        assert [order[a:b].tolist() for a, b in zip(offsets, offsets[1:])] == groups


def test_two_simultaneous_impacts_preserve_impulse_order(mode):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.set_particle_contact_material(friction=0.25, restitution=0.5)
    for x, vx in ((10, 0), (0, 0), (-1.03125, 1), (1.03125, -1)):
        b.add_particle((x, 0, 0), velocity=(vx, 0, 0), inverse_mass=1, radius=0.5)
    model = b.finalize(device="cpu" if mode == "cpu_llvm" else "cuda:0")
    with sim.solvers.SolverXPBD(model, iterations=4) as solver:
        out = model.state()
        result = solver.step(model.state(), out, model.control(), dt=1 / 32)
    # Exhaustive broad phase, four projected velocity sweeps.
    assert all(result.accepted)
    assert {(c.particle_a, c.particle_b): c.normal_impulse for c in result.diagnostics["contacts"]} == {
        (1, 2): 1.494140625, (1, 3): 1.48828125,
    }


def test_mixed_schedule_preserves_each_particles_reference_order():
    rng = np.random.default_rng(2026)
    for n in (3, 4, 5, 6, 7, 17):
        masks = range(1, (1 << n) - 1) if n < 8 else rng.integers(1, (1 << n) - 1, 12)
        for mask in masks:
            radii = np.array([(mask >> i) & 1 for i in range(n)], dtype=np.float32)
            plan = ParticleContactPlan(0, np.arange(n), radii, 0, (0, 0))
            edges = [(min(i, j), max(i, j)) for i in np.flatnonzero(radii) for j in range(n)
                     if i != j and (i < j or radii[j] == 0)]
            edges.extend((i, n + i) for i in range(n))
            edges = np.array(edges, dtype=np.int32)
            reference = edges[color_edges(edges).order].copy()
            reference[reference[:, 1] >= n, 1] = -1
            for fraction in (0.3, 1.0, 0.5):  # initial subset, cache growth, then reuse
                keep = rng.random(len(reference)) < fraction
                keep[0] = True
                wanted = reference[keep]
                rows = rng.permutation(wanted)
                order, offsets = plan.mixed_schedule(rows)
                for start, end in zip(offsets, offsets[1:]):
                    group = rows[order[start:end]]
                    bodies = group[group >= 0]
                    assert len(bodies) == len(np.unique(bodies))
                ordered = rows[order]
                for vertex in range(n):
                    np.testing.assert_array_equal(ordered[(ordered == vertex).any(axis=1)],
                                                  wanted[(wanted == vertex).any(axis=1)])


def test_point_between_two_touching_spheres_matches_exhaustive_impulses(mode):
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    builder.set_particle_contact_material(friction=0.25, restitution=0.5)
    for x, vx, radius in ((-18, 0, 0.25), (0, 0, 0), (-0.28125, 1, 0.25), (0.28125, -1, 0.25)):
        builder.add_particle((x, 0, 0), velocity=(vx, 0, 0), radius=radius, inverse_mass=1)
    model = builder.finalize(device="cpu" if mode == "cpu_llvm" else "cuda:0")
    with sim.solvers.SolverXPBD(model, iterations=4) as solver:
        out = model.state()
        hit = solver.step(model.state(), out, model.control(), dt=1 / 32)
        assert all(hit.accepted)
        assert {(c.particle_a, c.particle_b): c.normal_impulse for c in hit.diagnostics["contacts"]} == {
            (1, 2): 0, (1, 3): 0, (2, 3): 1.5,
        }
        target = model.state()
        separated = solver.step(out, target, model.control(), dt=1 / 32)
    assert all(separated.accepted) and not separated.diagnostics["contacts"]
    np.testing.assert_array_equal(target.velocity[:, 0], [0, 0, -0.5, 0.5])
