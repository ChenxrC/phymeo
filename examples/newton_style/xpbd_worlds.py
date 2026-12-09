"""Two overlapping particle pairs, separate gravity, and one frictionless floor."""

import argparse

from phymeo import sim


def run(device):
    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, -8))
    builder.add_world(103, gravity=(0, 0, -4))
    builder.add_ground_plane(world=17, height=0.5)
    for key in (17, 103):
        left = builder.add_particle((0, 0, 1.125), world=key, inverse_mass=1, velocity=(0.5, 0, 0))
        right = builder.add_particle((1, 0, 1.125), world=key, inverse_mass=1, velocity=(0.5, 0, 0))
        builder.add_distance_constraint(left, right, rest_length=1)

    model = builder.finalize(device=device)
    state, out, control = model.state(), model.state(), model.control()
    with sim.solvers.SolverXPBD(model) as solver:
        for _ in range(8):
            result = solver.step(state, out, control, dt=0.125)
            if not all(result.accepted):
                raise RuntimeError(result.reason)
            state, out = out, state
    for key, ids in zip(model.world_keys, model.particles.world_indices):
        first = ids[0]
        print(result.diagnostics["report"].backend, "world", key, "position", state.position[first].tolist(),
              "velocity", state.velocity[first].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    run(parser.parse_args().device)
