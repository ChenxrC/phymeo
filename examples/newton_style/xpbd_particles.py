"""Two equal-mass particles joined by a hard distance constraint, in SI units."""

import argparse

from phymeo import sim


def make_model(device):
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    left = builder.add_particle((0, 0, 0), inverse_mass=1.0)
    right = builder.add_particle((1.25, 0, 0), inverse_mass=1.0)
    builder.add_distance_constraint(left, right, rest_length=1.0)
    return builder.finalize(device=device)


def run(device, steps=1):
    model = make_model(device)
    state, out, control = model.state(), model.state(), model.control()
    with sim.solvers.SolverXPBD(model) as solver:
        for _ in range(steps):
            receipt = solver.step(state, out, control, None, dt=0.125)
            if not all(receipt.accepted):
                raise RuntimeError(receipt.reason)
            state, out = out, state
            print(solver.capabilities.backend, "x (m):", state.position[:, 0].tolist(),
                  "vx (m/s):", state.velocity[:, 0].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    run(args.device, args.steps)
