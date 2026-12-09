"""Oblique impact of two equal, translating spheres. SI units, world axes."""

import argparse

from phymeo import sim


def run(device):
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    builder.set_particle_contact_material(friction=0.25, restitution=0.5)
    builder.add_particle((-0.625, -0.125, 0), velocity=(1, 1, 0), inverse_mass=1, radius=0.5)
    builder.add_particle((0.625, 0, 0), velocity=(-1, 0, 0), inverse_mass=1, radius=0.5)
    model = builder.finalize(device=device)
    with sim.solvers.SolverXPBD(model) as solver:
        result = solver.step(model.state(), model.control(), dt=0.125)
    if not result.report.accepted:
        raise RuntimeError(result.report.reason)
    print(result.report.backend, "velocity (m/s)", result.state.velocity.tolist())
    for contact in result.contacts:
        print(contact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    run(parser.parse_args().device)
