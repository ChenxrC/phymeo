"""Stretch a tetrahedron and release it, using one model and two TYX solvers."""

import argparse

from phymeo import sim


def run(device):
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    nodes = builder.add_soft_mesh(
        [(0, 0, 0), (.1, 0, 0), (0, .1, 0), (0, 0, .1)],
        [(0, 1, 2, 3)],
        density=1000., young_modulus=32000., poisson_ratio=.3, pinned=(0, 1, 2),
    )
    model = builder.finalize(device=device)
    tip = nodes[3].index
    for solver_type in (sim.solvers.SolverXPBD, sim.solvers.SolverVBD):
        a, out, control = model.state(), model.state(), model.control()
        rest = float(a.position[tip, 2])
        with solver_type(model, tolerance=1.e-6) as solver:
            for step in range(1, 21):
                control.force[tip, 2] = 1. if step <= 10 else 0.
                receipt = solver.step(a, out, control, dt=.003)
                if receipt.status != sim.StepStatus.ACCEPTED:
                    raise RuntimeError(receipt)
                a, out = out, a
                if step in (1, 10, 20):
                    mm = 1000. * (float(a.position[tip, 2]) - rest)
                    print(f"{device} {solver_type.__name__} step {step}: dz = {mm:.5f} mm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    run(parser.parse_args().device)
