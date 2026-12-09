"""Two equal-mass particles joined by a hard distance constraint, in SI units."""

import argparse

from phymeo import Stepper, sim
from phymeo.core.result import StepResult


def make_model(device):
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    left = builder.add_particle((0, 0, 0), inverse_mass=1.0)
    right = builder.add_particle((1.25, 0, 0), inverse_mass=1.0)
    builder.add_distance_constraint(left, right, rest_length=1.0)
    return builder.finalize(device=device)


class BoundParticleProvider:
    """Example-only bridge from Stepper's particle protocol to a bound SolverXPBD."""

    def __init__(self, particle_model, solver):
        self.model = particle_model
        self.solver = solver
        self.capabilities = solver.capabilities

    def problem_signature(self):
        return self.solver.problem_signature()

    def step(self, model, state, control, dt):
        if model is not self.model:
            raise ValueError("Stepper must use the particle model supplied at binding")
        result = self.solver.step(state, control, dt=dt)
        return StepResult(state if result.state is None else result.state, result.report)


def run(device, route="direct", steps=1):
    model = make_model(device)
    state, control = model.state(), model.control()
    with sim.solvers.SolverXPBD(model) as solver:
        if route == "stepper":
            particle_model = model.particles.model
            stepper = Stepper(BoundParticleProvider(particle_model, solver))
        for _ in range(steps):
            if route == "direct":
                result = solver.step(state, control, dt=0.125)
            else:
                result = stepper.step(particle_model, state, control, dt=0.125)
            if not result.report.accepted:
                raise RuntimeError(result.report.reason)
            state = result.state
            print(result.report.backend, "x (m):", state.position[:, 0].tolist(),
                  "vx (m/s):", state.velocity[:, 0].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--route", choices=("direct", "stepper"), default="direct")
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    run(args.device, args.route, args.steps)
