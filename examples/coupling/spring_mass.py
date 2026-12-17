"""Spring and mass exchanging force, position and speed at the start of each interval."""

from _common import accepted, parser, save

from phymeo import backends, coupling
from phymeo.sim.solvers import SolverCoupled, SolverExternal


class Spring(backends.ExternalBackend):
    def evaluate(self, inputs, memory, dt):
        force = 20.0 * (0.1 - inputs["position"]) - inputs["speed"]
        return backends.ExternalResult({"force": force})


class Mass(backends.ExternalBackend):
    def initial_memory(self):
        return (0.0, 0.0)

    def evaluate(self, inputs, memory, dt):
        position, speed = memory
        acceleration = inputs["force"] / 1.0  # 1 kg
        position += speed * dt
        position += 0.5 * acceleration * dt**2
        speed += acceleration * dt
        return backends.ExternalResult({"position": position, "speed": speed}, (position, speed))


def exchange(name, states, inputs):
    if name == "spring":
        inputs.update(states["mass"].outputs)
    else:
        inputs["force"] = states["spring"].outputs["force"]


def main():
    args = parser(__doc__, steps=200).parse_args()
    spring = SolverExternal(Spring(), timestep=0.01, initial_outputs={"force": 2.0})
    mass = SolverExternal(Mass(), timestep=0.01, initial_outputs={"position": 0.0, "speed": 0.0})

    parts = {"spring": spring, "mass": mass}
    solver = SolverCoupled.from_solvers(parts, method=coupling.Jacobi(exchange=exchange))
    state = {key: part.state() for key, part in parts.items()}
    out = {key: part.state() for key, part in parts.items()}
    control = {key: part.control() for key, part in parts.items()}

    rows = [dict(time_s=0.0, position_m=0.0, speed_m_s=0.0, force_N=2.0)]
    for _ in range(args.steps):
        results = solver.step(state, out, control, dt=0.01)
        for result in results.values():
            accepted(result)
        state, out = out, state
        motion = state["mass"].outputs
        rows.append(
            dict(
                time_s=state["mass"].time,
                position_m=motion["position"],
                speed_m_s=motion["speed"],
                force_N=state["spring"].outputs["force"],
            )
        )

    save(args.csv, rows)
    print(rows[-1])


if __name__ == "__main__":
    main()
