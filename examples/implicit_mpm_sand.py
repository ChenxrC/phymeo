"""Advance 1,728 sand particles on a plane with the registered Phymeo MPM solver."""

from itertools import product

from phymeo import sim


def run():
    builder = sim.ModelBuilder(gravity=(0, 0, -9.81))
    spacing = 0.5 / 3
    for i, j, k in product(range(12), repeat=3):
        builder.add_particle(
            ((i + 0.5) * spacing, (j + 0.5) * spacing, (k + 0.5) * spacing),
            inverse_mass=1.0, radius=0.5 * spacing, mpm_material={"friction": 0.6},
        )
    builder.add_ground_plane()
    builder.set_particle_contact_material(friction=1.0, restitution=0.0)
    model = builder.finalize(device="cuda:0")
    a, out, control = model.state(), model.state(), model.control()
    with sim.solvers.create_solver("mpm_tyx", model, voxel_size=0.5) as solver:
        for frame in range(25):
            receipt = solver.step(a, out, control, dt=0.04)
            if receipt.status is not sim.StepStatus.ACCEPTED:
                raise RuntimeError(f"frame {frame}: {receipt.reason}")
            a, out = out, a
    return a


def main():
    a = run()
    print(f"{a.particle_count} particles, 25 frames, t=1.00 s, "
          f"mean height={a.position[:, 2].mean():.6f} m")


if __name__ == "__main__":
    main()
