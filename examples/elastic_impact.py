"""Sphere impact on a pinned membrane or a tetrahedral block. No renderer required."""

import argparse
from itertools import permutations, product

import numpy as np

from phymeo import sim


def impact_model(kind, device):
    builder = sim.ModelBuilder(gravity=(0., 0., -9.81))
    if kind == "cloth":
        cloth = [(.1*i, .1*j, .2) for i, j in product((-1, 0, 1), repeat=2)]
        faces = [[i, i+3, i+4] for i in (0, 1, 3, 4)] + [[i, i+4, i+1] for i in (0, 1, 3, 4)]
        builder.add_cloth_mesh(
            cloth, faces, density=1000., thickness=.01, young_modulus=100000., poisson_ratio=.3,
            bending_stiffness=.01, pinned=(0, 1, 2, 3, 5, 6, 7, 8))
    else:
        vertices = np.array(list(product(range(3), repeat=3))) * .05 + [-.05, -.05, .1]
        cells = []
        for i, j, k in product(range(2), repeat=3):
            root = 9*i + 3*j + k
            for a, b, c in permutations((9, 3, 1)):
                cells.append([root, root+a, root+a+b, root+a+b+c])
        builder.add_soft_mesh(
            vertices, cells, density=1000., young_modulus=32000., poisson_ratio=.3,
            pinned=np.flatnonzero(vertices[:, 2] == .1))
    ball = builder.add_body(name="ball", pose=sim.Pose((.005, .01, .25)),
                            mass_properties=sim.ShapeMass(1000., target_mass=.08),
                            linear_velocity=(0, 0, -1))
    builder.add_shape(ball, sim.Sphere(.025), name="surface")
    return builder.finalize(device=device)


def simulate(model, method):
    ball = model.particles.sphere_index("ball")
    a, out, control = model.state(), model.state(), model.control()
    impulses, heights = [], []
    with sim.solvers.create_solver(method, model) as solver:
        for frame in range(160):
            receipt = solver.step(a, out, control, dt=.001)
            if receipt.status != sim.StepStatus.ACCEPTED:
                raise RuntimeError((frame+1, receipt.diagnostics["report"]))
            a, out = out, a
            hits = receipt.diagnostics["mesh_contacts"]
            impulses.append(sum(c.normal_impulse * c.normal[2] for c in hits))
            heights.append(float(a.position[ball, 2]))
    vz = float(a.velocity[ball, 2])
    # Gravity and the reported vertical impulses account for the change in momentum.
    if abs(.08*(vz+1.+9.81*.160) - sum(impulses)) > 3.e-4:
        raise AssertionError("sphere momentum balance")
    if not any(impulses) or heights[-1] <= min(heights) or vz <= 0.:
        raise AssertionError("missing contact or rebound")
    print(method, "impact step", next(i+1 for i, j in enumerate(impulses) if j > 0),
          "min z (m)", min(heights), "final vz (m/s)", vz, "vertical impulse (N s)", sum(impulses))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    for case in ("cloth", "solid"):
        print(args.device, case)
        scene = impact_model(case, args.device)
        for name in ("xpbd", "vbd"):
            simulate(scene, name)
