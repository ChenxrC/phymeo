"""Two-way impact of a moving elastic sheet on the example URDF tool."""

import argparse
from pathlib import Path

import numpy as np

from phymeo import sim


def arm_impact(device="cpu", method="xpbd", *, use_mujoco_tyx=None):
    arm = sim.ModelBuilder(gravity=(0, 0, 0))
    robot = arm.add_urdf(Path(sim.__file__).with_name("arm.urdf"), actuated_joints=("yaw",))
    rigid = arm.finalize(device=device)
    cloth = sim.ModelBuilder(gravity=(0, 0, 0))
    # The tool sphere is at (.8125, -.375, .15625), radius .03125 m.
    center = np.array([.8125, -.375-.03125-.001, .15625])
    cloth.add_cloth_mesh(center + [[-.1, 0., -.1], [.1, 0., -.1], [0., 0., .2]],
                         [[0, 1, 2]], density=1500., thickness=.01,
                         young_modulus=3000., poisson_ratio=.3)
    elastic = cloth.finalize(device=device)

    a = elastic.state(), rigid.state()
    out = elastic.state(), rigid.state()
    control = elastic.control(), rigid.control()
    a[0].velocity[:, 1] = 2.
    control[1].set_joint_targets(robot, feedforward=[2.])
    with (sim.solvers.create_solver(method, elastic) as soft,
          sim.solvers.SolverPhyCore(rigid, use_mujoco_tyx=use_mujoco_tyx) as mech,
          soft.couple_phycore(mech) as coupling):
        receipt = coupling.step(a, out, control, dt=.001)
        if receipt.status != sim.StepStatus.ACCEPTED:
            raise RuntimeError(receipt.reason)
        a, out = out, a
        hit, = receipt.diagnostics["rigid_mesh_contacts"]
        # Analytic inertia at q=0 from arm.urdf. Test the signed, simultaneous
        # drive and contact impulses, without using the solver's Jacobian.
        yaw = .1 + .25**2 + .1 + .5*(.5625**2 + .125**2)
        mass = np.array([[yaw, .5*.5625], [.5*.5625, .5]])
        transferred = .45 * (2. - float(a[0].velocity[:, 1].mean()))
        np.testing.assert_allclose(transferred, hit.normal_impulse, atol=2.e-6)
        np.testing.assert_allclose(mass @ a[1].joint_qd, [.002 + .5625*transferred, transferred], atol=2.e-6)
        print(method, device, mech.backend, hit.body, "impulse (N s)", hit.normal_impulse,
              "joint velocity", a[1].joint_qd, "sheet vy", a[0].velocity[:, 1].mean())
        return hit, a[1].joint_qd.copy(), a[0].velocity.copy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--tyx", action="store_true", help="also use TYX for CUDA multibody dynamics")
    args = parser.parse_args()
    for solver in ("xpbd", "vbd"):
        arm_impact(args.device, solver, use_mujoco_tyx=True if args.tyx else None)
