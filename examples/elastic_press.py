"""Compress a soft block with a convex tool and measure its normal load."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from phymeo import sim


def press(device, method, *, use_mujoco_tyx=None):
    dt = .001
    rigid = sim.ModelBuilder(gravity=(0, 0, 0))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "press.xml"
        path.write_text("""<mujoco>
          <option timestep=".001" gravity="0 0 0"/>
          <asset><mesh name="tip" vertex="0 0 0  .03 0 .06  0 .03 .06  -.03 -.03 .06"/></asset>
          <worldbody><body name="tool" pos=".035 .045 .101">
            <joint name="slide" type="slide" axis="0 0 1"/>
            <inertial pos="0 0 .04" mass=".15" diaginertia=".001 .001 .001"/>
            <geom name="punch" type="mesh" mesh="tip"/>
          </body></worldbody></mujoco>""")
        rigid.add_mjcf(path, name="press", initial_qd=[-.5])
        tool = rigid.finalize(device=device)

    b = sim.ModelBuilder(gravity=(0, 0, 0))
    vertices = np.array(list(np.ndindex(2, 2, 2)), dtype=float)*.1
    cells = [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7],
             [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]]
    b.add_soft_mesh(vertices, cells, pinned=(0, 2, 4, 6), density=1000.,
                    young_modulus=32000., poisson_ratio=.3)
    solid = b.finalize(device=device)
    a, out = (solid.state(), tool.state()), (solid.state(), tool.state())
    control = solid.control(), tool.control()
    loads, depths = [], []
    with (sim.solvers.create_solver(method, solid, iterations=40) as soft,
          sim.solvers.SolverPhyCore(tool, use_mujoco_tyx=use_mujoco_tyx) as mech,
          soft.couple_phycore(mech) as pair):
        for step in range(60):
            receipt = pair.step(a, out, control, dt=dt)
            if receipt.status != sim.StepStatus.ACCEPTED:
                raise RuntimeError((step, receipt.reason))
            impulse = sum(c.generalized_impulse[0] for c in receipt.diagnostics["rigid_mesh_contacts"])
            np.testing.assert_allclose(.15*(out[1].joint_qd[0]-a[1].joint_qd[0]), impulse, atol=2.e-6)
            loads.append(impulse/dt)
            depths.append(.1 - out[0].position[1::2, 2].min())
            a, out = out, a
        print(method, device, mech.backend, "peak load (N)", max(loads),
              "compression (mm)", 1000*max(depths), "final tool speed (m/s)", a[1].joint_qd[0])
        assert max(depths) > 1.e-4 and max(loads) > 0 and a[1].joint_qd[0] > 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--tyx", action="store_true")
    args = parser.parse_args()
    for solver in ("xpbd", "vbd"):
        press(args.device, solver, use_mujoco_tyx=True if args.tyx else None)
