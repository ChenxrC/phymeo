"""Lift a free elastic target using motorized fingers, without attachment constraints."""
import argparse
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from phymeo import sim


def lift(device, method, cloth, tyx, friction, offset, *, gap_ms=None, graph=False):
    """Optionally time step and contact readback, excluding the caller's pause."""
    if gap_ms is not None and (not np.isfinite(gap_ms) or gap_ms < 0):
        raise ValueError("gap_ms must be finite and nonnegative")
    samples = []
    dt = .001
    half = 0. if cloth else .025
    gap = half + .0122
    # Gravity compensation on the hand only. The payload falls freely until caught.
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "pinch.xml"
        path.write_text(f"""<mujoco>
          <option timestep=".001" gravity="0 0 0"/>
          <worldbody>
            <body name="carriage" pos="0 0 {offset}">
              <joint name="lift" type="slide" axis="0 0 1"/>
              <inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
              <body name="left" pos="{-gap} 0 0">
                <joint name="close_l" type="slide" axis="1 0 0"/>
                <geom name="tip_l" type="sphere" size=".012" mass=".1"/>
              </body>
              <body name="right" pos="{gap} 0 0">
                <joint name="close_r" type="slide" axis="-1 0 0"/>
                <geom name="tip_r" type="sphere" size=".012" mass=".1"/>
              </body>
            </body>
          </worldbody>
          <actuator>
            <motor name="z" joint="lift" ctrlrange="-50 50"/>
            <motor name="l" joint="close_l" ctrlrange="-20 20"/>
            <motor name="r" joint="close_r" ctrlrange="-20 20"/>
          </actuator>
        </mujoco>""")
        robot = b.add_mjcf(path, name="hand")
        hand = b.finalize(device=device)

    b = sim.ModelBuilder(gravity=(0, 0, -9.81))
    if cloth:
        b.add_cloth_mesh([[0., -.05, -.05], [0., .05, -.05], [0., 0., .1]], [[0, 1, 2]],
                         density=1000., thickness=.003, young_modulus=32000., poisson_ratio=.3)
    else:
        vertices = (np.array(list(np.ndindex(2, 2, 2)), dtype=float) - .5)*.05
        b.add_soft_mesh(vertices, [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7],
                                   [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]],
                        density=1000., young_modulus=32000., poisson_ratio=.3)
    soft = b.finalize(device=device)
    a, out = (soft.state(), hand.state()), (soft.state(), hand.state())
    ctrl = soft.control(), hand.control()
    mass = 1. / soft.particles.model.inverse_mass.astype(float)
    z0 = mass @ a[0].position[:, 2] / mass.sum()
    touched = set()
    with (sim.solvers.create_solver(method, soft, iterations=40, cuda_graph=graph) as elastic,
          sim.solvers.SolverPhyCore(hand, use_mujoco_tyx=tyx,
                                    execution_mode="cuda_graph" if graph else "direct") as rigid,
          elastic.couple_phycore(rigid, shapes=["hand::tip_l", "hand::tip_r"],
                                 friction=friction, iterations=200) as pair):
        for step in range(60):
            squeeze = 1. if cloth else 3.
            drive = [0. if step < 10 else 6., squeeze, squeeze]
            ctrl[1].set_joint_targets(robot, feedforward=drive)
            if gap_ms is not None:
                if gap_ms:
                    time.sleep(gap_ms / 1000.)
                start = time.perf_counter()
            receipt = pair.step(a, out, ctrl, dt=dt)
            if receipt.status != sim.StepStatus.ACCEPTED:
                raise RuntimeError((step, receipt.reason))
            contacts = receipt.diagnostics["rigid_mesh_contacts"]
            if gap_ms is not None:
                samples.append((time.perf_counter() - start) * 1000)
            for c in contacts:
                assert np.linalg.norm(c.tangent_impulse) <= friction * c.normal_impulse + 1.e-7
                if c.normal_impulse > 0.:
                    touched.add(c.shape)
            impulses = np.sum([c.generalized_impulse for c in contacts], axis=0)
            np.testing.assert_allclose([1.2, .1, .1] * (out[1].joint_qd - a[1].joint_qd),
                                       np.asarray(drive)*dt + impulses, atol=2.e-6)
            a, out = out, a
            dz = mass @ a[0].position[:, 2] / mass.sum() - z0
        assert touched == {"hand::tip_l", "hand::tip_r"}
        print(method, device, rigid.backend, "cloth" if cloth else "block",
              "mu", friction, "offset (mm)", offset*1000, "height gain (mm)", 1000*dz)
        if samples:
            print("gap (ms)", gap_ms, "step + contacts (ms) P50/P95/max",
                  np.percentile(samples[5:], [50, 95, 100]).round(3))
        if friction:
            assert dz > .002
        else:
            assert dz < -.01
    return dz


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--tyx", action="store_true")
    parser.add_argument("--graph", action="store_true",
                        help="replay the coupled step as one CUDA graph when supported")
    parser.add_argument("--offset", type=float, default=0., help="finger height in metres")
    parser.add_argument("--gap-ms", type=float, help="measure latency after a caller pause, 0 for continuous")
    parser.add_argument("--target", choices=("block", "cloth", "both"), default="both")
    parser.add_argument("--frictionless", action="store_true", help="control run without friction")
    args = parser.parse_args()
    if args.graph and args.device == "cpu":
        parser.error("--graph requires --device cuda:0")
    for cloth in (False, True):
        if args.target != "both" and cloth != (args.target == "cloth"):
            continue
        for solver in ("xpbd", "vbd"):
            lift(args.device, solver, cloth, True if args.tyx else None,
                 0. if args.frictionless else .8, args.offset, gap_ms=args.gap_ms, graph=args.graph)
