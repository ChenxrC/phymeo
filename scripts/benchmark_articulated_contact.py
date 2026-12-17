"""Compare segmented and whole CUDA replay on a moving arm and an elastic target."""
import argparse
import time
from itertools import product
from pathlib import Path

import numpy as np

from phymeo import sim


def build(case, block):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    root = Path(sim.__file__)
    panda = case != "arm"
    if panda:
        robot = b.add_urdf(root.parents[1]/"builders/panda_assets/panda.urdf", name="arm")
        b.set_initial_state(robot, q=[0., -.5, .25, -1.5, .25, 1.5, 0., .015625, .015625],
                            qd=[.125]+[0.]*8)
        name = "arm::panda_leftfinger_pad" if case == "pad" else "arm::panda_hand_sc_0_cap1"
    else:
        robot = b.add_urdf(root.with_name("arm.urdf"), name="arm", actuated_joints=("yaw",))
        b.set_initial_state(robot, q=[.125, .015625], qd=[.125, 0.])
        name = "arm::tool::marker"
    hand = b.finalize(device="cuda:0")
    # Place the target relative to the compiled shape only once, before timing.
    query = hand.kinematics("arm")
    try:
        query._predict_motion(hand.state(), np.zeros(len(hand.initial_qd)), .001)
        g = next(s.native_index for s in hand.multibody_template.contact_shapes if s.name == name)
        center = query._bank.geom_xpos.host_view()[0, g].astype(float)
        size = query._model.geom_size.host_view()[0, g]
        if case == "pad":
            rotation = query._bank.geom_xmat.host_view()[0, g]
            corners = np.array(list(product((-1., 1.), repeat=3)))*size @ rotation.T
            center += corners[corners[:, 2].argmin()]
        else:
            center[2] -= size[0]
    finally:
        query._close_motion()
    center[2] -= .0006
    b = sim.ModelBuilder(gravity=(0, 0, 3.))
    material = dict(density=1000., young_modulus=32000., poisson_ratio=.3, velocity=(.12, .08, .8))
    if block:
        x = (np.asarray(list(np.ndindex(2, 2, 2)))-[.5, .5, 1.])*.05
        b.add_soft_mesh(center+x+[.004, -.002, 0.],
                        [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7],
                         [0, 4, 5, 7], [0, 4, 6, 7]], **material)
    else:
        b.add_cloth_mesh(center+[[-.055, -.055, 0], [.055, -.055, 0], [0, .11, 0]],
                         [[0, 1, 2]], thickness=.003, **material)
    return b.finalize(device="cuda:0"), hand, robot, name


def run(scene, method, tyx, whole, steps, gap_ms):
    soft, hand, robot, name = scene
    a, out = (soft.state(), hand.state()), (soft.state(), hand.state())
    ctrl = soft.control(), hand.control()
    times, state, rows, contacts = [], [], [], []
    with (sim.solvers.create_solver(method, soft, iterations=40, cuda_graph=True) as elastic,
          sim.solvers.SolverPhyCore(hand, timestep=.001, use_mujoco_tyx=tyx,
                                    execution_mode="cuda_graph") as rigid,
          elastic.couple_phycore(rigid, shapes=[name], friction=.4, iterations=200) as pair):
        if not whole:
            pair._use_whole = False
        for i in range(steps):
            effort = np.zeros(len(hand._multibody_layout.drive_v))
            effort[0] = 2. if i < steps//2 else -1.
            ctrl[1].set_joint_targets(robot, feedforward=effort)
            if gap_ms:
                time.sleep(gap_ms/1000.)
            start = time.perf_counter()
            result = pair.step(a, out, ctrl, dt=.001)
            if result.status != sim.StepStatus.ACCEPTED:
                raise RuntimeError((i, result.status, result.reason))
            hits = result.diagnostics["rigid_mesh_contacts"]
            times.append(1000.*(time.perf_counter()-start))
            rows.append(len(hits))
            for c in hits:
                contacts.append([*c.point, *c.normal, c.normal_impulse, *c.tangent_impulse, *c.generalized_impulse])
            state.append(np.concatenate([out[0].position.ravel(), out[0].velocity.ravel(),
                                         out[1].joint_q, out[1].joint_qd]))
            a, out = out, a
        if whole:
            plan = pair._whole
            assert plan and plan.articulated and plan.replays == steps and plan.uploads == 1
            assert not plan.retries, plan.retries
    assert contacts and np.max(np.abs(np.asarray(contacts)[:, 10:])) > 1.e-6
    return dict(state=np.asarray(state), rows=np.asarray(rows), contacts=np.asarray(contacts), ms=np.asarray(times))


def compare(scene, method, tyx, steps, gap_ms, output=None):
    arrays = []
    for whole in (False, True):
        data = run(scene, method, tyx, whole, steps, gap_ms)
        arrays.append(data)
        label = "whole" if whole else "segmented"
        if output:
            np.savez(f"{output}-{label}.npz", **data)
        print(label, "P50/P95/max", np.percentile(data["ms"][5:], [50, 95, 100]).round(3),
              "frames with contacts", np.count_nonzero(data["rows"]), "rows", data["rows"].sum(), flush=True)
    ref, actual = arrays
    np.testing.assert_array_equal(actual["rows"], ref["rows"])
    n = scene[0].particles.model.particle_count
    nv = len(scene[1].initial_qd)
    errors = []
    for key, split in (("state", [3*n, 6*n, 6*n+nv]), ("contacts", [3, 6, 7, 10])):
        diff = np.abs(actual[key]-ref[key])
        errors.extend(float(part.max()) for part in np.split(diff, split, axis=1))
    print("max abs x, v, q, qd, point, normal, impulse, tangent, generalized", errors, flush=True)
    # Same backend and initial state. FP32 FK and normals vary between
    # the CPU reference and device paths. Check every frame and witness.
    limits = [2.e-5, 1.e-3, 1.e-5, 5.e-4, 1.e-5, 5.e-4, 2.e-5, 1.e-5, 1.e-5]
    np.testing.assert_array_less(errors, limits)
    return ref, actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("arm", "panda", "pad"), default="pad")
    parser.add_argument("--block", action="store_true")
    parser.add_argument("--method", choices=("xpbd", "vbd"), default="xpbd")
    parser.add_argument("--tyx", action="store_true")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--gap-ms", type=float, default=8.)
    parser.add_argument("--output", help="Optional .npz path prefix")
    args = parser.parse_args()
    if args.steps < 6 or not np.isfinite(args.gap_ms) or args.gap_ms < 0:
        parser.error("expected at least 6 steps and a finite nonnegative pause")
    compare(build(args.case, args.block), args.method, args.tyx, args.steps, args.gap_ms, args.output)
