"""Measure elastic surface friction, self-contact, packed worlds and rigid reactions."""

import argparse
import hashlib
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter as clock

import numpy as np

from phymeo import sim


def grid(n):
    idx = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    return np.concatenate([idx[:, None] + [0, n, n + 1], idx[:, None] + [0, n + 1, 1]])


def asset(case, n, device):
    b = sim.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    mat = dict(density=1000.0, thickness=0.01, young_modulus=3000.0, poisson_ratio=0.3)
    if case == "slide":
        for k in (0, 1):
            q = np.array(
                [
                    (x, y, 0.011 * k)
                    for x in np.linspace(-0.3, 0.3, n)
                    for y in np.linspace(-0.3, 0.3, n)
                ]
            )
            if k:
                q = q * [0.83, 0.83, 1] + [0.003, 0.004, 0]
            b.add_cloth_mesh(
                q,
                grid(n),
                pinned=() if k else tuple(range(len(q))),
                contact_distance=0.01,
                friction=0.25,
                **mat,
            )
    if case == "fold":
        path = [
            (-0.1, 0.0),
            (0.0, 0.0),
            (0.1, 0.0),
            (0.14, 0.06),
            (0.1, 0.12),
            (0.0, 0.045),
            (-0.04, 0.0032),
        ]
        q = [
            (x, y * (1 if i < 4 else 0.63), z)
            for i, (x, z) in enumerate(path)
            for y in np.linspace(-0.15, 0.15, n)
        ]
        ids = np.arange(7 * n).reshape(7, n)[:-1, :-1].ravel()
        f = np.concatenate([ids[:, None] + [0, n, 1], ids[:, None] + [1, n, n + 1]])
        b.add_cloth_mesh(
            q, f, **mat, pinned=tuple(range(5 * n)), self_contact_distance=0.003, friction=0.2
        )
    if case == "world":
        template = sim.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        q = [(x, y, 0.0) for x in np.linspace(-0.2, 0.2, n) for y in np.linspace(-0.2, 0.2, n)]
        template.add_cloth_mesh(q, grid(n), pinned=tuple(range(n)), **mat)
        b.replicate(template, copy_count=64)
    return b.finalize(device=device)


def impact(tmp_path, device):
    path = tmp_path / "impactors.xml"
    path.write_text("""<mujoco>
      <option timestep="0.001" gravity="0 0 0"/>
      <worldbody>
        <body name="weight" pos="0 0 .041">
          <freejoint name="root"/>
          <geom name="ball" type="sphere" size=".04" mass=".15"/>
        </body>
        <body name="link" pos=".5 0 .081">
          <joint name="hinge" axis="0 1 0"/>
          <geom name="cap" type="capsule" size=".04 .04" pos=".1 0 0" mass=".2"/>
        </body>
        <body name="block" pos="1 0 .041">
          <freejoint name="slide"/>
          <geom name="box" type="box" size=".04 .04 .04" mass=".3"/>
        </body>
      </worldbody>
    </mujoco>""")
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_mjcf(path, name="rig")
    m = b.finalize(device=device)
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    for x in (0.0, 0.6, 1.0):
        b.add_cloth_mesh(
            [[x - 0.1, -0.1, 0], [x + 0.1, -0.1, 0], [x, 0.2, 0]],
            [[0, 1, 2]],
            density=1500.0,
            thickness=0.01,
            young_modulus=3000.0,
            poisson_ratio=0.3,
        )
    return b.finalize(device=device), m


def run(case, method, args):
    device = args.device
    graph = device != "cpu" and not args.direct
    times = []
    states = []
    hits = []

    def save(start, mid, state, contacts=(), rigid=None):
        end = clock()
        times.append([mid - start, end - mid])
        q = [state.position.ravel(), state.velocity.ravel()]
        if rigid is not None:
            q.extend([rigid.joint_q.ravel(), rigid.joint_qd.ravel()])
        states.append(np.concatenate(q))
        hits.append(contacts)

    def delay():
        if args.gap_ms:
            time.sleep(args.gap_ms / 1000)

    if case == "impact":
        with TemporaryDirectory() as folder:
            m, rm = impact(Path(folder), device)
        with (
            sim.solvers.create_solver(
                method, m, cuda_graph=graph, iterations=args.iterations
            ) as soft,
            sim.solvers.SolverPhyCore(rm, use_mujoco_tyx=not args.native) as rigid,
            soft.couple_phycore(rigid, friction=0.25, iterations=40) as pair,
        ):
            u = (m.control(), rm.control())
            for trial in range(args.repeats):
                a = pair.reset() if trial else (m.state(), rm.state())
                a[0].velocity[:, 2] = 2.0
                a[0].velocity[:3, 0] = 1.0
                out = (m.state(), rm.state())
                for i in range(args.steps):
                    delay()
                    start = clock()
                    r = pair.step(a, out, u, dt=0.001)
                    mid = clock()
                    if r.status != sim.StepStatus.ACCEPTED:
                        raise RuntimeError(f"{case}/{method} step {i + 1}: {r.reason}")
                    save(start, mid, out[0], r.diagnostics["rigid_mesh_contacts"], out[1])
                    a, out = out, a
    else:
        n = args.width or (16 if case == "fold" else 12)
        m = asset(case, n, device)
        dt = args.dt if args.dt is not None else (0.00025 if case == "fold" else 0.001)
        with sim.solvers.create_solver(
            method, m, cuda_graph=graph, iterations=args.iterations
        ) as solver:
            u = m.control()
            if case == "world":
                batch = solver.batch_execution(timestep=dt)
                if device != "cpu":
                    batch.enable_device_publication()
                if graph:
                    print("scope", batch.prepare_mesh_graph())
                u.force[n * n - 1 :: n * n, 2] = np.arange(64) * 0.001
                for _ in range(args.repeats):
                    batch.reset()
                    batch.set_control(u)
                    for i in range(args.steps):
                        delay()
                        start = clock()
                        batch.enqueue_steps(1)
                        batch.synchronize()
                        mid = clock()
                        save(start, mid, batch.read_state())
                batch.reset(np.arange(64) == 10)
                expected = states[-1].reshape(2, 64, n * n, 3).copy()
                expected[0, 10] = m.state().position[10 * n * n : 11 * n * n]
                expected[1, 10] = 0
                restored = batch.read_state()
                np.testing.assert_array_equal(
                    np.stack([restored.position, restored.velocity]), expected.reshape(2, -1, 3)
                )
            else:
                init = m.state()
                if case == "slide":
                    init.velocity[n * n :] = [0.4, 0.0, -1.0]
                else:
                    init.velocity[-n:, 2] = -1.0
                a, out = m.state(), m.state()
                for _ in range(args.repeats):
                    a.position[:] = init.position
                    a.velocity[:] = init.velocity
                    for i in range(args.steps):
                        delay()
                        start = clock()
                        r = solver.step(a, out, u, dt=dt)
                        mid = clock()
                        if r.status != sim.StepStatus.ACCEPTED:
                            raise RuntimeError(f"{case}/{method} step {i + 1}: {r.reason}")
                        save(start, mid, out, r.diagnostics["mesh_contacts"])
                        a, out = out, a
    q = np.stack(states)
    assert np.isfinite(q).all()
    if case != "world":
        assert any(hits)
    for i in range(args.steps, len(times)):
        np.testing.assert_array_equal(q[i], q[i % args.steps])
        assert hits[i] == hits[i % args.steps]
    key = f"{case}-{method}"
    ms = np.array(times) * 1000
    sig = hashlib.sha256(repr(hits).encode()).hexdigest()
    counts = np.array([len(h) for h in hits])
    if args.reference:
        with np.load(args.reference / f"{key}.npz") as ref:
            np.testing.assert_array_equal(q, ref["q"])
            np.testing.assert_array_equal(counts, ref["contacts"])
            np.testing.assert_array_equal(sig, ref["contact_hash"])
    np.savez(args.output / key, ms=ms, q=q, contact_hash=sig, contacts=counts)
    print(
        key,
        [len(h) for h in hits[: args.steps]],
        np.percentile(ms[args.steps :].sum(axis=1), [50, 95]).round(3),
        np.median(ms[args.steps :], axis=0).round(3),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0", choices=["cpu", "cuda:0"])
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--gap-ms", type=float, default=0)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--dt", type=float, help="mesh timestep in seconds, impact is fixed at 0.001")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--width", type=int, help="vertices across the sheet, ignored for impact")
    parser.add_argument(
        "--reference", type=Path, help="compare states and contacts to an earlier run"
    )
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["slide", "fold", "world", "impact"],
        choices=["slide", "fold", "world", "impact"],
    )
    parser.add_argument("--solvers", nargs="+", default=["xpbd", "vbd"], choices=["xpbd", "vbd"])
    args = parser.parse_args()
    if args.dt is not None and (not np.isfinite(args.dt) or args.dt <= 0 or "impact" in args.cases):
        parser.error("--dt requires a positive finite timestep and explicit mesh-only cases")
    if args.steps < 1 or (args.width is not None and args.width < 2):
        parser.error("use positive steps and at least two vertices per row")
    if args.repeats < 2 or not np.isfinite(args.gap_ms) or args.gap_ms < 0:
        parser.error("use at least two repeats and a finite nonnegative gap")
    if args.native and args.device == "cpu":
        parser.error("native PhyCore requires CUDA")
    args.output.mkdir(exist_ok=True, parents=True)
    for c in args.cases:
        for method in args.solvers:
            run(c, method, args)
