"""CUDA throughput and physical checks. Run once per engine in separate environments."""
import argparse
import json
from pathlib import Path
from time import perf_counter as clock
from time import sleep

import compare_elastic_mesh as common
import numpy as np


def fixture(case, side):
    kind = "press" if case in ("press", "shear") else "cloth"
    x, cells, _, fixed, gravity, force = common.scene(kind, side - 1)
    if case == "shear":
        force[:, 0] = -force[:, 2]
        force[:, 2] = 0
    if kind == "cloth":
        x *= 8
        x[:, 2] -= x[:, 2].min()
        if case == "free":
            x[:, 2] += .1
    x = x.astype(np.float32)
    edges = x[cells[:, 1:]].astype(float) - x[cells[:, :1]]
    if kind == "cloth":
        volume = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) * common.THICKNESS / 2
    else:
        volume = np.linalg.det(edges) / 6
    mass = np.bincount(cells.ravel(), np.repeat(volume * common.DENSITY / cells.shape[1], cells.shape[1]))
    return x, cells, mass, fixed, gravity, force


def newton(case, method, data, dt, steps, graph, device="cuda:0", *, gap_ms=0):
    import newton as nt
    import warp as wp
    if nt.__version__ != "1.9.0":
        raise ValueError(nt.__version__)
    wp.set_device(device)
    x, cells, mass, fixed, gravity, force = data
    b = nt.ModelBuilder(gravity=gravity)
    for p, m, pin in zip(x, mass, fixed):
        b.add_particle(wp.vec3(*p), wp.vec3(0.), mass=0. if pin else float(m), flags=int(not pin), radius=0.)
    e, nu, t = common.E, common.NU, common.THICKNESS
    mu = e / (2*(1+nu))
    if case in ("press", "shear"):
        for cell in cells.tolist():
            b.add_tetrahedron(*cell, k_mu=mu, k_lambda=2*mu*nu/(1-2*nu), k_damp=0.)
    else:
        b.add_triangles(*cells.T, tri_ke=[mu*t]*len(cells), tri_ka=[e*nu*t/(1-nu**2)]*len(cells),
                        tri_kd=[0.]*len(cells), tri_drag=[0.]*len(cells), tri_lift=[0.]*len(cells))
    if case == "floor":
        b.add_ground_plane()
    if method == "vbd":
        b.color()
    model = b.finalize(device=device)
    np.testing.assert_allclose(model.particle_mass.numpy(), np.where(fixed, 0., mass), rtol=1.e-5)
    cls = nt.solvers.SolverVBD if method == "vbd" else nt.solvers.SolverXPBD
    solver = cls(model, iterations=20)
    a, out, control = model.state(), model.state(), model.control()
    pipe = nt.CollisionPipeline(model) if case == "floor" else None
    contacts = pipe.contacts() if pipe else None
    graphs = {}
    for i in range(steps):
        a.particle_f.assign(force if i < steps//2 else np.zeros_like(force))
        wp.synchronize_device()
        if gap_ms:
            sleep(gap_ms / 1000)
        start = clock()
        if graph and i >= 2:
            # Keep both input/output address orders. Capture collision and solve together.
            if i % 2 not in graphs:
                with wp.ScopedCapture() as capture:
                    if pipe:
                        pipe.collide(a, contacts)
                    solver.step(a, out, control, contacts, dt)
                graphs[i % 2] = capture.graph
            begin = start
            wp.capture_launch(graphs[i % 2])
        else:
            if pipe:
                pipe.collide(a, contacts)
                wp.synchronize_device()
            begin = clock() if pipe else start
            solver.step(a, out, control, contacts, dt)
        wp.synchronize_device()
        ready = clock()
        a, out = out, a
        end = clock()
        q, v = a.particle_q.numpy(), a.particle_qd.numpy()
        read = clock()
        hits = int(contacts.soft_contact_count.numpy()[0]) if pipe else 0
        yield q, v, (begin-start, ready-begin, end-ready, read-end, clock()-read), hits, 20


def phymeo_model(case, data, device="cuda:0"):
    from phymeo import sim
    x, cells, mass, fixed, gravity, force = data
    b = sim.ModelBuilder(gravity=gravity)
    mat = dict(density=common.DENSITY, young_modulus=common.E, poisson_ratio=common.NU,
               pinned=np.flatnonzero(fixed))
    if case in ("press", "shear"):
        b.add_soft_mesh(x, cells, **mat)
    else:
        b.add_cloth_mesh(x, cells, thickness=common.THICKNESS, **mat)
    if case == "floor":
        b.add_ground_plane()
    m = b.finalize(device=device)
    np.testing.assert_allclose(m.particles.model.inverse_mass, np.where(fixed, 0., 1/mass), rtol=1.e-5)
    return m


def check_subdivision(side, dt, steps, graph):
    from phymeo import sim

    data = fixture("floor", side)
    x, _, _, fixed, _, _ = data
    model = phymeo_model("floor", data)
    with sim.solvers.SolverVBD(model, cuda_graph=graph) as solver:
        parts = solver.recommended_substeps(dt)
        batch = solver.batch_execution(timestep=dt/parts)
        batch.enable_device_publication()
        for i in range(steps):
            batch.enqueue_steps(parts)
            batch.synchronize()
            state = batch.read_state()
            assert np.isfinite(state.position).all() and np.isfinite(state.velocity).all()
            np.testing.assert_array_equal(state.position[fixed], x[fixed])
            assert state.position[:, 2].min() >= 0
            if i == 0:
                first = state
        ticks = batch.stamps[0].tick
        contacts = len(batch.read_contacts())
        assert ticks == steps * parts and contacts > 0
        batch.reset()
        batch.enqueue_steps(parts)
        batch.synchronize()
        retry = batch.read_state()
        np.testing.assert_array_equal(retry.position, first.position)
        np.testing.assert_array_equal(retry.velocity, first.velocity)
        return dict(side=side, dt=dt, substeps=parts, intervals=steps, ticks=ticks, last_contacts=contacts)


def phymeo(case, method, data, dt, steps, graph, device="cuda:0", *, gap_ms=0, **options):
    from phymeo import sim

    m = phymeo_model(case, data, device)
    force = data[-1]
    with sim.solvers.create_solver(method, m, iterations=20, cuda_graph=graph, **options) as solver:
        batch = solver.batch_execution(timestep=dt)
        if device != "cpu":
            batch.enable_device_publication()
        u = m.control()
        backend = solver._backend._worlds[0].backend
        name = "step" if device == "cpu" else "step_resident"
        original = getattr(backend, name)

        def counted(*args):
            nonlocal iterations
            result = original(*args)
            iterations = result.report.iterations
            return result

        setattr(backend, name, counted)

        def timed_response(*args, **kwargs):
            nonlocal response
            before = clock()
            result = resolve(*args, **kwargs)
            response = clock() - before
            return result

        for i in range(steps):
            if i in (0, steps//2):
                u.force[:] = force if not i else 0
                batch.set_control(u)
            iterations = 0
            response = 0.
            if i == 1 and case == "floor":
                contacts = backend._workspace.contact
                resolve = contacts.resolve
                contacts.resolve = timed_response
            if gap_ms:
                sleep(gap_ms / 1000)
            start = clock()
            batch.enqueue_steps(1)
            ready = clock()
            batch.synchronize()
            end = clock()
            state = batch.read_state()
            read = clock()
            hits = len(batch.read_contacts())
            timings = (response, ready-start-response, end-ready, read-end, clock()-read)
            yield state.position, state.velocity, timings, hits, iterations


def run(args, case, side, method):
    data = fixture(case, side)
    x, cells, mass, fixed, gravity, _ = data
    dt = getattr(args, "tet_dt", .00025) if case in ("press", "shear") else args.cloth_dt
    params = case, method, data, dt, args.steps
    device = getattr(args, "device", "cuda:0")
    gap = getattr(args, "gap_ms", 0)
    options = {}
    if args.engine.startswith("newton"):
        frames = newton(*params, args.engine == "newton-graph", device, gap_ms=gap)
    else:
        if case in ("press", "shear"):
            options.update(tet_material=getattr(args, "tet_material", "stvk"),
                           fixed_iterations=getattr(args, "fixed_iterations", False))
        frames = phymeo(*params, args.engine == "graph", device, gap_ms=gap, **options)
    key = f"{args.engine}-{case}-{side}-{method}"
    if options and options["tet_material"] != "stvk":
        key += "-" + options["tet_material"] + ("-fixed" if options["fixed_iterations"] else "")
    if device == "cpu":
        key += "-cpu"
    if gap:
        key += f"-gap{gap:g}ms"
    times, counts, iters, positions, velocities = [], [], [], [], []
    print(f"Running {key}, dt={dt}", flush=True)
    deferred = getattr(args, "defer_validation", False)

    def check(q, v):
        assert np.isfinite(q).all() and np.isfinite(v).all()
        np.testing.assert_allclose(q[fixed], x[fixed], atol=1.e-7)
        if case in ("press", "shear"):
            assert np.linalg.det(q[cells[:, 1:]] - q[cells[:, :1]]).min() > 0

    for q, v, timing, hits, it in frames:
        if not deferred:
            check(q, v)
        positions.append(q.copy())
        velocities.append(v.copy())
        times.append(timing)
        counts.append(hits)
        iters.append(it)
    if deferred:
        # Validate every snapshot, but do not interleave CPU determinants
        # with short GPU steps. The same host reads occur in both modes.
        for q, v in zip(positions, velocities, strict=True):
            check(q, v)
        key += "-deferred"
    ms = np.array(times)*1000.
    hot = ms[args.warmup:]
    total = hot[:, :3].sum(axis=1)
    sample = x[:, 2] == (x[:, 2].max() if case in ("press", "shear") else x[:, 2].min())
    axis = 0 if case == "shear" else 2
    delta = np.mean(np.array(positions)[:, sample, axis]-x[sample, axis], axis=1)*1000
    if case == "floor" and not max(counts):
        raise AssertionError("no floor contacts")
    result = dict(key=key, dt=dt, vertices=len(x), cells=len(cells), ms=np.median(hot, axis=0).round(5).tolist(),
                  p50_with_reads=round(float(np.median(hot.sum(axis=1))), 5),
                  p50=round(float(np.median(total)), 5), p95=round(float(np.percentile(total, 95)), 5),
                  iterations=float(np.mean(iters[args.warmup:])), max_contacts=max(counts),
                  dz_mm=[float(delta[args.steps//2-1]), float(delta[-1])])
    if case == "shear":
        result["dx_mm"] = result.pop("dz_mm")
    print(json.dumps(result), flush=True)
    np.savez(args.output / key, dt=dt, q=positions, v=velocities, ms=ms, contacts=counts, iterations=iters)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=("phymeo", "graph", "newton", "newton-graph"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sides", type=int, nargs="+", default=[32, 100])
    p.add_argument("--press", type=int, nargs="*", default=[])
    p.add_argument("--press-only", action="store_true",
                   help="Run only the tetrahedral sizes selected by --press")
    p.add_argument("--tet-dt", type=float, default=.00025)
    p.add_argument("--cloth-dt", type=float, default=.0005)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--gap-ms", type=float, default=0,
                   help="Sleep before each timed step to simulate intermittent submissions")
    p.add_argument("--defer-validation", action="store_true",
                   help="Check every saved frame after the timing loop, preserving per-step readback")
    p.add_argument("--check-subdivision", action="store_true",
                   help="Check VBD floor intervals and reset instead of measuring throughput")
    p.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    p.add_argument("--tet-material", choices=("stvk", "neo_hookean", "neo_hookean_split"), default="stvk")
    p.add_argument("--fixed-iterations", action="store_true")
    p.add_argument("--shear", action="store_true", help="Also load the top face tangentially")
    args = p.parse_args()
    if not np.isfinite(args.gap_ms) or args.gap_ms < 0:
        p.error("--gap-ms requires a finite non-negative delay")
    if args.device == "cpu" and (args.engine.endswith("graph") or not args.press_only):
        p.error("CPU comparison requires direct --press-only")
    if args.engine.startswith("newton") and (args.tet_material != "stvk" or args.fixed_iterations):
        p.error("Newton uses its native material and fixed iterations, omit PHYMEO options")
    if args.press_only:
        if not args.press:
            p.error("--press-only requires at least one size in --press")
        args.sides = []
    if not 4 <= args.warmup < args.steps or min(args.sides + args.press) < 3:
        p.error("require 4 <= warmup < steps and at least 3 vertices per side")
    args.output.mkdir(exist_ok=True, parents=True)
    if args.check_subdivision:
        if args.engine.startswith("newton") or args.press:
            p.error("subdivision checks require PHYMEO cloth only")
        for n in args.sides:
            result = check_subdivision(n, args.cloth_dt, args.steps, args.engine == "graph")
            print(json.dumps(result))
            (args.output / f"{args.engine}-subdivision-{n}.json").write_text(json.dumps(result))
        raise SystemExit(0)
    for n in args.sides:
        for c in ("free", "floor"):
            for s in (["vbd"] if args.engine.startswith("newton") else ["vbd", "xpbd"]):
                run(args, c, n, s)
    for n in args.press:
        run(args, "press", n, "xpbd")
        if args.shear:
            run(args, "shear", n, "xpbd")
