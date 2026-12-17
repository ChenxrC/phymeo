"""Shared grid fixtures for direct host-visible elasticity comparisons."""
import argparse
from itertools import permutations, product
from pathlib import Path
from time import perf_counter

import numpy as np

E, NU, DENSITY, THICKNESS = 32000., .3, 1000., .004
DT, STEPS, ITERATIONS = .001, 160, 20


def scene(case, n):
    dim = 2 if case == "cloth" else 3
    ids = np.arange((n + 1)**dim).reshape((n + 1,) * dim)
    x = np.array(list(np.ndindex(ids.shape)), dtype=float) * (.1 / n)
    if dim == 2:
        x = np.column_stack((x[:, 0], x[:, 1] * .6, .1 - x[:, 1] * .8))
    elif case == "jelly":
        x[:, 2] += .01
    cells = []
    for root in product(range(n), repeat=dim):
        for axes in permutations(range(dim)):
            idx = list(root)
            cell = [ids[root]]
            for axis in axes:
                idx[axis] += 1
                cell.append(ids[tuple(idx)])
            if (dim == 3 and np.linalg.det(x[cell[1:]] - x[cell[0]]) < 0) or (dim == 2 and axes[0] == 1):
                cell[1], cell[2] = cell[2], cell[1]
            cells.append(cell)
    cells = np.array(cells)
    edges = x[cells[:, 1:]] - x[cells[:, :1]]
    if dim == 3:
        volume = np.linalg.det(edges) / 6.
    else:
        volume = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=-1) * THICKNESS / 2
    masses = np.bincount(cells.ravel(), np.repeat(volume * DENSITY / (dim+1), dim+1))
    fixed = np.zeros(len(x), dtype=bool)
    load = np.zeros_like(x, dtype=np.float32)
    if case == "cloth":
        fixed[ids[:, 0]] = True
    if case == "press":
        fixed[ids[:, :, 0]] = True
        # Consistent nodal force of a uniform 500 Pa pressure on the top rest face.
        for cell in cells:
            face = cell[x[cell, 2] == .1]
            if len(face) == 3:
                load[face, 2] -= 5 / (6*n*n)
    gravity = (0., 0., 0. if case == "press" else -9.81)
    return x, cells, masses, fixed, gravity, load


def newton_steps(case, n, method, device):
    import newton as nt
    import warp as wp
    if nt.__version__ != "1.9.0":
        raise RuntimeError(f"Expected Newton 1.9.0, got {nt.__version__}")
    wp.init()
    wp.set_device(device)
    x, cells, masses, fixed, gravity, load = scene(case, n)
    b = nt.ModelBuilder(gravity=gravity)
    for i, v in enumerate(x):
        b.add_particle(wp.vec3(*v), wp.vec3(0.), mass=0. if fixed[i] else float(masses[i]),
                       flags=int(not fixed[i]), radius=0.)
    mu = E / (2*(1+NU))
    for cell in cells.tolist():
        if case == "cloth":
            b.add_triangle(*cell, tri_ke=mu*THICKNESS, tri_ka=E*NU/(1-NU**2)*THICKNESS,
                           tri_kd=0., tri_drag=0., tri_lift=0.)
        else:
            b.add_tetrahedron(*cell, k_mu=mu, k_lambda=2*mu*NU/(1-2*NU), k_damp=0.)
    if case == "jelly":
        b.add_ground_plane()
    if method == "vbd":
        b.color()
    model = b.finalize(device=device)
    np.testing.assert_allclose(model.particle_mass.numpy(), np.where(fixed, 0., masses), rtol=1.e-5)
    cls = nt.solvers.SolverVBD if method == "vbd" else nt.solvers.SolverXPBD
    solver = cls(model, iterations=ITERATIONS)
    a, out, control = model.state(), model.state(), model.control()
    pipeline = nt.CollisionPipeline(model) if case == "jelly" else None
    contacts = pipeline.contacts() if pipeline is not None else None
    for i in range(STEPS):
        a.particle_f.assign(load if i < STEPS//2 else np.zeros_like(load))
        wp.synchronize_device(device)
        start = perf_counter()
        if contacts is not None:
            pipeline.collide(a, contacts)
        solver.step(a, out, control, contacts, DT)
        a, out = out, a
        q = a.particle_q.numpy().copy()
        v = a.particle_qd.numpy().copy()
        wp.synchronize_device(device)
        yield q, v, 1.e3*(perf_counter()-start), ITERATIONS


def phymeo_steps(case, n, method, device, *, cuda_graph=False):
    from phymeo import sim
    x, cells, masses, fixed, gravity, load = scene(case, n)
    b = sim.ModelBuilder(gravity=gravity)
    args = dict(density=DENSITY, young_modulus=E, poisson_ratio=NU, pinned=np.flatnonzero(fixed))
    if case == "cloth":
        b.add_cloth_mesh(x, cells, thickness=THICKNESS, **args)
    else:
        b.add_soft_mesh(x, cells, **args)
    if case == "jelly":
        b.add_ground_plane()
    model = b.finalize(device=device)
    np.testing.assert_allclose(model.particles.model.inverse_mass, np.where(fixed, 0., 1/masses), rtol=1.e-5)
    a, out, control = model.state(), model.state(), model.control()
    with sim.solvers.create_solver(method, model, iterations=ITERATIONS, cuda_graph=cuda_graph) as solver:
        for i in range(STEPS):
            control.force[:] = load if i < STEPS//2 else 0.
            start = perf_counter()
            receipt = solver.step(a, out, control, dt=DT)
            if receipt.status != sim.StepStatus.ACCEPTED:
                raise RuntimeError((i+1, receipt.diagnostics["report"]))
            a, out = out, a
            q, v = a.position.copy(), a.velocity.copy()
            yield q, v, 1.e3*(perf_counter()-start), receipt.diagnostics["report"].iterations


def run(engine, device, method, case, n, folder, *, cuda_graph=False):
    x, cells, _, fixed, _, _ = scene(case, n)
    steps = (newton_steps(case, n, method, device) if engine == "newton" else
             phymeo_steps(case, n, method, device, cuda_graph=cuda_graph))
    q, v, t, it = map(np.asarray, zip(*steps))
    assert np.isfinite(q).all() and np.isfinite(v).all()
    assert np.allclose(q[:, fixed], x[fixed], atol=1.e-7)
    edges = q[:, cells[:, 1:]] - q[:, cells[:, :1]]
    if case == "cloth":
        ratios = np.linalg.norm(np.cross(edges[:, :, 0], edges[:, :, 1]), axis=-1)*n*n/.01
        dz = q[:, x[:, 2] == x[:, 2].min(), 2].mean(axis=1) - x[:, 2].min()
    else:
        ratios = np.linalg.det(edges)*n**3/.001
        dz = q[:, x[:, 2] == x[:, 2].max(), 2].mean(axis=1) - x[:, 2].max()
    ratio = ratios.mean(axis=1)
    name = f"{engine}-{device.split(':')[0]}-{method}-{case}-{n}"
    np.savez(folder / (name+".npz"), q=q, v=v, t=t, it=it, ratio=ratio, dz=dz, min_j=ratios.min(axis=1))
    if ratios.min() <= 0:
        raise RuntimeError(f"{name} inverted or collapsed an element")
    print(name, "ms p50/95", np.percentile(t[10:], [50,95]).round(3),
          "it", round(it.mean(),2), it.max(), "ratio", round(float(ratio.min()),5),
          round(float(ratio.max()),5), "min J",round(float(ratios.min()),5),
          "dz mm", (dz[[STEPS//2-1,-1]]*1000).round(4), "zmin", q[:,:,2].min(), flush=True)


def check_pressure(n, folder):
    """Solve implicit Euler in FP64 from the StVK first Piola stress, without TYX."""
    x, cells, masses, fixed, _, load = scene("press", n)
    basis = (x[cells[:, 1:]] - x[cells[:, :1]]).transpose(0, 2, 1)
    inverse = np.linalg.inv(basis)
    volume = np.linalg.det(basis) / 6
    top = x[:, 2] == x[:, 2].max()
    mu = E/(2*(1+NU))
    lam = 2*mu*NU/(1-2*NU)
    q, v = x.copy(), np.zeros_like(x)
    trajectory = []
    for i in range(STEPS):
        predicted = q + DT*v
        guess = predicted.copy()
        for _ in range(100):
            deformation = (guess[cells[:, 1:]] - guess[cells[:, :1]]).transpose(0, 2, 1) @ inverse
            strain = (deformation.transpose(0, 2, 1) @ deformation - np.eye(3)) / 2
            trace = strain.trace(axis1=1, axis2=2)[:, None, None]
            piola = deformation @ (2*mu*strain + lam*trace*np.eye(3))
            nodal = -volume[:, None, None] * (inverse @ piola.transpose(0, 2, 1))
            total = load.astype(float) if i < STEPS//2 else np.zeros_like(x)
            np.add.at(total, cells[:, 1:], nodal)
            np.add.at(total, cells[:, 0], -nodal.sum(axis=1))
            total[fixed] = 0.
            nxt = predicted + DT**2 * total/masses[:, None]
            if np.max(np.abs(nxt-guess)) < 1.e-13:
                break
            guess = .5 * (guess+nxt)
        else:
            raise RuntimeError(f"FP64 pressure equilibrium failed at step {i+1}")
        v, q = (nxt-q)/DT, nxt
        trajectory.append(q.copy())
    trajectory = np.asarray(trajectory)
    dz = trajectory[:, top, 2].mean(axis=1) - x[top, 2].mean()
    np.savez(folder / f"fp64-press-{n}.npz", q=trajectory, dz=dz)
    print("FP64 top dz (mm)", dz[[STEPS//2-1, -1]]*1000)
    return trajectory


def audit(folder, refine):
    """Check provider traces on both devices. Newton recordings are optional."""
    reference = check_pressure(2*refine, folder)
    for case in ("jelly", "press", "cloth"):
        n = (6 if case == "cloth" else 2) * refine
        for method in ("xpbd", "vbd"):
            label = f"{method}-{case}-{n}"
            with np.load(folder / f"phymeo-cpu-{label}.npz") as cpu, np.load(
                folder / f"phymeo-cuda-{label}.npz"
            ) as gpu:
                dq = np.linalg.norm(cpu["q"]-gpu["q"], axis=2).max()
                dv = np.linalg.norm(cpu["v"]-gpu["v"], axis=2).max()
                print(label, "max CPU-CUDA |dq| (m), |dv| (m/s)", dq, dv)
                # Fixture-specific budgets, not guarantees for arbitrary mesh scales.
                if not (dq < 1.e-5 and dv < 5.e-4):
                    raise AssertionError(f"{label}: device drift")
                for trace in (cpu, gpu):
                    if not (trace["min_j"].min() > 0):
                        raise AssertionError(f"{label}: inversion or collapsed element")
                    if case == "press":
                        error = np.linalg.norm(trace["q"]-reference, axis=2).max()
                        print(label, "max vertex error vs FP64 (m)", error)
                        if not error < 1.e-5:
                            raise AssertionError(f"{label}: FP64 pressure mismatch")
                    elif case == "jelly":
                        ratio = trace["ratio"]
                        if not (trace["q"][:, :, 2].min() >= -1.e-6 and .94 < ratio.min() < .99
                                and ratio[ratio.argmin():].max() > .99):
                            raise AssertionError(f"{label}: ground contact or rebound")
                    elif not (trace["dz"][-1] < -.01 and np.max(abs(trace["ratio"]-1)) < .05):
                        raise AssertionError(f"{label}: hanging membrane deformation")
                ref = folder / f"newton-cpu-{label}.npz"
                if ref.exists():
                    with np.load(ref) as nt:
                        print(label, "max mean edge/face displacement difference vs Newton (mm)",
                              1000 * np.max(np.abs(cpu["dz"]-nt["dz"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=["newton", "phymeo", "audit"])
    p.add_argument("device", nargs="?", choices=["cpu", "cuda:0"])
    p.add_argument("--refine", type=int, default=1, choices=[1, 2])
    p.add_argument("--cuda-graph", action="store_true", help="Capture the PHYMEO mesh iteration.")
    p.add_argument("--pressure-grid", type=int, choices=[6, 12],
                   help="Run just 40 pressure/unload steps on a larger tetrahedral grid.")
    p.add_argument("--quarter-ms", action="store_true",
                   help="Use 0.25 ms for the large-grid XPBD stability comparison.")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.cuda_graph and (args.engine != "phymeo" or args.device != "cuda:0"):
        p.error("--cuda-graph requires phymeo cuda:0")
    if args.quarter_ms and not args.pressure_grid:
        p.error("--quarter-ms requires --pressure-grid")
    if args.pressure_grid and args.engine == "audit":
        p.error("audit requires the original fixture matrix")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.engine == "audit":
        audit(args.output, args.refine)
        raise SystemExit(0)
    if not args.device:
        p.error("a device is required to record a trajectory")
    import traceback
    failed = 0
    if args.pressure_grid:
        STEPS = 40
        if args.quarter_ms:
            DT = .00025
    for method in (["xpbd"] if args.quarter_ms else ["vbd", "xpbd"]):
        for case in (["press"] if args.pressure_grid else ["jelly", "press", "cloth"]):
            # Newton XPBD has no triangle stretch solve. Springs would change the material.
            if args.engine == "newton" and method == "xpbd" and case == "cloth":
                print("Skipping Newton XPBD membrane (no triangle stretch).")
                continue
            try:
                n = args.pressure_grid or (6 if case == "cloth" else 2) * args.refine
                run(args.engine, args.device, method, case, n, args.output, cuda_graph=args.cuda_graph)
            except Exception:
                failed += 1
                traceback.print_exc()
    raise SystemExit(int(failed>0))
