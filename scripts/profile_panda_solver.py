"""Profile one standalone Panda CUDA solver in a fresh process, excluding imports.

Use separate cache directories for each backend. Run again with the same path
to measure disk hits. The optional Warp reference runs in its own environment.
"""
import argparse
import json
import os
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter as clock
from unittest.mock import patch

import numpy as np

ARM = Path(__file__).resolve().parents[1] / "src/phymeo/builders/panda_assets/panda.urdf"
Q = [0., -.5, .25, -1.5, .25, 1.5, 0., .015625, .015625]
V = [.125] + [0.] * 8


def torque(i, periodic):
    phase = i % 60 if periodic else i
    return 2. if phase < 30 else -1.


def instrument(stack, report, *, trace_cache=False):
    from tyx.backends import cuda_runtime
    from tyx.kernel import KernelFunction

    from phymeo.backends._phycore_graph import PreparedStepGraphs

    names = []
    rows = report["timings"] = []

    def record(owner, method, *, module_only=False):
        original = getattr(owner, method)

        @wraps(original)
        def timed(*args, **kwargs):
            if module_only and not names:
                return original(*args, **kwargs)
            if owner is cuda_runtime.CompiledCudaKernel:
                label = args[2] if len(args) > 2 else kwargs["symbol"]
                modules.append(label)
            elif module_only and not modules:
                return original(*args, **kwargs)
            else:
                label = args[0].name if owner is KernelFunction else (names[-1] if names else "graph")
            names.append(label)
            start = clock()
            try:
                return original(*args, **kwargs)
            finally:
                rows.append((report["phase"], method, names.pop(), clock() - start))
                if owner is cuda_runtime.CompiledCudaKernel:
                    modules.pop()

        stack.enter_context(patch.object(owner, method, timed))

    record(KernelFunction, "_lower_for_fingerprint")
    record(KernelFunction, "_compile_gpu_module")  # inclusive of NVRTC
    record(cuda_runtime, "_compile_to_cubin")
    record(PreparedStepGraphs, "prepare")
    if trace_cache:
        from tyx.artifact_cache import ArtifactCache
        from tyx.backends import cuda_prepared_cache as prepared

        # Only time calls on the solver thread. The interval in prefetch
        # includes waiting for the requested files. Worker times overlap.
        record(ArtifactCache, "_read_entry")
        modules = []
        record(cuda_runtime.CompiledCudaKernel, "__init__")
        for name in ("_kernel_abi_layout", "_activate_device", "_validate_kernel_parameter_layout",
                     "_query_kernel_resources"):
            record(cuda_runtime, name, module_only=True)
        for name in ("cuModuleLoadData", "cuModuleGetFunction"):
            record(cuda_runtime.cuda, name, module_only=True)
        for name in ("cuLibraryGetKernel", "cuKernelGetFunction", "cuLibraryGetModule"):
            if hasattr(cuda_runtime.cuda, name):
                record(cuda_runtime.cuda, name, module_only=True)
        if hasattr(prepared._PreparedCache, "prefetch"):
            record(prepared._PreparedCache, "prefetch")
        if hasattr(cuda_runtime, "_LazyLibrary"):
            loads = report["worker_library_ms"] = []
            load = cuda_runtime.cuda.cuLibraryLoadData

            def timed_library(*args):
                start = clock()
                try:
                    return load(*args)
                finally:
                    loads.append(1000 * (clock() - start))

            stack.enter_context(patch.object(cuda_runtime.cuda, "cuLibraryLoadData", timed_library))


def trace_host(stack, report):
    """Observe native resource boundaries. Intervals include work between hooks."""
    from phymeo.backends.phycore_payload import PhyCorePayload

    load = PhyCorePayload.load
    banks = report["host_preparation"] = []

    @wraps(load)
    def traced_load(payload):
        native = load(payload)
        prepare = native._prepare_runtime

        def traced_prepare(handle):
            events = []
            banks.append(events)
            start = clock()

            def mark(phase, package):
                events.append((phase, package, clock() - start))

            native._set_resource_checkpoint(handle, mark)
            try:
                return prepare(handle)
            finally:
                native._set_resource_checkpoint(handle, None)
                mark("end", 0)

        stack.enter_context(patch.object(native, "_prepare_runtime", traced_prepare))
        return native

    stack.enter_context(patch.object(PhyCorePayload, "load", traced_load))


@contextmanager
def trace_constructor(enabled, report):
    """Time the actual constructor lines without pre-importing the backend."""
    if not enabled:
        yield
        return
    import sys

    monitor = sys.monitoring  # optional diagnostics on CPython >= 3.12
    tool = next(i for i in range(6) if monitor.get_tool(i) is None)
    monitor.use_tool_id(tool, "panda-constructor")
    events = []
    target = None
    scratch = report["workspace_s"] = []

    def start(code, offset):
        nonlocal target
        if code.co_qualname == "PhyCoreRuntime.__init__":
            target = code
            monitor.set_events(tool, 0)
            monitor.set_local_events(tool, code, monitor.events.LINE)
        return monitor.DISABLE

    def line(code, lineno):
        events.append((lineno, clock()))
        # The two context factories are imported by the execution backend.
        # Observe them only after the real import has completed.
        for module, method in pending.copy():
            owner = sys.modules.get(module)
            if owner is not None and hasattr(owner, method):
                pending.remove((module, method))
                stack.enter_context(patch.object(owner, method, measure(getattr(owner, method))))

    def measure(fn):
        @wraps(fn)
        def timed(*a, **kw):
            ts = clock()
            try:
                return fn(*a, **kw)
            finally:
                scratch.append((fn.__name__, clock() - ts))
        return timed

    pending = [("mujoco_tyx._src.collision_driver", "create_collision_context"),
               ("mujoco_tyx._src.solver", "create_solver_context")]
    with ExitStack() as stack:
        try:
            monitor.register_callback(tool, monitor.events.PY_START, start)
            monitor.register_callback(tool, monitor.events.LINE, line)
            monitor.set_events(tool, monitor.events.PY_START)
            yield
        finally:
            monitor.set_events(tool, 0)
            if target is not None:
                monitor.set_local_events(tool, target, 0)
            for event in (monitor.events.LINE, monitor.events.PY_START):
                monitor.register_callback(tool, event, None)
            monitor.free_tool_id(tool)
    if target is None:
        raise RuntimeError("PhyCoreRuntime constructor not observed")
    lines = Path(target.co_filename).read_text(encoding="utf-8").splitlines()
    report["constructor_lines_s"] = [
        (number, lines[number - 1].strip(), end - ts)
        for (number, ts), (_, end) in zip(events, events[1:])
    ]


def measure_phymeo(args):
    from phymeo import sim

    report = {"phase": "model"}
    with ExitStack() as stack:
        instrument(stack, report, trace_cache=getattr(args, "trace_cache", False))
        if args.trace_host:
            trace_host(stack, report)
        start = clock()
        builder = sim.ModelBuilder(gravity=(0, 0, 0))
        arm = builder.add_urdf(ARM, name="arm")
        builder.set_initial_state(arm, q=Q, qd=V)
        model = builder.finalize(device="cuda:0")
        a, out, control = model.state(), model.state(), model.control()
        force = np.zeros(len(model._multibody_layout.drive_v))
        report["model_s"] = clock() - start
        report["phase"] = "constructor"
        with trace_constructor(getattr(args, "trace_constructor", False), report):
            start = clock()
            solver = stack.enter_context(sim.solvers.SolverPhyCore(
                model, timestep=.001, use_mujoco_tyx=args.backend == "tyx", execution_mode="cuda_graph"))
            report["constructor_s"] = clock() - start
        report["phase"] = "step"
        times, states = [], []
        for i in range(args.steps):
            if i in (0, 30) or (args.periodic and i % 30 == 0):
                force[0] = torque(i, args.periodic)
                control.set_joint_targets(arm, feedforward=force)
            start = clock()
            result = solver.step(a, out, control, dt=.001)
            if result.status != sim.StepStatus.ACCEPTED:
                raise RuntimeError(result)
            states.append(np.r_[out.joint_q, out.joint_qd])
            times.append(1000 * (clock() - start))
            a, out = out, a
        runtime = solver._owner.runtime
        assert runtime.execution_costs()["step_graph_replays"] == args.steps
        bank = runtime._banks[runtime.active_bank]
        report["last_contacts"] = int(bank.nacon.numpy(stream=runtime._stream)[0])
        report["last_constraint"] = bank.qfrc_constraint.numpy(stream=runtime._stream).tolist()
        report["graph_s"] = sum(row[-1] for row in report["timings"] if row[1] == "prepare")
        report.pop("phase")
        # Graph preparation is included in first step, unlike Warp below.
        report["first_s"] = times[0] / 1000
    return report, times, states


def measure_warp(args):
    import mujoco as mj
    import mujoco_warp as mw
    import warp as wp

    wp.config.kernel_cache_dir = str(args.cache / "cache")
    start = clock()
    xml = ARM.read_text(encoding="utf-8").replace(
        '<robot name="panda">', '<robot name="panda"><mujoco><compiler fusestatic="false" discardvisual="true"/></mujoco>')
    m = mj.MjModel.from_xml_string(xml)
    assert (m.nbody, m.ngeom, m.nq, m.neq) == (23, 41, 9, 1)
    m.opt.timestep = .001
    m.opt.gravity[:] = 0
    d = mj.MjData(m)
    d.qpos[:], d.qvel[:] = Q, V
    report = {"model_s": clock() - start}
    start = clock()
    wp.init()
    wp.set_device("cuda:0")
    model = mw.put_model(m)
    model.opt.tolerance.fill_(1.e-8)  # put_model normally raises this to 1e-6
    data = mw.put_data(m, d, nworld=1, nconmax=64, njmax=256)
    wp.synchronize()
    report["upload_s"] = clock() - start
    mw.forward(model, data)
    wp.synchronize()
    report["constructor_s"] = clock() - start
    start = clock()
    with wp.ScopedCapture() as cap:
        mw.step(model, data)
    wp.synchronize()
    report["graph_s"] = clock() - start
    force = np.zeros((1, 9), np.float32)
    times, states = [], []
    for i in range(args.steps):
        force[0, 0] = torque(i, args.periodic)
        start = clock()
        data.qfrc_applied.assign(force)
        wp.capture_launch(cap.graph)
        states.append(np.r_[data.qpos.numpy()[0], data.qvel.numpy()[0]])
        times.append(1000 * (clock() - start))
    report["first_s"] = report["graph_s"] + times[0] / 1000
    report["last_contacts"] = int(data.nacon.numpy()[0])
    report["last_constraint"] = data.qfrc_constraint.numpy().tolist()
    return report, times, states


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("native", "tyx", "warp"))
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=65)
    parser.add_argument("--periodic", action="store_true", help="Alternate torque every 30 steps for long runs")
    parser.add_argument("--trace-constructor", action="store_true", help="Record runtime phases on CPython 3.12+")
    parser.add_argument("--trace-host", action="store_true", help="Record native Host preparation checkpoints")
    parser.add_argument("--trace-cache", action="store_true", help="Time TYX cache lookup, prefetch and module setup")
    args = parser.parse_args()
    if args.trace_constructor and args.backend == "warp":
        parser.error("--trace-constructor requires tyx or native")
    if args.trace_host and args.backend != "native":
        parser.error("--trace-host requires the native backend")
    if args.trace_cache and args.backend != "tyx":
        parser.error("--trace-cache requires the tyx backend")
    if args.steps < 6:
        parser.error("need at least six steps")
    args.cache = args.cache.resolve()
    (args.cache / "driver").mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_CACHE_PATH"] = str(args.cache / "driver")
    os.environ["TYX_CACHE_DIR"] = str(args.cache / "cache")
    measure = measure_warp if args.backend == "warp" else measure_phymeo
    report, times, states = measure(args)
    report.update(backend=args.backend, periodic=args.periodic, to_first_s=report["constructor_s"] + report["first_s"],
                  ms=times, hot_p50_p95_ms=np.percentile(times[5:], [50, 95]).tolist(),
                  state=np.asarray(states).tolist())
    args.output.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    print(args.backend, report["to_first_s"], report["hot_p50_p95_ms"])
