"""Run PHYMEO checkout tests. See tests/README.md for scope and dependencies."""

import argparse
import csv
import hashlib
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SIM = "tests/sim_v1/test_"
SMOKE = ("tests/core", "tests/distribution", "tests/test_backend_boundary.py",
         SIM + "solver_contract.py", SIM + "model_builder.py")
CORE = SMOKE + tuple(SIM + name + ".py" for name in (
    "model_identity", "model_placement", "control", "state_publication", "step_receipt",
    "actuation_step", "urdf_import", "urdf_joint_motors", "mjcf_include", "solver_xpbd",
    "xpbd_worlds", "elastic_model", "solver_implicit_mpm",
))
MR = CORE + tuple(SIM + name + ".py" for name in (
    "actuator_ports", "rigid_mass", "builder_body_staging", "builder_rigid_pairs",
    "host_worlds", "host_batch_adapter", "rigid_contacts", "scene_collision_pipeline",
))
HOST_EXCLUDES = ("tyx", "cuda", "musa", "mesh_compiler", "slow", "mujoco_reference", "numerical")
HOST = " and ".join(f"not {name}" for name in HOST_EXCLUDES)
GROUP_DIRS = {
    "collision": "tests/collision",
    "scale": "tests/scale",
    "contacts": "tests/contact_laws",
    "deformables": "tests/deformables",
    "robotics": "tests/robotics",
    "runtime": "tests/scene_runtime",
    "native": "tests/native_assets",
    "benchmarks": "tests/benchmarks_native",
    "tyx": "tests/tyx_ops",
    "mj-compat": "tests/mj_compat",
    "archive": "tests/archive",
    "sim": "tests/sim_v1",
}
GROUPS = ("product", "solver", *GROUP_DIRS, "numerical", "reference", "experiment", "legacy")
# Minimum coverage of the historical CUDA failures. Additional cases are welcome.
NUMERICAL_REQUIRED = frozenset(
    f"tests/test_phycore_{case}"
    for worlds in (1, 8, 64)
    for case in (
        *(f"runtime.py::test_robot_dual_bank_matches_native_single_bank[{worlds}-{robot}]"
          for robot in ("panda", "fanuc", "fanuc-explicit")),
        f"runtime.py::test_robot_forward_and_masked_reset_native_state[{worlds}-fanuc]",
        f"collision.py::test_fanuc_finite_pose_convex_collision[{worlds}]",
    )
)
NATIVE_PROBE = (
    "tests/test_phycore_current.py",
    "tests/test_phycore_integrator.py::test_native_rk4_distinguishes_constant_acceleration_from_euler",
    "tests/test_phycore_runtime.py::test_native_order_keeps_pyramid_lanes_and_world_local_addresses",
    "tests/test_phycore_graph.py::test_fixed_banks_direct_graph_reset_stream_and_gc[contact-1]",
    "tests/test_phycore_graph.py::test_fixed_banks_direct_graph_reset_stream_and_gc[force-1]",
)
# Solver probes run in addition to the host MR suite, in a separate pytest invocation.
PROBES = {
    "xpbd": ("solver_xpbd", "solver_contract", "xpbd_worlds"),
    "phycore": ("urdf_joint_motors", "mjcf_include", "actuation_step", "model_builder",
                "actuation::test_synchronous_solvers_receive_the_same_drive_command[SolverPhyCore]"),
    "vbd": ("elastic_mesh::test_shared_batch_and_retry", "elastic_mesh::test_one_model_two_solvers_force_release"),
    "mpm": ("solver_implicit_mpm::test_registered_free_fall_and_commit",),
}


def group_for(path, markers):
    """Assign each node once. Unknown modules stay visible for review."""
    if "mujoco_reference" in markers or path.startswith((
        "tests/reference_newton/", "tests/test_mujoco_compiler", "tests/sim_v1/test_mujoco_model.",
        "tests/sim_v1/test_device_mujoco.",
        "tests/test_tyx_implicitfast.", "tests/test_tyx_mesh_contacts.",
        "tests/test_tyx_rigid_terms.", "tests/test_tyx_smooth_terms.",
    )):
        return "reference"
    if "numerical" in markers:
        return "numerical"
    if path in MR or path.startswith(("tests/core/", "tests/distribution/")):
        return "solver" if markers.intersection(HOST_EXCLUDES) else "product"
    if path.startswith((
        "tests/test_phycore_", "tests/test_masked_observations.", "tests/test_fanuc_collision_model.",
        SIM + "solver_", SIM + "xpbd_", SIM + "shared_joint_xpbd.", SIM + "elastic_mesh.",
        SIM + "phycore_", SIM + "replicated_phycore.", SIM + "coupled_", SIM + "mpm_", SIM + "rigid_mpm.",
    )):
        return "solver"
    if path.startswith((
        "tests/training/", "tests/research/", "tests/test_pusht_", "tests/test_manipulation_",
        "tests/test_bimanual_", "tests/test_area_pressure_", "tests/test_articulated_experiment.",
        "tests/test_panda_pickup_", "tests/test_panda_state_ppo.", "tests/test_g1_", "tests/test_rsl_rl_adapter.",
    )):
        return "experiment"
    for group, directory in GROUP_DIRS.items():
        if path.startswith(directory + "/"):
            return group
    return "legacy"


def shard(value):
    try:
        index, count = map(int, value.split("/"))
        if 1 <= index <= count:
            return index, count
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected I/N, with 1 <= I <= N")


class Partition:
    def __init__(self, part, start, group=None, inventory=None):
        self.part = part
        self.start = start
        self.group = group
        self.inventory = inventory
        self.missing = []

    def pytest_ignore_collect(self, collection_path):
        # These groups only lose nodes to marker-based overrides, except that
        # HOST_EXCLUDES also moves individual product cases into solver.
        if self.group not in ("solver", "experiment") or collection_path.suffix != ".py":
            return None
        path = collection_path.relative_to(ROOT).as_posix()
        base = group_for(path, set())
        if base != self.group and not (self.group == "solver" and base == "product"):
            return True
        return None

    def pytest_collectreport(self, report):
        if self.inventory and (report.skipped or report.failed):
            self.missing.append((report.outcome, "", report.nodeid, ""))

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        index, count = self.part
        selected, other = [], []
        rows = []
        started = self.start is None
        for item in items:
            if self.group or self.inventory:
                marks = {mark.name for mark in item.iter_markers()}
                group = group_for(item.nodeid.partition("::")[0], marks)
                if self.group and self.group != group:
                    other.append(item)
                    continue
            key = int.from_bytes(hashlib.sha256(item.nodeid.encode()).digest()[:8], "big")
            if key % count == index - 1:
                started = started or item.nodeid == self.start
                if started:
                    selected.append(item)
                    if self.inventory:
                        rows.append(("collected", group, item.nodeid, " ".join(sorted(marks))))
                    continue
            other.append(item)
        if not started:
            raise pytest.UsageError("resume node not found in this selection and shard")
        config.hook.pytest_deselected(items=other)
        items[:] = selected
        if self.inventory:
            self.inventory.parent.mkdir(parents=True, exist_ok=True)
            with self.inventory.open("w", encoding="utf-8-sig", newline="") as out:
                writer = csv.writer(out)
                writer.writerow(("collection", "group", "nodeid", "markers"))
                writer.writerows(rows)
                writer.writerows(self.missing)


class TimeBudget:
    """Stop at a node boundary, without interrupting a device operation."""

    def __init__(self, minutes):
        self.minutes = minutes
        self.deadline = None

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_protocol(self, item):
        now = time.monotonic()
        if self.deadline is None:
            self.deadline = now + self.minutes * 60
        elif now >= self.deadline:
            pytest.exit(
                f'Incomplete run after {self.minutes:g} min. Repeat the same selection with '
                f'--resume-from "{item.nodeid}"',
                returncode=pytest.ExitCode.INTERRUPTED,
            )


class RequiredItems:
    """Require all selected items, regardless of unrelated collection skips."""

    def __init__(self, required=frozenset()):
        self.skipped = False
        self.required = required

    def pytest_collection_finish(self, session):
        if self.required:
            missing = self.required.difference(item.nodeid for item in session.items)
            if missing:
                raise pytest.UsageError("Missing required tests:\n" + "\n".join(sorted(missing)))

    def pytest_runtest_logreport(self, report):
        if report.skipped:
            self.skipped = True

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        if self.skipped:
            print("Required checks skipped. See the pytest summary.", file=sys.stderr)
            if exitstatus == 0:
                session.exitstatus = pytest.ExitCode.TESTS_FAILED


class RequiredTests(RequiredItems):
    """Fast suites also reject collection skips and external engine imports."""

    def pytest_collectreport(self, report):
        if report.skipped:
            self.skipped = True

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        super().pytest_sessionfinish(session, exitstatus)
        forbidden = [name for name in ("mujoco", "mujoco_warp", "warp", "newton", "phycore_tyx")
                     if sys.modules.get(name) is not None]
        if forbidden:
            print("Unexpected external runtime imports:", forbidden, file=sys.stderr)
        if exitstatus == 0 and forbidden:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("smoke", "core", "mr", "full"))
    parser.add_argument("--solver", choices=(*PROBES, "phycore-cuda"), help="add one solver probe to mr")
    parser.add_argument("--group", choices=GROUPS, help="full only, one regression group")
    parser.add_argument("--inventory", type=Path, help="full only, write selected nodes and collection gaps to CSV")
    parser.add_argument("--shard", type=shard, default=(1, 1), help="full only, e.g. 2/8")
    parser.add_argument("--resume-from", help="full only, inclusive pytest node ID")
    parser.add_argument("--max-minutes", type=float, help="full only, soft time budget after collection")
    parser.add_argument("--progress", type=Path, help="full only, save per-test progress to a new JSONL file")
    parser.add_argument("--timeout-seconds", type=float, help="full only, hard limit per test including fixtures")
    parser.add_argument("--last-failed", action="store_true", help="full only, fail if no previous failures")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--quality", action="store_true", help="run lint, docs and TYX import checks first")
    parser.add_argument("--junitxml", type=Path)
    parser.add_argument("--mark", help="full only, pytest -m expression")
    parser.add_argument("--tyx-mode", choices=("interpret", "cpu_cpp", "cpu_llvm", "cuda"))
    args = parser.parse_args()
    if args.timeout_seconds is not None or args.progress:
        if args.profile != "full" or args.collect_only:
            parser.error("--progress and --timeout-seconds require execution of full")
        if args.timeout_seconds is not None and (not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0):
            parser.error("--timeout-seconds must be positive and finite")
        if not args.progress:
            args.progress = Path(f"artifacts/progress-{time.time_ns()}.jsonl")
        outputs = [args.progress, args.inventory, args.junitxml]
        if args.timeout_seconds:
            outputs.append(Path(str(args.progress) + ".stack"))
        paths = [(ROOT / path).resolve() for path in outputs if path]
        if len(paths) != len(set(paths)):
            parser.error("progress, stack, inventory and JUnit outputs must use distinct paths")
    if args.max_minutes is not None and (
        args.profile != "full" or not math.isfinite(args.max_minutes) or args.max_minutes <= 0
    ):
        parser.error("--max-minutes requires full and a positive finite number")
    if args.profile != "full" and (args.shard != (1, 1) or args.resume_from or args.mark or args.last_failed
                                   or args.group or args.inventory):
        parser.error("selection overrides are only valid for full")
    if args.solver and args.profile != "mr":
        parser.error("--solver requires mr")
    if args.tyx_mode and args.profile != "full":
        parser.error("--tyx-mode is for full; MR probes use fixed devices")

    os.chdir(ROOT)
    # Match python -m pytest for repository-local fixtures and experiments.
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (
        str(ROOT / "src"), str(ROOT), os.environ.get("PYTHONPATH"),
    )))
    if args.quality:
        for check in (
            ("-m", "ruff", "check", "src", "tests", "examples", "scripts",
             "tools/test.py", "tools/regression_progress.py", "tyx_flaw/repros"),
            ("scripts/check_docs.py",),
            ("scripts/check_public_tyx_imports.py",),
        ):
            status = subprocess.run([sys.executable, *check]).returncode
            if status:
                return status
    common = ["-q", "--durations=10"]
    if args.collect_only:
        common.append("--collect-only")
    flags = common.copy()
    if args.junitxml:
        flags.append(f"--junitxml={args.junitxml}")
    if args.profile == "full":
        if args.last_failed:
            flags.extend(["--last-failed", "--last-failed-no-failures=none"])
        if not args.collect_only:
            flags.extend(["-vv", "-o", "console_output_style=classic"])
        if args.mark:
            flags.extend(["-m", args.mark])
        if args.tyx_mode:
            flags.extend(["--require-tyx", f"--tyx-mode={args.tyx_mode}"])
        plugins = [Partition(args.shard, args.resume_from, args.group, args.inventory)]
        if args.group == "product":
            plugins.append(RequiredTests())
        if args.group == "numerical":
            partial = args.last_failed or args.mark or args.resume_from or args.shard != (1, 1)
            plugins.append(RequiredItems(frozenset() if partial else NUMERICAL_REQUIRED))
            print("Numerical regression subset." if partial else "Numerical regression matrix.",
                  "Separate open issues: python -m pytest tests/phycore_diagnostics.py --require-phycore-cuda",
                  flush=True)
        if args.max_minutes is not None:
            plugins.append(TimeBudget(args.max_minutes))
        sources = MR if args.group == "product" else (GROUP_DIRS.get(args.group, "tests"),)
        if args.progress:
            from tools.regression_progress import run_logged

            if args.timeout_seconds:
                flags.extend(["-p", "no:faulthandler"])
            try:
                return run_logged(args.progress, args.timeout_seconds, lambda progress: pytest.main(
                    [*flags, *sources], plugins=[*plugins, progress],
                ))
            except FileExistsError as error:
                parser.error(f"choose a new progress path, file exists: {error.filename}")
        return pytest.main([*flags, *sources], plugins=plugins)

    paths = {"smoke": SMOKE, "core": CORE, "mr": MR}[args.profile]
    if not args.solver:
        return pytest.main([*flags, "-m", HOST, *paths], plugins=[RequiredTests()])

    # Isolate backend initialization from public-import tests.
    host = [sys.executable, __file__, "mr"]
    if args.collect_only:
        host.append("--collect-only")
    if args.junitxml:
        host.extend(["--junitxml", str(args.junitxml)])
    result = subprocess.run(host).returncode
    if result:
        return result
    if args.junitxml:
        report = args.junitxml.with_suffix(f".{args.solver}.xml")
        common.append(f"--junitxml={report}")
    if args.solver == "phycore-cuda":
        return pytest.main([*common, "--require-phycore-cuda", "-m", "not mujoco_reference", *NATIVE_PROBE],
                           plugins=[RequiredTests()])
    mode = "cuda" if args.solver == "mpm" else "cpu_llvm"
    paths = []
    for name in PROBES[args.solver]:
        module, sep, case = name.partition("::")
        paths.append(f"{SIM}{module}.py{sep}{case}")
    marker = {
        "phycore": "(tyx or mesh_compiler) and not cuda",
        "xpbd": "tyx and not cuda",
        "vbd": "not cuda",
        "mpm": "tyx and cuda",
    }[args.solver]
    return pytest.main([*common, "--require-tyx", f"--tyx-mode={mode}", "-m", marker, *paths],
                       plugins=[RequiredTests()])


if __name__ == "__main__":
    raise SystemExit(main())
