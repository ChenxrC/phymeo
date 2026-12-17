"""Install a built wheel in a new native-pip environment and test outside the checkout."""

import argparse
import os
import subprocess
import tempfile
import venv
from collections import Counter
from pathlib import Path
from zipfile import ZipFile


def check_source_parity(wheel, root):
    """Check both Python packages and every bundled solver fixture and notice."""
    source = root / "src"
    expected = {
        path.relative_to(source).as_posix(): path
        for path in (source / "phymeo").rglob("*.py")
    }
    solver = source / "mujoco_tyx"
    if not (solver / "_src" / "solver.py").is_file():
        raise SystemExit("Missing tyx-core-solver source")
    for path in solver.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            expected[path.relative_to(source).as_posix()] = path
    mpm = source / "mpm_tyx"
    if not (mpm / "solver_implicit_mpm.py").is_file():
        raise SystemExit("Missing MPM-TYX solver source")
    for path in mpm.iterdir():
        if path.is_file():
            expected[path.relative_to(source).as_posix()] = path
    with ZipFile(wheel) as archive:
        names = [
            name
            for name in archive.namelist()
            if not name.endswith("/") and (
                name.startswith(("mujoco_tyx/", "mpm_tyx/")) or (name.startswith("phymeo/") and name.endswith(".py"))
            )
        ]
        counts = Counter(names)
        differences = {
            "extra": sorted(counts.keys() - expected.keys()),
            "missing": sorted(expected.keys() - counts.keys()),
            "duplicate": sorted(name for name, count in counts.items() if count > 1),
        }
        if any(differences.values()):
            details = "; ".join(
                f"{kind} ({len(paths)}): {', '.join(paths[:8])}"
                for kind, paths in differences.items() if paths
            )
            raise SystemExit(
                f"Wheel source file set differs from this checkout: {details}. "
                "Check for stale build/lib files and rebuild from a fresh sdist before verification"
            )
        changed = [
            name for name, path in expected.items() if archive.read(name) != path.read_bytes()
        ]
        if changed:
            raise SystemExit(
                f"Wheel source differs from this checkout ({', '.join(changed)}); rebuild before verification"
            )
    return len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, default=Path("dist"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    wheels = sorted(args.dist_dir.resolve().glob("phymeo-*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"Expected exactly one phymeo wheel, found {len(wheels)}")
    count = check_source_parity(wheels[0], root)
    print(f"Wheel parity passed: {count} source and solver asset files match the checkout.", flush=True)
    with tempfile.TemporaryDirectory(prefix="phymeo-wheel-") as temporary:
        outside = Path(temporary).resolve()
        if outside.is_relative_to(root):
            raise SystemExit(
                "Set TEMP/TMP to a writable location outside the checkout for wheel validation"
            )
        environment = outside / "venv"
        venv.EnvBuilder(with_pip=True).create(environment)
        python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

        def pip(*arguments):
            subprocess.run(
                [str(python), "-I", "-m", "pip", "--disable-pip-version-check", *arguments],
                cwd=outside,
                check=True,
            )

        pip("install", "--quiet", "--require-hashes", "-r", str(root / "requirements/runtime.lock"))
        pip("install", "--quiet", "--no-deps", str(wheels[0]))
        pip("check")
        subprocess.run(
            [str(python), "-I", str(root / "scripts/smoke_installed.py")], cwd=outside, check=True
        )
    print("Clean native-pip wheel installation and solver smoke passed.")


if __name__ == "__main__":
    main()
