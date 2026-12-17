"""Build the platform wheel for PhyCore's native PHYMEO kernels."""

import argparse
import ast
import hashlib
import importlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile


def _decorated_definitions(path):
    source = path.read_text(encoding="utf-8")
    for definition in ast.parse(source, filename=str(path)).body:
        if not isinstance(definition, ast.FunctionDef):
            continue
        for decorator in definition.decorator_list:
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "tx"
                and target.attr in {"kernel", "func"}
            ):
                if len(definition.decorator_list) != 1:
                    raise ValueError(f"Unreviewed decorators for {path.name}:{definition.lineno}")
                yield target.attr, definition, decorator


def _project(package, cuda_architectures):
    from tyx.aot import export_cpu_cpp, export_cuda

    sys.path.insert(0, str(package.parent))
    root = package / "_phycore_aot"
    root.mkdir()
    modules = {}
    for path in sorted((package / "backends").glob("_phycore_*.py")):
        definitions = tuple(_decorated_definitions(path))
        if not definitions:
            continue
        module = importlib.import_module(f"phymeo.backends.{path.stem}")
        target = root / path.stem
        names = []
        for kind, definition, _ in definitions:
            if kind == "kernel":
                name = definition.name
                kernel = getattr(module, name)
                export_cpu_cpp(kernel, target / name)
                if cuda_architectures:
                    for arch in cuda_architectures:
                        export_cuda(kernel, target / f"{name}.sm{arch}.tyxc",
                                    automatic_grid=True, target_sm=divmod(arch, 10))
                else:
                    export_cuda(kernel, target / (name + ".tyxc"), automatic_grid=True)
                names.append(name)
                print(f"CPU/CUDA {path.stem}.{name}", flush=True)
        modules[path.stem] = names
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        for kind, definition, decorator in reversed(definitions):
            replacement = (
                f"{definition.name} = _bind_aot(__name__, {definition.name!r})\n"
                if kind == "kernel"
                else "\n"
            )
            lines[decorator.lineno - 1 : definition.end_lineno] = [replacement]
        first = definitions[0][2].lineno - 1
        lines.insert(first, "from ._phycore_aot import bind as _bind_aot\n\n")
        path.write_text("".join(lines), encoding="utf-8")

    files = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    index = {"schema_version": 1, "modules": modules, "files": files}
    if cuda_architectures:
        index.update(schema_version=2, cuda_architectures=list(cuda_architectures))
    manifest = json.dumps(index, sort_keys=True)
    (root / "manifest.json").write_text(manifest, encoding="utf-8")
    identity = {"manifest_sha256": hashlib.sha256(manifest.encode("utf-8")).hexdigest()}
    (package / "_phycore_aot_info.json").write_text(json.dumps(identity), encoding="utf-8")
    return modules, set(files)


def build(output, cuda_architectures=()):
    if sys.version_info[:2] != (3, 13) or sys.maxsize <= 2**32:
        raise RuntimeError("PhyCore AOT wheel requires 64-bit CPython 3.13")
    import platform

    if platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError("PhyCore AOT wheel requires an x86-64 host")
    tag = {"win32": "win_amd64", "linux": "linux_x86_64"}.get(sys.platform)
    if tag is None:
        raise RuntimeError("PhyCore AOT wheel requires Windows or Linux")
    if (any(type(arch) is not int or arch < 10 for arch in cuda_architectures)
            or len(set(cuda_architectures)) != len(cuda_architectures)):
        raise ValueError("Invalid CUDA architecture inventory")
    cuda_architectures = sorted(cuda_architectures)
    output.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="phycore-aot-", dir=output.parent) as directory:
        stage = Path(directory)
        for name in ("pyproject.toml", "README.md"):
            shutil.copy2(repo / name, stage / name)
        for name in ("phymeo", "mujoco_tyx", "mpm_tyx"):
            shutil.copytree(repo / "src" / name, stage / "src" / name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        solver_requirements = Path("requirements/tyx-core-solver.txt")
        resource = stage / "src/phymeo" / solver_requirements
        resource.parent.mkdir(exist_ok=True)
        shutil.copy2(repo / solver_requirements, resource)
        modules, files = _project(stage / "src/phymeo", cuda_architectures)
        from phymeo.backends.phycore_payload import TYX_VERSION

        pins = [f"tyx-compute==={TYX_VERSION}"]
        project = stage / "pyproject.toml"
        original = project.read_text(encoding="utf-8")
        dependencies = tomllib.loads(original)["project"]["dependencies"]
        pins_toml = ", ".join(json.dumps(pin) for pin in pins)
        pinned = re.sub(r"(?m)^dependencies\s*=\s*\[", f"dependencies = [{pins_toml}, ", original, count=1)
        if tomllib.loads(pinned)["project"]["dependencies"] != pins + dependencies:
            raise ValueError("Could not add PhyCore runtime requirements to the staged platform project")
        # The embedded runtime installs the platform wheel entirely in site-packages.
        pinned = re.sub(r'^"share/phymeo/requirements"\s*=.*$', "", pinned, flags=re.MULTILINE)
        package_data = ('"phymeo" = ["requirements/tyx-core-solver.txt", "_phycore_aot_info.json", "_phycore_aot/manifest.json", '
                        '"_phycore_aot/*/*.tyxc", "_phycore_aot/*/*/*"]')
        pinned = pinned.replace("[tool.setuptools.package-data]", "[tool.setuptools.package-data]\n" + package_data)
        project.write_text(pinned, encoding="utf-8")
        (stage / "setup.py").write_text(
            "from setuptools import Distribution, setup\n"
            "from setuptools.command.bdist_wheel import bdist_wheel\n"
            "class PlatformDistribution(Distribution):\n"
            "    def has_ext_modules(self):\n"
            "        return True\n"
            "class PlatformWheel(bdist_wheel):\n"
            "    def get_tag(self):\n"
            f"        return ('cp313', 'none', {tag!r})\n"
            "setup(distclass=PlatformDistribution, cmdclass={'bdist_wheel': PlatformWheel})\n",
            encoding="utf-8",
        )
        subprocess.run(
            [sys.executable, "-I", "-B", "-c",
             "from setuptools.build_meta import build_wheel; build_wheel('dist')"],
            cwd=stage, check=True,
        )
        (wheel,) = (stage / "dist").glob("*.whl")
        prefix = "phymeo/_phycore_aot/"
        with ZipFile(wheel) as archive:
            entries = set(archive.namelist())
            if (any(name.split("/", 1)[0].endswith(".data") for name in entries)
                    or archive.read("phymeo/" + solver_requirements.as_posix()) != (repo / solver_requirements).read_bytes()):
                raise ValueError("Platform wheel must carry solver requirements inside the package")
            (metadata_file,) = (name for name in entries if name.endswith(".dist-info/METADATA"))
            requirements = BytesParser().parsebytes(archive.read(metadata_file)).get_all("Requires-Dist", [])
            if any(pin not in requirements for pin in pins):
                raise ValueError("PhyCore wheel metadata does not match the TYX runtime contract")
            for required in ("mujoco_tyx/_src/forward.py", "mujoco_tyx/LICENSE",
                             "mpm_tyx/solver_implicit_mpm.py", "mpm_tyx/_particles.py", "mpm_tyx/LICENSE",
                             "mpm_tyx/NOTICE", "mpm_tyx/SOURCE.json",
                             "phymeo/_multibody/primitive.py", "phymeo/sim/arm.urdf"):
                if required not in entries:
                    raise ValueError(f"Missing solver runtime resource: {required}")
            actual = {name.removeprefix(prefix) for name in entries if name.startswith(prefix)}
            if actual != files | {"manifest.json"} or "phymeo/_phycore_aot_info.json" not in entries:
                raise ValueError("PhyCore wheel does not contain the projected artifact set")
            for module in modules:
                source = ast.parse(archive.read(f"phymeo/backends/{module}.py"))
                if any(_is_tyx_decorator(n) for n in ast.walk(source)):
                    raise ValueError(f"PhyCore wheel retains a source definition in {module}")
        return shutil.move(wheel, output / wheel.name)


def _is_tyx_decorator(node):
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "tx"
        and node.attr in {"kernel", "func"}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cuda-arch", type=int, nargs="+", default=())
    args = parser.parse_args()
    print(build(args.output.resolve(), args.cuda_arch))
