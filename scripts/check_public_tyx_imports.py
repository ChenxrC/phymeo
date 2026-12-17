"""Check the declared public TYX adapter imports (not a Python sandbox)."""

import ast
from pathlib import Path

# These are existing public interop consumers, not permission for arbitrary
# training modules or TYX internal submodules.
TORCH_ADAPTER_IMPORTS = {
    "backends/mujoco_tyx/_body_observation.py": frozenset({"from_torch", "stream_from_torch"}),
    "backends/mujoco_task_workspace.py": frozenset({"to_torch"}),
    "backends/mujoco_device_controls.py": frozenset({"to_torch"}),
    "backends/mujoco_heterogeneous_io.py": frozenset({"to_torch"}),
    "training/mujoco_tyx_env.py": frozenset({"from_torch", "stream_from_torch"}),
    "training/manipulation_env.py": frozenset({"from_torch", "stream_from_torch"}),
}
ROOT_ADAPTER_IMPORTS = {
    "sim/_multibody_asset.py": frozenset({"CpuLaunchBatch", "CpuLaunchBatchError"}),
    "sim/_particle_surface.py": frozenset({"Array", "vec3f"}),
    "sim/_rigid_boundary.py": frozenset({"Array", "f32", "get_stream"}),
    "training/policy_response_diagnostics.py": frozenset(
        {"Runtime", "CudaStream", "use_runtime", "CudaArray"}
    ),
}


def violations(source: str, *, in_adapter: bool, relative_path: str = "") -> list[str]:
    tree = ast.parse(source)
    errors, aliases, root_aliases, restricted_roots = [], set(), set(), set()
    path = relative_path.replace("\\", "/")
    torch_names = TORCH_ADAPTER_IMPORTS.get(path, frozenset())
    root_names = ROOT_ADAPTER_IMPORTS.get(path, frozenset())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name == "tyx" or item.name.startswith("tyx."):
                    if not in_adapter and not (item.name == "tyx" and root_names):
                        errors.append(f"line {node.lineno}: tyx import outside declared adapters")
                    if item.name != "tyx":
                        errors.append(f"line {node.lineno}: import from the public tyx root only")
                    alias = item.asname or item.name.split(".")[0]
                    aliases.add(alias)
                    if item.name == "tyx":
                        root_aliases.add(alias)
                    if not in_adapter and root_names and item.name == "tyx":
                        restricted_roots.add(alias)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "tyx" or node.module.startswith("tyx."):
                named = {item.name for item in node.names}
                public_names = all(not name.startswith("_") and name != "*" for name in named)
                root_ok = (
                    in_adapter and node.module == "tyx" and public_names and "torch" not in named
                )
                torch_ok = (
                    node.module == "tyx.torch"
                    and public_names
                    and bool(torch_names)
                    and named <= torch_names
                )
                kernel_compat = (
                    (path.startswith("_multibody/") or path in {
                        "backends/_phycore_owners.py", "backends/_actuation_tyx.py",
                        "backends/phycore_cpu_runtime.py",
                        "backends/_coupled_graph.py",
                        "sim/_particle_surface.py", "sim/_surface_anisotropy.py",
                        "sim/_surface_boundary.py",
                    })
                    and node.module == "tyx.compat" and named == {"warp"}
                )
                multibody_aot = (
                    in_adapter and path == "backends/_phycore_aot.py"
                    and node.module == "tyx.aot_package" and named == {"KernelSet"}
                )
                cpu_mode = (
                    path == "backends/_phycore_sites.py"
                    and node.module == "tyx.runtime" and named == {"get_cpu_mode"}
                )
                surface_tables = (
                    path == "sim/_particle_surface.py" and node.module == "tyx.algorithms"
                    and named == {"marching_cubes_tables"}
                )
                if not (root_ok or torch_ok or kernel_compat or multibody_aot or cpu_mode or surface_tables):
                    errors.append(
                        f"line {node.lineno}: import named public tyx adapter exports only"
                    )
                # ImportFrom aliases must not bypass the private-attribute check.
                aliases.update(item.asname or item.name for item in node.names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            root = node
            chain = []
            while isinstance(root, ast.Attribute):
                chain.append(root.attr)
                root = root.value
            if isinstance(root, ast.Name) and root.id in aliases:
                if any(name.startswith("_") for name in chain):
                    errors.append(f"line {node.lineno}: private tyx attribute access")
                if root.id in root_aliases and chain[-1] == "torch":
                    errors.append(f"line {node.lineno}: use declared named tyx.torch imports")
                if root.id in restricted_roots and chain[-1] not in root_names:
                    errors.append(f"line {node.lineno}: undeclared tyx root export")
    return errors


def main():
    root = Path(__file__).resolve().parents[1] / "src" / "phymeo"
    errors = []
    files = list(root.rglob("*.py"))
    for path in files:
        for error in violations(
            path.read_text(encoding="utf-8"),
            in_adapter=path.is_relative_to(root / "backends") or path.is_relative_to(root / "_multibody"),
            relative_path=path.relative_to(root).as_posix(),
        ):
            errors.append(f"{path.relative_to(root)}: {error}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Public tyx import boundary passed: {len(files)} Python files checked.")


if __name__ == "__main__":
    main()
