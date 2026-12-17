"""Small static architecture guard regressions."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "check_public_tyx_imports",
    Path(__file__).resolve().parents[1] / "scripts/check_public_tyx_imports.py",
)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def test_root_exports_do_not_eagerly_load_optional_engines():
    source = """
import importlib.abc
import sys
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {
            'tyx', 'mujoco', 'phycore_tyx', 'physolve_tyx', 'warp', 'newton', 'mujoco_warp'
        }:
            raise AssertionError('eager optional import: ' + fullname)
sys.meta_path.insert(0, BlockOptional())
import phymeo
from phymeo import sim
assert sim.solvers.SolverPhyCore
assert not any('physolve' in name or 'mujoco_heterogeneous' in name for name in sys.modules if name.startswith('phymeo.'))
assert "MuJoCoTyxHeterogeneousBatch" in dir(phymeo)
assert len(phymeo.__all__) == len(set(phymeo.__all__))
assert all(hasattr(phymeo, name) for name in phymeo.__all__)
from phymeo.backends.mujoco_heterogeneous import MuJoCoTyxHeterogeneousBatch
assert phymeo.MuJoCoTyxHeterogeneousBatch is MuJoCoTyxHeterogeneousBatch
assert not any(name.startswith('PhySolve') for name in dir(phymeo))
assert {'PhyCoreRuntime', 'PhyCorePayload', 'PhyCoreInputError',
        'ResidentSceneBatch', 'MuJoCoTyxHeterogeneousBatch'} <= set(phymeo.__all__)
"""
    subprocess.run([sys.executable, "-c", source], check=True)


def test_native_runtime_entry_rejects_unknown_payload_without_legacy_dispatch():
    from phymeo import compile_phymeo_native
    from phymeo.backends.phycore_initial import NativeInitialState
    from phymeo.builders import native_assembly

    assert native_assembly.NativeInitialState is NativeInitialState
    template = compile_phymeo_native(
        timestep=.001, gravity=(0., 0., -9.81), integrator="euler",
        static_shapes=(), rigid_shapes=(),
    )
    binding = template.bind(1)
    for create in (binding.create_runtime, binding.create_phycore_runtime):
        with pytest.raises(TypeError, match="PhyCorePayload"):
            create(payload=object())


@pytest.mark.parametrize(
    "source, adapter",
    [
        ("import tyx as tx", False),
        ("import tyx.backends.cpu_cpp", True),
        ("from tyx._device_pool import Pool", True),
        ("from tyx import _LAZY_EXPORTS", True),
        ("from tyx import *", True),
        ("import tyx as tx\ntx.cuda._get_runtime()", True),
    ],
)
def test_private_or_misplaced_import_is_rejected(source, adapter):
    assert guard.violations(source, in_adapter=adapter)


def test_public_root_api_is_allowed_in_adapter():
    assert not guard.violations("import tyx as tx\ntx.kernel", in_adapter=True)


@pytest.mark.parametrize(
    "path,source",
    [
        ("backends/mujoco_task_workspace.py", "from tyx.torch import to_torch"),
        ("backends/mujoco_heterogeneous_io.py", "from tyx.torch import to_torch"),
        ("backends/_phycore_aot.py", "from tyx.aot_package import KernelSet"),
        ("sim/_multibody_asset.py", "import tyx as tx\ntx.CpuLaunchBatch\ntx.CpuLaunchBatchError"),
        ("sim/_particle_surface.py", "import tyx\ntyx.Array\ntyx.vec3f"),
        ("sim/_rigid_boundary.py", "import tyx as tx\ntx.Array\ntx.f32\ntx.get_stream"),
        (
            "backends/mujoco_tyx/_body_observation.py",
            "from tyx.torch import from_torch, stream_from_torch",
        ),
        ("training/manipulation_env.py", "from tyx.torch import from_torch, stream_from_torch"),
        ("training/mujoco_tyx_env.py", "from tyx.torch import from_torch, stream_from_torch"),
        ("training/mujoco_tyx_env.py", "from tyx.torch import from_torch as borrow"),
        (
            "training/policy_response_diagnostics.py",
            "import tyx as tx\ntx.Runtime\ntx.CudaStream\ntx.use_runtime\ntx.CudaArray",
        ),
    ],
)
def test_declared_public_interop_consumers_are_allowed(path, source):
    assert not guard.violations(
        source,
        in_adapter=path.startswith("backends/"),
        relative_path=path,
    )


@pytest.mark.parametrize(
    "path,source",
    [
        ("training/arbitrary.py", "from tyx.torch import from_torch"),
        ("sim/_multibody_asset.py", "import tyx as tx\ntx.Array"),
        ("sim/_particle_surface.py", "from tyx.algorithms import marching_cubes_tables, other"),
        ("sim/_surface_boundary.py", "from tyx.algorithms import marching_cubes_tables"),
        ("sim/_rigid_boundary.py", "import tyx as tx\ntx.Array._private"),
        ("sim/unrelated.py", "from tyx.compat import warp"),
        ("backends/mujoco_heterogeneous_io.py", "from tyx.torch import from_torch"),
        ("backends/mujoco_heterogeneous_io.py", "from tyx.torch import stream_from_torch"),
        ("backends/mujoco_heterogeneous_io.py", "from tyx.torch import stream_to_torch"),
        ("training/manipulation_env.py", "from tyx.torch import to_torch"),
        ("backends/arbitrary.py", "from tyx.torch import from_torch"),
        ("backends/arbitrary.py", "from tyx.aot_package import KernelSet"),
        ("backends/_phycore_aot.py", "from tyx.aot_package import *"),
        ("backends/_phycore_aot.py", "from tyx.aot_package import KernelSet, _BINARY"),
        ("backends/_phycore_aot.py", "from tyx.aot_package import KernelSet as Set\nSet._release"),
        ("backends/mujoco_tyx/_body_observation.py", "from tyx.torch import to_torch"),
        ("training/mujoco_tyx_env.py", "from tyx.torch import to_torch"),
        ("backends/mujoco_task_workspace.py", "from tyx.torch import from_torch"),
        ("training/mujoco_tyx_env.py", "from tyx.torch import *"),
        ("training/mujoco_tyx_env.py", "from tyx.torch import _private"),
        ("training/mujoco_tyx_env.py", "from tyx.torch._internal import from_torch"),
        ("training/mujoco_tyx_env.py", "import tyx.torch"),
        ("training/mujoco_tyx_env.py", "from tyx import torch"),
        ("backends/mujoco_task_workspace.py", "from tyx import torch"),
        ("backends/mujoco_task_workspace.py", "import tyx as tx\ntx.torch.to_torch"),
        ("training/mujoco_tyx_env.py", "from tyx.torch import from_torch as ft\nft._private"),
        ("training/policy_response_diagnostics.py", "import tyx as tx\ntx.kernel"),
        ("training/policy_response_diagnostics.py", "import tyx as tx\ntx.cuda"),
        ("training/policy_response_diagnostics.py", "import tyx as tx\ntx.CudaArray._private"),
        ("training_other/mujoco_tyx_env.py", "from tyx.torch import from_torch"),
        ("training/mujoco_tyx_env.py.bak", "from tyx.torch import from_torch"),
        ("backends/example.py", "from tyx import CudaArray as Buffer\nBuffer._private"),
    ],
)
def test_interop_allowlist_preserves_module_symbol_and_private_boundaries(path, source):
    assert guard.violations(
        source,
        in_adapter=path.startswith("backends/"),
        relative_path=path,
    )


@pytest.mark.parametrize("path,module,symbol", [
    ("_multibody/_src/solver.py", "tyx.compat", "warp"),
    ("backends/_phycore_owners.py", "tyx.compat", "warp"),
    ("backends/phycore_cpu_runtime.py", "tyx.compat", "warp"),
    ("backends/_actuation_tyx.py", "tyx.compat", "warp"),
    ("backends/_coupled_graph.py", "tyx.compat", "warp"),
    ("sim/_particle_surface.py", "tyx.compat", "warp"),
    ("sim/_particle_surface.py", "tyx.algorithms", "marching_cubes_tables"),
    ("sim/_surface_anisotropy.py", "tyx.compat", "warp"),
    ("sim/_surface_boundary.py", "tyx.compat", "warp"),
    ("backends/_phycore_aot.py", "tyx.aot_package", "KernelSet"),
    ("backends/_phycore_sites.py", "tyx.runtime", "get_cpu_mode"),
])
def test_multibody_adapter_imports_are_scoped(path, module, symbol):
    source = f"from {module} import {symbol}"
    assert not guard.violations(source, in_adapter=not path.startswith("sim/"), relative_path=path)
    assert guard.violations(source, in_adapter=True, relative_path="backends/unrelated.py")
    assert guard.violations(f"from {module} import _private", in_adapter=True, relative_path=path)
