"""The public compiler modules are importable without optional runtimes."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


def test_optional_runtimes_are_not_imported_by_public_compiler_modules():
    program = """
import importlib.abc
import sys

class RejectOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'mujoco', 'mujoco_warp', 'warp', 'tyx', 'newton', 'phycore_tyx'}:
            raise AssertionError('unexpected optional import: ' + fullname)

sys.meta_path.insert(0, RejectOptional())
import phymeo.builders.scene_compiler
import phymeo.builders.mujoco_compiler
import phymeo.backends.mujoco_runtime
from phymeo import sim
for path, method in zip(sys.argv[1:], ("add_urdf", "add_mjcf"), strict=True):
    builder = sim.ModelBuilder()
    getattr(builder, method)(path, name="arm")
    model = builder.finalize(device="cpu")
    assert len(model.joint_descriptions()["arm"].limits) == 2
    assert model.multibody_template is not None
print('optional imports stayed lazy')
"""
    assets = Path(__file__).resolve().parents[1] / "reference_newton/robot"
    result = subprocess.run(
        [sys.executable, "-B", "-c", program, assets / "arm.urdf", assets / "arm.mjcf.xml"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "optional imports stayed lazy"


@pytest.mark.tyx
@pytest.mark.skipif(importlib.util.find_spec("tyx") is None, reason="FK requires TYX")
def test_editor_fk_then_first_dynamics_import():
    arm = Path(__file__).resolve().parents[1] / "reference_newton" / "robot" / "arm.urdf"
    program = """
import sys
import numpy as np
from phymeo import sim
import mujoco_tyx

builder = sim.ModelBuilder()
builder.add_urdf(sys.argv[1], name="arm")
model = builder.finalize(device="cpu")
fk = model.kinematics("arm")
np.testing.assert_allclose(fk.body_transforms(fk.q)["tool"][:3, 3], [.75, -.5, .125])
assert "step" in dir(mujoco_tyx) and "fixed_model" in mujoco_tyx.__all__
assert "mujoco_tyx._src.forward" not in sys.modules
assert not {"mujoco", "mujoco_warp", "warp"} & sys.modules.keys()

from mujoco_tyx import step
assert step is sys.modules["mujoco_tyx._src.forward"].step
assert mujoco_tyx.step is step
assert mujoco_tyx.fixed_model.prepare_fixed_model is mujoco_tyx.prepare_fixed_model
"""
    result = subprocess.run([sys.executable, "-B", "-c", program, str(arm)],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
