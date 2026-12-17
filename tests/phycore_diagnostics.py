"""Strict CUDA reproducers outside the supported regression matrix.

Run explicitly with pytest and --require-phycore-cuda. See numerical.md for
the physical inputs and why a green sorted replay does not close these issues.
"""

import numpy as np
import pytest
from phycore_cases import compile_case, robot_template
from test_phycore_runtime import _compare_native_banks

from phymeo import PhyCoreRuntime

pytest_plugins = ["test_phycore_runtime"]
pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("nworld", [1, 8, 64])
def test_panda_unsorted_bank_repeatability(payload, nworld):
    _compare_native_banks(payload, "panda", nworld, sort_constraints=False)


@pytest.mark.parametrize("ordered", [False, True])
def test_fanuc_scalar_motor_motion(payload, ordered):
    record = robot_template("fanuc", legacy_scalar=True).compilation
    assert len(record.joints) == 6
    for joint in record.joints:
        assert joint.armature == pytest.approx(.01)
        assert joint.frictionloss == pytest.approx(1e-5)
    with PhyCoreRuntime(record, payload=payload, nworld=64, nconmax=128,
                        sort_constraints=ordered) as runtime:
        force = np.full((64, 6), .03, np.float32)
        for _ in range(3):
            runtime.step(qfrc_applied=force)
        velocity = runtime.snapshot()["qvel"]
        assert np.isfinite(velocity).all()
        stalled = np.count_nonzero(np.all(velocity == 0, axis=1))
        assert stalled == 0, f"{stalled}/64 worlds stationary after three steps"


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("mode", ["direct", "cuda_graph"])
def test_five_box_force_repeatability(payload, ordered, mode):
    bodies = "".join(
        f'<body pos="{i} 0 .099"><freejoint/><geom type="box" size=".1 .1 .1" mass="1"/></body>'
        for i in range(5)
    )
    record = compile_case(
        '<mujoco><option timestep=".002" integrator="Euler" jacobian="dense"/>'
        f'<worldbody><geom type="plane" size="0 0 1"/>{bodies}</worldbody></mujoco>'
    )
    with PhyCoreRuntime(record, payload=payload, nworld=64, nconmax=128, njmax=128,
                        sort_constraints=ordered) as runtime:
        if mode == "cuda_graph":
            runtime.prepare_step_graph(steps=1)
        forces, iterations = [], []
        for _ in range(10):
            runtime.reset()
            for _ in range(2):
                ticket = runtime.begin_execution()
                runtime.enqueue_step(ticket, steps=1, execution_mode=mode)
                runtime.complete_execution(ticket)
                runtime.accept_execution(ticket)
            bank = runtime._banks[runtime.active_bank]
            np.testing.assert_array_equal(bank.nefc.numpy(), 80)
            forces.append(bank.qfrc_constraint.numpy().copy())
            iterations.append(bank.solver_niter.numpy().copy())
        spread = np.ptp(forces, axis=0).max()
        assert spread <= 1e-6, f"max force spread {spread:.9g}, iterations {np.unique(iterations)}"
