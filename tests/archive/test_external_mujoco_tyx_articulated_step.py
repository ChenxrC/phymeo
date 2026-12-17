"""Run the public Newton + damped Euler step against native MuJoCo."""

import os

import numpy as np
import pytest


def _two_stage_model_xml(jacobian):
    # Each prismatic carriage moves its tip as well. These two DOFs share
    # inertia. The only floor contact sits on generalized coordinates 16/17.
    stages = []
    for i in range(9):
        height = .095 if i == 8 else .5
        stages.append(f"""
            <body pos="{(i - 4) * .35} 0 {height}">
                <joint type="slide" axis="0 0 1" damping="8"/>
                <inertial pos="0 0 0" mass=".6" diaginertia=".001 .001 .001"/>
                <body>
                    <joint type="slide" axis="0 0 1" damping="5"/>
                    <geom type="sphere" size=".1" mass=".4"/>
                </body>
            </body>""")
    return f"""
        <mujoco>
            <option jacobian="{jacobian}" solver="Newton" integrator="Euler" cone="pyramidal"
                    gravity="0 0 0" timestep=".004" iterations="8" tolerance="1e-7"/>
            <default><geom condim="1"/></default>
            <worldbody>
                <geom type="plane" size="3 2 .1"/>
                {''.join(stages)}
            </worldbody>
        </mujoco>"""


@pytest.mark.cuda
@pytest.mark.tyx
@pytest.mark.skipif(os.environ.get("PHYMEO_G1_TYX_CUDA") != "1", reason="requires native MuJoCo-TYX CUDA")
@pytest.mark.parametrize("jacobian", ["dense", "sparse"])
def test_articulated_conditional_step_with_implicit_joint_damping(jacobian):
    import mujoco as mj
    from tyx.compat import warp as wp

    import mujoco_tyx

    model = mj.MjModel.from_xml_string(_two_stage_model_xml(jacobian))
    native = mj.MjData(model)
    assert model.nq == model.nv == 18
    initial_velocity = np.tile([.22, -.06], 9)
    initial_velocity[-2:] = [-.10, -.06]
    native.qvel[:] = initial_velocity
    mj.mj_step(model, native)
    assert native.ncon == native.nefc == 1
    assert np.all(native.qfrc_constraint[-2:] > 2.0)

    # An airborne pair has no gravity or constraint load. Implicit damping
    # alone gives (M + dt*B) v_next = M v_initial for its coupled coordinates.
    mass = np.array([[1., .4], [.4, .4]])
    timestep = model.opt.timestep
    airborne = np.linalg.solve(mass + timestep * np.diag([8., 5.]), mass @ initial_velocity[:2])
    np.testing.assert_allclose(native.qvel[:2], airborne, rtol=1e-11, atol=1e-12)

    with wp.ScopedDevice("cuda:0"):
        if not wp.is_conditional_graph_supported():
            pytest.skip("device/driver lacks CUDA conditional graph support")
        device_model = mujoco_tyx.put_model(model)
        assert device_model.opt.graph_conditional
        assert device_model.is_sparse == (jacobian == "sparse")
        # Build clean device state. The only uploaded dynamic input is qvel;
        # contact geometry, Jacobian, forces and velocity update come from step.
        data = mujoco_tyx.make_data(model, nworld=1, nconmax=8, njmax=16)
        data.qvel.assign(initial_velocity.astype(np.float32)[None, :])
        mujoco_tyx.step(device_model, data)

        assert int(data.nefc.numpy()[0]) == 1
        assert 0 < int(data.solver_niter.numpy()[0]) <= model.opt.iterations
        assert float(data.time.numpy()[0]) == pytest.approx(timestep, abs=1e-8)
        np.testing.assert_allclose(data.qfrc_constraint.numpy()[0], native.qfrc_constraint, rtol=3e-4, atol=2e-4)
        np.testing.assert_allclose(data.qvel.numpy()[0], native.qvel, rtol=3e-5, atol=3e-6)
        np.testing.assert_allclose(data.qpos.numpy()[0], native.qpos, rtol=3e-5, atol=1.5e-8)
