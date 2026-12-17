"""Compare dense GPU contact rows against native MuJoCo for every contact dimension."""
import os

import numpy as np
import pytest


@pytest.mark.cuda
@pytest.mark.tyx
@pytest.mark.skipif(os.environ.get("PHYMEO_G1_TYX_CUDA") != "1", reason="requires native MuJoCo-TYX CUDA")
@pytest.mark.parametrize(
    "cone,condim,free_bodies",
    [(cone, condim, 1) for condim in (1, 3, 4, 6) for cone in ("pyramidal", "elliptic")]
    + [("pyramidal", 6, 3), ("elliptic", 6, 3)],
)
def test_dense_contact_rows_and_velocity_product(cone, condim, free_bodies):
    import mujoco as mj
    from tyx.compat import warp as wp

    import mujoco_tyx

    # 6 DOFs exercise the scalar row path. 18 DOFs select the grouped tile
    # path, with rotational contact columns beyond the first 16 DOFs.
    airborne = "".join(
        f'<body pos="{i + 1} 0 1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>'
        for i in range(free_bodies - 1)
    )
    model = mj.MjModel.from_xml_string(f"""
        <mujoco><option jacobian="dense" cone="{cone}"/>
          <default><geom condim="{condim}" friction=".65 .04 .013"/></default>
          <worldbody>
            <geom name="floor" type="plane" size="2 2 .1"/>
            {airborne}
            <body pos=".07 -.11 .095"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
          </worldbody>
        </mujoco>
    """)
    native = mj.MjData(model)
    velocity = np.tile([.03, -.41, .18, -.64, .22, .37], free_bodies)
    native.qvel[:] = velocity
    mj.mj_forward(model, native)
    nrows = condim if cone == "elliptic" or condim == 1 else 2 * (condim - 1)
    assert native.ncon == 1 and native.nefc == nrows
    expected = native.efc_J.reshape(nrows, model.nv)
    with wp.ScopedDevice("cuda:0"):
        device_model = mujoco_tyx.put_model(model)
        data = mujoco_tyx.put_data(model, native, nworld=2, nconmax=4, njmax=32)
        # Eliminate the CPU-imported answers before asking the GPU to assemble.
        data.efc.J.zero_()
        data.efc.Jqvel.zero_()
        mujoco_tyx.make_constraint(device_model, data)
        np.testing.assert_array_equal(data.nefc.numpy(), [nrows, nrows])
        rows = data.efc.J.numpy()[:, :nrows, :model.nv]
        products = data.efc.Jqvel.numpy()[:, :nrows]
        for world in range(2):
            np.testing.assert_allclose(rows[world], expected, atol=2e-6, rtol=2e-6)
            np.testing.assert_allclose(products[world], expected @ velocity, atol=2e-6, rtol=2e-6)
