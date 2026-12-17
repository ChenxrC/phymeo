"""Reference constraint weights for an independent sliding body with rotor inertia."""
import numpy as np
import pytest

from phymeo import sim


@pytest.mark.parametrize("joint,expected_body,expected_dof", [
    ('axis="0 0 1"', 1., 1.),
    ('axis=".6 .8 0"', 1 / 4.2, 1 / 1.4),
    ('axis="0 0 1" pos=".1 0 0"', 1 / 4.2, 1 / 1.4),
])
def test_slider_reference_weight(tmp_path, joint, expected_body, expected_dof):
    path = tmp_path / "slider.xml"
    path.write_text(f"""<mujoco><worldbody><body name="slider">
        <joint name="z" type="slide" {joint} armature=".4"/>
        <geom type="sphere" size=".05" mass="1"/>
        </body></worldbody></mujoco>""")
    builder = sim.ModelBuilder()
    builder.add_mjcf(path, name="slider")
    dofs, bodies = builder.finalize(device="cpu").multibody_template.compilation.inverse_weights
    np.testing.assert_allclose(dofs, [expected_dof])
    np.testing.assert_allclose(bodies, [[expected_body, 0.]])
