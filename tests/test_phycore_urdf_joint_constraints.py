"""Regression cases for the native URDF import path used by the P2PE adapter."""
import pytest

from phymeo.builders.native_assembly import NativeAssetInstance, NativeJointInput
from phymeo.builders.primitive_phycore import compile_phymeo_native


def compile_sliders(tmp_path, joints, inputs=()):
    path = tmp_path / "sliders.urdf"
    inertia = '<inertial><mass value="1"/><inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/></inertial>'
    rows = ['<robot name="r"><link name="base"/>']
    for name, lo, hi, tag in joints:
        rows.append(f'<link name="{name}">{inertia}</link><joint name="{name}" type="prismatic">'
                    f'<parent link="base"/><child link="{name}"/><axis xyz="1 0 0"/>'
                    f'<limit lower="{lo}" upper="{hi}" velocity="1" effort="3"/>{tag}</joint>')
    path.write_text("".join(rows) + "</robot>")
    return compile_phymeo_native(
        assets=(NativeAssetInstance("probe", str(path), drive_mode="scalar_pd", joints=inputs,
                                    prepare_follower_drives=True),), timestep=.001, gravity=(0., 0., 0.),
        integrator="euler", rigid_shapes=(), static_shapes=(), capture_frames=True)


@pytest.mark.parametrize("tag", ['<calibration rising=".15"/>',
                                 '<safety_controller soft_lower_limit="-.5" soft_upper_limit=".5" k_velocity="2"/>'])
def test_controller_metadata_is_reported_without_changing_limits(tmp_path, tag):
    template = compile_sliders(tmp_path, [("slide", -1, 1, tag)])
    assert template.joint_limits[0][1:3] == (-1, 1)
    assert any(tag[1:].split()[0] in note and "not enforced" in note
               for note in template.import_diagnostics)


def test_touching_mimic_limits_keep_both_sliders_and_equality(tmp_path):
    follower = '<mimic joint="leader" multiplier="1" offset="0"/>'
    template = compile_sliders(tmp_path, [("leader", 0, .04, ""), ("guard", -.04, 0, follower)])
    assert [b[0] for b in template.joint_bindings] == ["probe::leader", "probe::guard"]
    assert template.compilation.mimic == ((0, 1, 1., 0.),)
    assert [row[1:3] for row in template.joint_limits] == [(0., .04), (-.04, 0.)]
    assert [frame.kind for frame in template.frame_metadata.joints] == ["prismatic", "prismatic"]
    with pytest.raises(ValueError, match="empty movable intersection"):
        compile_sliders(tmp_path, [("leader", 0, .04, ""), ("guard", -.04, -.001, follower)])


def test_point_limit_keeps_mimic_and_explicit_input(tmp_path):
    follower = '<mimic joint="leader" multiplier="1" offset="0"/>'
    template = compile_sliders(tmp_path, [("leader", -1, 1, ""), ("guard", .25, .25, follower)],
                               (NativeJointInput("leader", lower_limit=.25, upper_limit=.25, position=.25),))
    assert template.compilation.mimic == ((0, 1, 1., 0.),)
    assert [row[1:3] for row in template.joint_limits] == [(.25, .25), (.25, .25)]
    assert template.compilation.joints[0].position == .25


@pytest.mark.parametrize("bounds", [(1, -1), (1., 1.000000001), (1.e40, 1.e40)])
def test_invalid_or_unrepresentable_ranges_do_not_become_stops(tmp_path, bounds):
    with pytest.raises(ValueError, match="limit|FP32"):
        compile_sliders(tmp_path, [("slide", *bounds, "")])
