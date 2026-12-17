"""Exercise simulator URDF metadata at the native scene compile boundary."""

from xml.etree import ElementTree as ET

import numpy as np
import pytest

from phymeo.builders.native_assembly import NativeAssetInstance
from phymeo.builders.scalar_phycore import compile_scalar_template


def compile_xml(tmp_path, xml, *, floating=False):
    return compile_scalar_template(
        NativeAssetInstance("arm", str(tmp_path / "in-memory.urdf"), urdf_xml=xml,
                            drive_mode="scalar_pd", prepare_follower_drives=True, floating=floating),
        timestep=.002, gravity=(0., 0., -9.81), statics=(), integrator="implicitfast",
        capture_visuals=False, capture_frames=True,
    )


MASS = '<inertial><mass value="2"/><inertia ixx=".2" iyy=".3" izz=".4" ixy="0" ixz="0" iyz="0"/></inertial>'


@pytest.mark.parametrize("q_lock", [0., -.125])
def test_locked_slider_retains_frame_and_other_coordinate(tmp_path, q_lock):
    xml = f"""<robot name="gripper"><link name="base"/><link name="stop">{MASS}</link>
    <link name="finger">{MASS}</link><joint name="travel_stop" type="prismatic">
    <parent link="base"/><child link="stop"/><origin xyz=".5 0 0" rpy="0 0 {np.pi/2}"/>
    <axis xyz="1 0 0"/><limit lower="{q_lock}" upper="{q_lock}" effort="2" velocity="1"/>
    </joint><joint name="sibling" type="prismatic"><parent link="stop"/><child link="finger"/>
    <axis xyz="1 0 0"/><limit lower="0" upper=".5" effort="20" velocity="10"/></joint></robot>"""
    template = compile_xml(tmp_path, xml)
    assert [row[0] for row in template.public_joint_bindings] == [
        ("arm::travel_stop", 0, 0, 0, 0), ("arm::sibling", 1, 1, 1, 1)
    ]
    assert template.joint_limits[0][1:3] == (q_lock, q_lock)
    stop, sibling = template.frame_metadata.joints
    assert (stop.source_name, stop.kind, stop.parent_body, stop.child_body) == (
        "travel_stop", "prismatic", "arm::base", "arm::stop"
    )
    np.testing.assert_allclose(stop.parent_anchor[:3], [.5, 0, 0], atol=1e-15)
    assert sibling.source_name == "sibling"


def test_floating_welded_inertia_and_continuous_mimic(tmp_path):
    xml = f"""<robot name="hardware"><link name="footprint"/><link name="chassis">{MASS}</link>
    <link name="driver">{MASS}</link><link name="follower">{MASS}</link>
    <transmission name="arm"><type>transmission_interface/SimpleTransmission</type>
    <joint name="a"/><actuator name="motor"><mechanicalReduction>1</mechanicalReduction>
    </actuator></transmission><ros2_control name="external"/>
    <joint name="base_weld" type="fixed"><parent link="footprint"/><child link="chassis"/>
    <axis xyz="0 0 0"/><limit lower="0" upper="0"/></joint>
    <joint name="a" type="revolute"><parent link="chassis"/><child link="driver"/>
    <axis xyz="0 0 1" rpy="0 0 0"/><limit lower="-1" upper="1" effort="2" velocity="1"/></joint>
    <joint name="b" type="continuous"><parent link="chassis"/><child link="follower"/>
    <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="2" velocity="1"/>
    <mimic joint="a" multiplier="-1"/></joint></robot>"""
    template = compile_xml(tmp_path, xml, floating=True)
    model = template.compilation
    assert [body.mass for body in model.model.bodies] == [0., 2., 2., 2.]
    assert model.mimic == ((0, 1, -1., 0.),)
    assert model.limits[1] == (None, None, 1.)
    assert template.target_bindings[1][1:] == (0, -1., 0.)
    assert tuple(frame.source_name for frame in template.frame_metadata.joints) == ("base_weld", "a", "b")

    root = ET.fromstring(xml)
    root.find("transmission/actuator/mechanicalReduction").text = "2"
    with pytest.raises(NotImplementedError, match="reduction"):
        compile_xml(tmp_path, ET.tostring(root, encoding="unicode"), floating=True)
