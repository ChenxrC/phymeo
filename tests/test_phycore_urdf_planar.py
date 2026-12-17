"""Public planar coordinates and native joint geometry in the PhyCore compiler."""
import numpy as np
import pytest

from phymeo.builders.native_assembly import NativeAssetInstance
from phymeo.builders.primitive_phycore import compile_phymeo_native


@pytest.mark.parametrize("normal", [(0, 0, 1), (0, -1, 0), (1, 2, 3)])
def test_planar_coordinates_precede_hinge(tmp_path, normal):
    inertia = '<inertial><mass value="1"/><inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/></inertial>'
    path = tmp_path / "mixed.urdf"
    path.write_text(
        '<robot name="mixed"><link name="base"/><link name="plate">' + inertia +
        '</link><link name="tip">' + inertia + '</link>'
        '<joint name="plane" type="planar"><parent link="base"/><child link="plate"/>'
        f'<axis xyz="{" ".join(map(str, normal))}"/></joint>'
        '<joint name="hinge" type="revolute"><parent link="plate"/><child link="tip"/>'
        '<axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="2"/></joint></robot>'
    )
    template = compile_phymeo_native(
        assets=(NativeAssetInstance("arm", str(path), drive_mode="scalar_pd"),),
        timestep=.002, gravity=(0., 0., 0.), integrator="euler",
        rigid_shapes=(), static_shapes=(), capture_frames=True,
    )
    assert template.joint_dimensions == ((3, 3), (1, 1))
    assert [(row[0], row[2], row[3]) for row in template.joint_bindings] == [
        ("arm::plane", 0, 0), ("arm::hinge", 3, 3),
    ]
    u, v, yaw, hinge = template.compilation.native_joints
    assert u[:2] == v[:2] and u[1] == "slide"
    assert yaw[:2] == (u[0], "hinge")
    np.testing.assert_allclose(yaw[3], normal / np.linalg.norm(normal))
    assert hinge[0] != u[0]
    axes = np.asarray([u[3], v[3]])
    np.testing.assert_allclose(axes @ axes.T, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(np.cross(*axes), normal / np.linalg.norm(normal), atol=1e-12)
    frame = next(frame for frame in template.frame_metadata.joints if frame.kind == "d6")
    assert frame.dof_dimensions == (2, 1)
    np.testing.assert_allclose(frame.dof_axes, [*axes, yaw[3]])


@pytest.mark.parametrize("floating_base", [False, True])
def test_internal_free_binding_is_distinct_from_world_root(tmp_path, floating_base):
    inertia = '<inertial><mass value="1"/><inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/></inertial>'
    source = ('<robot name="r"><link name="base">' + inertia + '</link><link name="tip">' + inertia +
              '</link><joint name="socket" type="floating"><parent link="base"/><child link="tip"/>'
              '<origin xyz="0 .1 .2"/><limit effort="100" velocity="2"/>'
              '<dynamics damping="0" friction="0"/></joint></robot>')
    path = tmp_path / 'robot.urdf'
    path.write_text(source)
    def compile_asset():
        return compile_phymeo_native(
            assets=(NativeAssetInstance('arm', str(path), floating=floating_base, drive_mode="scalar_pd"),),
            timestep=.002, gravity=(0., 0., -9.8), integrator='euler',
            rigid_shapes=(), static_shapes=(), capture_frames=True)
    template = compile_asset()
    assert [(row[0], width) for row, width in template.public_joint_bindings] == [('arm::socket', (7, 6))]
    assert template.frame_metadata.urdf_roots == (('arm', 'arm::base', 7 if floating_base else 0,
                                                  6 if floating_base else 0),)
    frame, = template.frame_metadata.joints
    assert (frame.parent_body, frame.child_body, frame.kind) == ('arm::base', 'arm::tip', 'free')
    path.write_text(source.replace('<limit effort=', '<limit lower="-1" effort='))
    with pytest.raises(ValueError, match='scalar position limits cannot bound a floating joint'):
        compile_asset()
