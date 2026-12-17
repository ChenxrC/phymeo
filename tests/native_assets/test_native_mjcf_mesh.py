import struct

import numpy as np
import pytest

from phymeo import compile_phymeo_native
from phymeo.builders.native_assembly import NativeAssetInstance

POINTS = np.array([[1, 0, 0], [2, 0, 0], [1, 1, 0], [1, 0, 1]], dtype=np.float32)
TRIANGLES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)


def write_mesh(path):
    if path.suffix == ".obj":
        path.write_text("".join("v %g %g %g\n" % tuple(p) for p in POINTS)
                        + "".join("f %d %d %d\n" % tuple(f + 1) for f in TRIANGLES))
    elif path.suffix == ".msh":
        path.write_bytes(struct.pack("<4i", 4, 0, 0, 4) + POINTS.astype("<f4").tobytes()
                         + TRIANGLES.astype("<i4").tobytes())
    else:
        path.write_bytes(bytes(80) + struct.pack("<I", 4)
                         + b"".join(struct.pack("<12fH", 0., 0., 0., *POINTS[t].ravel(), 0)
                                    for t in TRIANGLES))


def compile_model(path, asset, world, *, compiler="", defaults="", visuals=True):
    path.write_text(f"<mujoco>{compiler}{defaults}<asset>{asset}</asset><worldbody>{world}</worldbody></mujoco>")
    return compile_phymeo_native(
        timestep=.002, gravity=(0., 0., -9.81), integrator="implicitfast",
        assets=(NativeAssetInstance("arm", str(path), drive_mode="scalar_pd"),),
        capture_visuals=visuals, capture_frames=True, static_shapes=(), rigid_shapes=(), cpu=True,
    )


@pytest.mark.parametrize("extension", [".obj", ".stl", ".msh"])
@pytest.mark.parametrize("joint", ['<joint name="slide" type="slide" range="-2 2"/>', '<freejoint name="base"/>'])
def test_file_mesh_shared_in_collision_and_display_with_derived_inertia(tmp_path, extension, joint):
    directory = tmp_path / "robot-meshes"
    directory.mkdir()
    write_mesh(directory / ("part" + extension))
    # The filename exists only beneath meshdir; assetdir and model directory have no mesh.
    template = compile_model(
        tmp_path / "robot.xml", f'<mesh file="part{extension}" scale="2 3 4"/>',
        f'<body name="link">{joint}<geom name="first" mesh="part"/>'
        '<geom name="second" type="mesh" mesh="part" pos="1 2 3"/>'
        '<geom name="display" class="display" mesh="part" pos="4 5 6"/></body>',
        compiler='<compiler assetdir="unused" meshdir="robot-meshes"/>',
        defaults='<default><default class="display"><geom contype="0" conaffinity="0" mass="0" '
                 'rgba=".9 .3 .2 .5"/></default></default>',
    )
    assert [g.geom_name for g in template.compilation.collision_source.geoms] == ["arm::first", "arm::second"]
    scene = template.visual_scene
    assert len(scene.meshes) == 1
    mesh = scene.meshes[0]
    np.testing.assert_array_equal(np.unique(mesh.vertices, axis=0), np.unique(POINTS * [2, 3, 4], axis=0))
    assert [i.mesh for i in scene.instances] == [mesh.name] * 3
    assert scene.instances[-1].rgba == (.9, .3, .2, .5)
    assert scene.instances[-1].position == (4., 5., 6.)
    if hasattr(template.compilation, "geom_rows"):
        assert [r[-1] for r in template.compilation.geom_rows] == [0, 0]
        assert template.compilation.model.bodies[0].mass == pytest.approx(8000.)
    else:
        body, = template.compilation.bodies
        assert body.shapes[0].mesh is body.shapes[1].mesh
        assert body.mass == pytest.approx(8000.)


@pytest.mark.parametrize("fixed_body", [False, True])
def test_fixed_mesh_without_coordinates_and_assetdir_default(tmp_path, fixed_body):
    path = tmp_path / "assets"
    path.mkdir()
    write_mesh(path / "part.obj")
    geom = '<geom name="fixed" mesh="part" pos="2 0 0"/>'
    world = f'<body name="base">{geom}</body>' if fixed_body else geom
    model = compile_model(tmp_path / "input.xml", '<mesh file="part.obj"/>', world,
                          compiler='<compiler assetdir="assets"/>')
    assert model.joint_bindings == ()
    assert model.compilation.collision_source.geoms[0].body_name == ("arm::base" if fixed_body else None)
    assert model.visual_scene.instances[0].position == (2., 0., 0.)


@pytest.mark.parametrize("with_faces", [False, True])
def test_inline_mesh_with_reference_pose_and_mirrored_scale(tmp_path, with_faces):
    vertices = " ".join(map(str, POINTS.ravel()))
    faces = 'face="' + " ".join(map(str, TRIANGLES.ravel())) + '"' if with_faces else ""
    asset = f'<mesh name="part" vertex="{vertices}" {faces} refpos="1 0 0" refquat="1 0 0 1" scale="-2 3 4"/>'
    world = '<body name="link"><joint name="j"/><geom name="mesh" mesh="part" euler="0 0 90"/></body>'
    template = compile_model(tmp_path / "model.xml", asset, world)
    mesh, = template.visual_scene.meshes
    expected = np.array([[0., 0., 0.], [0., -3., 0.], [-2., 0., 0.], [0., 0., 4.]])
    # Face indices can be reordered by the hull compiler, but XYZ components stay paired.
    assert sorted(map(tuple, np.round(mesh.vertices, 6))) == sorted(map(tuple, expected))
    triangles = mesh.vertices[mesh.triangles]
    signed = np.sum(np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2]))) / 6
    assert signed == pytest.approx(4.)
    np.testing.assert_allclose(template.visual_scene.instances[0].rotation_xyzw,
                               (0., 0., 2**-.5, 2**-.5))
