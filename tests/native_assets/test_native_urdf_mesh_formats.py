"""Native URDF mesh geometry, path resolution and inferred mass properties."""

import struct
from pathlib import Path

import numpy as np
import pytest

from phymeo.builders._native_mesh import read_mesh
from phymeo.builders.native_assembly import NativeAssetInstance
from phymeo.builders.primitive_phycore import compile_phymeo_native
from phymeo.builders.scalar_phycore import compile_scalar_template
from phymeo.dynamics.rotation import quaternion_matrix

POINTS = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype="<f4")
FACES = np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)], dtype="<i4")


def write_tetra(path):
    if path.suffix == ".obj":
        path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
                        "f -4 -2 -3\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
    else:
        path.write_bytes(struct.pack("<4i", 4, 0, 0, 4) + POINTS.tobytes() + FACES.tobytes())


@pytest.mark.parametrize("ext", ["obj", "msh"])
def test_uri_stripping_visual_collision_and_inferred_inertia(tmp_path, ext):
    folder = tmp_path / "geometry"
    folder.mkdir()
    mesh = folder / f"tet.{ext}"
    write_tetra(mesh)
    geometry = f'<geometry><mesh filename="package://robot/other/{mesh.name}" scale="-.2 .3 .4"/></geometry>'
    xml = f'''<robot name="arm"><mujoco><compiler strippath="true" meshdir="geometry"
        discardvisual="false"/></mujoco><link name="base"/><link name="tip">
        <visual>{geometry}</visual><collision>{geometry}</collision></link>
        <joint name="j" type="continuous"><parent link="base"/><child link="tip"/>
        <axis xyz="0 0 1"/></joint></robot>'''
    instance = NativeAssetInstance("robot", str(tmp_path / "arm.urdf"), urdf_xml=xml)
    template = compile_scalar_template(instance, statics=(), timestep=.002, gravity=(0, 0, -9.81),
                                       integrator="euler", capture_visuals=True, capture_frames=True)
    model = template.compilation.model
    body = model.bodies[-1]
    assert body.mass == pytest.approx(4.)  # rho * abs(sx * sy * sz) / 6
    np.testing.assert_allclose(body.com, [-.05, .075, .1], rtol=1e-6)
    edge = np.array([-.2, .3, .4])
    covariance = (4 * np.diag(edge**2) - np.outer(edge, edge)) / 80
    inertia = body.mass * (np.trace(covariance) * np.eye(3) - covariance)
    np.testing.assert_allclose(sorted(body.inertia), np.linalg.eigvalsh(inertia), rtol=1e-6)
    display = template.visual_scene
    authored, = [g for g in display.instances if g.source_role == "urdf_visual"]
    visual = next(v for v in display.meshes if v.name == authored.mesh)
    np.testing.assert_allclose(visual.vertices, POINTS * edge)
    np.testing.assert_array_equal(visual.triangles, FACES[:, [0, 2, 1]])
    np.testing.assert_array_equal(model.meshes[0].visual.triangles, visual.triangles)


def test_obj_quad_and_independent_corner_indices(tmp_path):
    path = tmp_path / "quad.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\n"
                    "f 1/1/1 2/1/1 3/1/1 4/1/1\n")
    np.testing.assert_array_equal(read_mesh("quad", path).triangles, [[0, 1, 2], [0, 2, 3]])


def test_native_obj_has_no_standalone_collision_triangle_limit(tmp_path):
    # The standalone collision model caps faces at 128. The native hull owns its own storage.
    n = 48
    angle = np.arange(n) * (2 * np.pi / n)
    vertices = [(np.cos(a), np.sin(a), z) for z in (0, 1) for a in angle]
    vertices += [(0, 0, 0), (0, 0, 1)]
    obj = [f"v {x} {y} {z}" for x, y, z in vertices]
    for i in range(n):
        a, b = i + 1, (i + 1) % n + 1
        obj.extend([f"f {a} {b} {b+n} {a+n}", f"f {2*n+1} {b} {a}", f"f {2*n+2} {a+n} {b+n}"])
    path = tmp_path / "cylinder.obj"
    path.write_text("\n".join(obj))
    assert read_mesh("cylinder", path).triangles.shape == (4 * n, 3)


def test_original_urdf_and_mjcf_robot_meshes_have_the_same_link_local_vertices():
    directory = Path(__file__).parent.parent / "reference_newton/robot/mesh_assets"
    compiled = []
    for filename in ("mesh_arm.urdf", "mesh_arm.xml"):
        asset = NativeAssetInstance("robot", str(directory / filename))
        template = compile_phymeo_native(assets=(asset,), rigid_shapes=(), static_shapes=(),
                                         timestep=.002, gravity=(0, 0, -9.81), integrator="euler",
                                         cpu=True, capture_visuals=True)
        model = template.compilation
        local = {}
        for name, _, _, _, pos, quat, _, _, mesh_id in model.geom_rows:
            mesh = model.model.meshes[mesh_id].visual
            rotation = quaternion_matrix(np.array([quat]))[0]
            local[name] = mesh.vertices @ rotation.T + pos
        compiled.append(local)
    urdf, mjcf = compiled
    assert urdf.keys() == mjcf.keys() == {"robot::bracket", "robot::root_marker"}
    for name in urdf:
        np.testing.assert_allclose(urdf[name], mjcf[name], rtol=1e-7, atol=1e-8)


def test_msh_vertex_only_with_normals_and_uvs(tmp_path):
    path = tmp_path / "points.msh"
    uvs = np.array([(0, 0), (1, 0), (0, 1), (1, 1)], dtype="<f4")
    path.write_bytes(struct.pack("<4i", 4, 4, 4, 0) + POINTS.tobytes()
                     + np.zeros_like(POINTS).tobytes() + uvs.tobytes())
    mesh = read_mesh("tet", path)
    np.testing.assert_array_equal(mesh.uvs, uvs)
    a, b, c = mesh.vertices[mesh.triangles].transpose(1, 0, 2)
    assert np.all(np.einsum("ij,ij->i", np.cross(b - a, c - a), a - POINTS.mean(axis=0)) > 0)


@pytest.mark.parametrize("corruption", ["negative-count", "truncated", "index"])
def test_invalid_msh_fails_during_loading(tmp_path, corruption):
    path = tmp_path / "bad.msh"
    write_tetra(path)
    data = bytearray(path.read_bytes())
    if corruption == "negative-count":
        struct.pack_into("<i", data, 12, -1)
    elif corruption == "truncated":
        data.pop()
    else:
        struct.pack_into("<i", data, len(data) - 4, 4)
    path.write_bytes(data)
    with pytest.raises(ValueError, match="counts|index"):
        read_mesh("bad", path)
