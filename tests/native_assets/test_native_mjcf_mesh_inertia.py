"""Compiler regressions for body-frame inertia inferred from MJCF geoms."""

from xml.etree import ElementTree as ET

import numpy as np

from phymeo.builders._mjcf_geom_inertia import infer_geom_inertia
from phymeo.builders._native_mesh import mesh_from_arrays
from phymeo.builders._phycore_stl import compile_convex_mesh
from phymeo.builders.native_assembly import NativeStaticShape
from phymeo.dynamics.rotation import quaternion_matrix


def test_default_mesh_pyramids_and_composed_inertial_frame():
    # Two separated solids distinguish MuJoCo's legacy pyramids from the convex
    # hull and exact signed-volume policies. Geom transforms are body-local.
    vertices = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
    faces = np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)])
    mesh = mesh_from_arrays("pair", np.vstack((vertices, vertices * .5 + [3, 2, 0])),
                            np.vstack((faces, faces + 4)))
    shape = NativeStaticShape("pair", "mesh", (1.75, 1.25, .5), (1, -1, .2),
                              (0, 0, 2**-.5, 2**-.5), mesh=compile_convex_mesh(mesh))
    ball = NativeStaticShape("ball", "sphere", (.2,), (-1, 0, 0))
    excluded = NativeStaticShape("other", "sphere", (1.,))
    body = ET.fromstring('<body><geom density="4" contype="0" conaffinity="0"/>'
                         '<geom mass="2" density="1"/><geom group="4"/></body>')
    mass, center, moments, frame = infer_geom_inertia(
        "body", zip(body.findall("geom"), [shape, ball, excluded], strict=True),
        group_range=(0, 2),
    )
    basis = quaternion_matrix(np.array([frame]))[0]
    # mjModel.body_mass, body_ipos, and the rotated principal tensor from MuJoCo 3.8.
    np.testing.assert_allclose(mass, 5.693315893157465, rtol=1e-10)
    np.testing.assert_allclose(center, [-.3286118954, .2117341852, .2847261991], atol=1e-9)
    np.testing.assert_allclose((basis * moments) @ basis.T, [
        [4.5209311455, 2.0414934477, -.7681410656],
        [2.0414934477, 3.5328854485, .0659918615],
        [-.7681410656, .0659918615, 7.2894866496],
    ], rtol=0, atol=4e-8)
