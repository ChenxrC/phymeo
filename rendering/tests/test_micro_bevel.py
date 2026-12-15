"""Independent shape and shading checks on welded and split hard surfaces."""

from collections import Counter
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from phymeo_rendering.mesh_data import TriangleMesh
from phymeo_rendering.micro_bevel import micro_bevel


def fold():
    # Top plane faces +Z. Upright plane faces +Y. UV discontinuity at shared X.
    return TriangleMesh(
        ((0., 0., 0.), (1., 0., 0.), (0., 1., 0.),
         (1., 0., 0.), (0., 0., 0.), (0., 0., 1.)),
        ((0., 0., 1.),) * 3 + ((0., 1., 0.),) * 3,
        ((0, 1, 2), (3, 4, 5)), 'f' * 64,
        ((0., 0.), (1., 0.), (0., 1.), (3., 0.), (2., 0.), (2., 1.)))


def cube():
    xyz, normals, triangles = [], [], []
    for axis in range(3):
        for sign in (-1, 1):
            normal = np.eye(3)[axis] * sign
            u = np.eye(3)[(axis + 1) % 3]
            v = np.cross(normal, u)
            base = len(xyz)
            xyz.extend(tuple(normal + i*u + j*v) for i,j in ((-1,-1), (1,-1), (1,1), (-1,1)))
            normals.extend([tuple(normal)] * 4)
            triangles.extend(((base,base+1,base+2), (base,base+2,base+3)))
    return TriangleMesh(tuple(xyz), tuple(normals), tuple(triangles), 'e' * 64)


def area(mesh):
    triangle = np.array(mesh.positions)[np.array(mesh.triangles)]
    cross = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    return np.linalg.norm(cross, axis=1).sum() * .5


class HardEdgeTests(TestCase):
    def test_winding_planes_and_chart_interpolation(self):
        mesh = fold()
        result = micro_bevel(mesh, width_m=.02)
        self.assertEqual(result.edge_count, 1)
        self.assertEqual(mesh, fold())
        self.assertAlmostEqual(area(result), area(mesh), places=13)
        normal = np.array(result.normals)
        np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1., atol=1e-12)
        for tri in result.triangles:
            ids = list(tri)
            p = np.array(result.positions)[ids]
            uv = np.array(result.texcoords)[ids]
            n = np.cross(p[1]-p[0], p[2]-p[0])
            if n[2] > 0:
                np.testing.assert_allclose(p[:, 2], 0.)
                np.testing.assert_allclose(uv, p[:, :2], atol=1e-14)
            else:
                self.assertGreater(n[1], 0)
                np.testing.assert_allclose(p[:, 1], 0.)
                np.testing.assert_allclose(uv, p[:, (0, 2)] + [2., 0.], atol=1e-14)
        for p, n in zip(result.positions, normal):
            if p[1] == p[2] == 0:
                np.testing.assert_allclose(n, [0., 2**-.5, 2**-.5], atol=1e-14)
            elif p[1] >= .02:
                np.testing.assert_allclose(n, [0., 0., 1.])
            elif p[2] >= .02:
                np.testing.assert_allclose(n, [0., 1., 0.])
        self.assertTrue(any(abs(p[1]-.02)<1e-12 for p in result.positions))

    def test_closed_cube_no_cracks_no_diagonal_rounding(self):
        mesh = cube()
        result = micro_bevel(mesh, width_m=.0004)
        self.assertEqual(result.edge_count, 12)
        self.assertIsNone(result.texcoords)
        self.assertAlmostEqual(area(result), 24., places=12)
        for pt, n in zip(result.positions[:24], result.normals):
            np.testing.assert_allclose(n, np.array(pt)/np.sqrt(3), atol=1e-12)
        # Every geometric edge and its reverse must still coincide in glTF FLOAT.
        points = list(map(tuple, np.array(result.positions, '<f4')))
        directed = Counter((points[a], points[b]) for t in result.triangles
                           for a,b in zip(t, (t[1], t[2], t[0])))
        self.assertEqual(set(directed.values()), {1})
        self.assertTrue(all((b,a) in directed for a,b in directed))
        # Reconstruction survives the renderer's immutable mesh constraints.
        TriangleMesh(result.positions, result.normals, result.triangles,
                     mesh.source_sha256, result.texcoords)

    def test_no_op_cases(self):
        mesh = fold()
        shared = (0., 2**-.5, 2**-.5)
        smooth = replace(mesh, normals=(shared,) * 6)
        lone = replace(mesh, triangles=mesh.triangles[:1])
        duplicate = replace(mesh, triangles=mesh.triangles + mesh.triangles[:1])
        reversed_face = replace(mesh, triangles=((0, 1, 2), (4, 3, 5)))
        for src, opts in ((mesh, {'width_m':0}), (mesh, {'angle_deg':91.}),
                          (smooth, {}), (lone, {}), (duplicate, {}), (reversed_face, {})):
            result = micro_bevel(src, **{'width_m':.1, **opts})
            self.assertEqual(result.edge_count, 0)
            for key in ('positions','normals','triangles','texcoords'):
                self.assertEqual(getattr(result, key),getattr(src, key))

    def test_unrelated_geometry_touching_at_point_keeps_original_normal(self):
        m = fold()
        weld = TriangleMesh(m.positions + ((0., 0., 0.), (-1., 0., 0.), (0., -1., 0.)),
                            m.normals + ((0., 0., 1.),) * 3, m.triangles + ((6, 7, 8),),
                            m.source_sha256)
        result = micro_bevel(weld, width_m=.01)
        self.assertEqual(result.edge_count, 1)
        self.assertIn((6, 7, 8), result.triangles)
        self.assertEqual(result.normals[6:9], weld.normals[6:9])
        self.assertEqual(result.normals[0], m.normals[0])
        self.assertEqual(result.normals[4], m.normals[4])

    def test_adjacent_seamless_faces_reuse_indices_on_split_diagonal(self):
        m = cube()
        result = micro_bevel(m, width_m=.1)
        # The first quad is split on the diagonal 0→2. Its two original
        # triangles must reference the same new indices on both sides.
        a, b = np.array(m.positions)[[0, 2]]
        pt = a + (b-a) * (.1 / np.linalg.norm(b-a))
        indices = np.flatnonzero(np.linalg.norm(result.positions - pt, axis=1) < 1e-10)
        self.assertEqual(len(indices), 1)
        index = indices[0]
        edges = [(i,j) for tri in result.triangles for i,j in zip(tri, (tri[1],tri[2],tri[0]))]
        self.assertIn((index, 0), edges)
        self.assertIn((0, index), edges)

    def test_tiny_and_oversized_widths(self):
        mesh = fold()
        capped = micro_bevel(mesh, width_m=100.)
        self.assertAlmostEqual(area(capped), 1.)
        with self.assertRaisesRegex(ValueError, 'FLOAT'):
            micro_bevel(mesh, width_m=1e-20)

    def test_input_and_mesh_budgets(self):
        for option in ({'width_m':True}, {'width_m':-1.}, {'angle_deg':180}, {'angle_deg':0.},
                       {'angle_deg':float('nan')}, {'width_m':float('inf')}):
            with self.assertRaises((ValueError, TypeError)):
                micro_bevel(fold(), **{'width_m':.1, **option})
        with self.assertRaises(TypeError):
            micro_bevel(None, width_m=.1)
        for field in ('_MAX_VERTICES', '_MAX_TRIANGLES'):
            with patch('phymeo_rendering.micro_bevel.'+field, 7):
                with self.assertRaisesRegex(ValueError, 'budget'):
                    micro_bevel(fold(), width_m=.02)
