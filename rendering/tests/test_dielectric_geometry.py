"""Metre-frame, face-addressable checks for solid and thin-wall boundaries."""

from dataclasses import FrozenInstanceError, replace
import math
import unittest

from phymeo_rendering.dielectric_geometry import (
    DielectricBoundaryError,
    analyze_dielectric_boundary,
    validate_dielectric_boundary,
)
from phymeo_rendering.mesh_data import TriangleMesh


POSITIONS = ((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
FACES = ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))


def tetrahedron(*, positions=POSITIONS, faces=FACES):
    return TriangleMesh(positions, ((0., 0., 1.),)*len(positions), faces, '0'*64)


def codes(report):
    return {issue.code for issue in report.issues}


def unchecked(**changes):
    """Simulate corrupted decoded data without weakening TriangleMesh itself."""
    mesh = tetrahedron()
    for name, value in changes.items():
        object.__setattr__(mesh, name, value)
    return mesh


class DielectricBoundaryTests(unittest.TestCase):
    def test_outward_tetrahedron_has_known_volume_and_immutable_report(self):
        mesh = tetrahedron()
        report = validate_dielectric_boundary(mesh)
        self.assertTrue(report.valid)
        self.assertTrue(report.closed)
        self.assertEqual((report.vertex_count, report.topology_vertex_count, report.face_count, report.component_count), (4, 4, 4, 1))
        self.assertAlmostEqual(report.signed_volume_m3, 1/6)
        self.assertEqual(report.component_signed_volumes_m3, (report.signed_volume_m3,))
        with self.assertRaises(FrozenInstanceError):
            report.closed = False
        self.assertEqual(mesh.triangles, FACES)

    def test_exact_hard_edge_uv_seams_do_not_open_a_closed_mesh(self):
        positions = tuple(POSITIONS[v] for face in FACES for v in face)
        faces = tuple(tuple(range(3*i, 3*i+3)) for i in range(4))
        mesh = tetrahedron(positions=positions, faces=faces)
        report = validate_dielectric_boundary(mesh)
        self.assertEqual(report.vertex_count, 12)
        self.assertEqual(report.topology_vertex_count, 4)
        self.assertAlmostEqual(report.signed_volume_m3, 1/6)
        self.assertEqual(len(mesh.positions), 12)

    def test_small_seam_gap_is_not_tolerance_welded(self):
        positions = tuple(POSITIONS[v] for face in FACES for v in face)
        moved = list(positions)
        moved[0] = (1e-12, 0., 0.)
        faces = tuple(tuple(range(3*i, 3*i+3)) for i in range(4))
        report = analyze_dielectric_boundary(tetrahedron(positions=tuple(moved), faces=faces))
        self.assertFalse(report.closed)
        self.assertIn('open_edge', codes(report))

    def test_open_solid_reports_original_boundary_faces_and_vertices(self):
        report = analyze_dielectric_boundary(tetrahedron(faces=FACES[:3]))
        self.assertFalse(report.valid)
        self.assertFalse(report.closed)
        self.assertIsNone(report.signed_volume_m3)
        edges = [issue for issue in report.issues if issue.code == 'open_edge']
        self.assertEqual(len(edges), 3)
        self.assertTrue(all(len(issue.face_indices) == 1 and len(issue.vertex_indices) == 2 for issue in edges))
        with self.assertRaises(DielectricBoundaryError) as caught:
            validate_dielectric_boundary(tetrahedron(faces=FACES[:3]))
        self.assertEqual(caught.exception.report, report)

    def test_single_thin_wall_is_allowed_and_has_no_volume(self):
        report = validate_dielectric_boundary(tetrahedron(faces=FACES[:1]), thin_walled=True)
        self.assertTrue(report.valid)
        self.assertFalse(report.closed)
        self.assertIsNone(report.signed_volume_m3)
        self.assertEqual(report.component_signed_volumes_m3, (None,))

    def test_thin_wall_still_requires_adjacent_winding(self):
        report = analyze_dielectric_boundary(tetrahedron(faces=(FACES[0], tuple(reversed(FACES[1])))), thin_walled=True)
        self.assertIn('inconsistent_winding', codes(report))

    def test_one_reversed_face_reports_that_face(self):
        report = analyze_dielectric_boundary(tetrahedron(faces=(tuple(reversed(FACES[0])), *FACES[1:])))
        issues = [issue for issue in report.issues if issue.code == 'inconsistent_winding']
        self.assertEqual(len(issues), 3)
        self.assertTrue(all(0 in issue.face_indices for issue in issues))

    def test_fully_inward_boundary_is_rejected_even_when_edges_are_closed(self):
        report = analyze_dielectric_boundary(tetrahedron(faces=tuple(tuple(reversed(f)) for f in FACES)))
        self.assertTrue(report.closed)
        self.assertEqual(codes(report), {'inward_component'})
        self.assertAlmostEqual(report.signed_volume_m3, -1/6)

    def test_baked_mirror_requires_winding_reversal(self):
        positions = tuple((-x, y, z) for x, y, z in POSITIONS)
        report = analyze_dielectric_boundary(tetrahedron(positions=positions))
        self.assertIn('inward_component', codes(report))
        fixed = validate_dielectric_boundary(tetrahedron(positions=positions, faces=tuple(tuple(reversed(f)) for f in FACES)))
        self.assertAlmostEqual(fixed.signed_volume_m3, 1/6)

    def test_shading_normals_do_not_choose_geometric_inside(self):
        mesh = replace(tetrahedron(), normals=((0., 0., -1.),)*4)
        self.assertTrue(validate_dielectric_boundary(mesh).valid)

    def test_volume_is_stable_under_translation_and_scales_in_cubic_metres(self):
        positions = tuple((x*0.002+10000, y*0.002-20000, z*0.002+30000) for x,y,z in POSITIONS)
        report = validate_dielectric_boundary(tetrahedron(positions=positions))
        self.assertAlmostEqual(report.signed_volume_m3/(0.002**3), 1/6, places=8)

    def test_disconnected_outward_solids_are_validated_individually(self):
        positions = POSITIONS + tuple((x+3,y,z) for x,y,z in POSITIONS)
        faces = FACES + tuple(tuple(v+4 for v in f) for f in FACES)
        report = validate_dielectric_boundary(tetrahedron(positions=positions, faces=faces))
        self.assertEqual(report.component_count, 2)
        self.assertEqual(len(report.component_signed_volumes_m3), 2)
        self.assertAlmostEqual(report.signed_volume_m3, 1/3)

    def test_positive_total_does_not_hide_an_inward_component(self):
        positions = POSITIONS + tuple((x*0.5+3,y*0.5,z*0.5) for x,y,z in POSITIONS)
        faces = FACES + tuple(tuple(v+4 for v in reversed(f)) for f in FACES)
        report = analyze_dielectric_boundary(tetrahedron(positions=positions, faces=faces))
        self.assertGreater(report.signed_volume_m3, 0)
        self.assertIn('inward_component', codes(report))
        self.assertTrue(all(v >= 4 for issue in report.issues if issue.code == 'inward_component' for v in issue.face_indices))

    def test_three_faces_on_one_edge_are_nonmanifold_for_solid_and_thin(self):
        positions = ((0.,0.,0.), (1.,0.,0.), (0.,1.,0.), (0.,0.,1.), (0.,-1.,0.))
        faces = ((0,1,2), (1,0,3), (0,1,4))
        for thin in (False, True):
            with self.subTest(thin=thin):
                report = analyze_dielectric_boundary(tetrahedron(positions=positions, faces=faces), thin_walled=thin)
                self.assertIn('nonmanifold_edge', codes(report))

    def test_two_closed_solids_touching_at_a_vertex_are_nonmanifold(self):
        positions = POSITIONS + tuple((-x,-y,-z) for x,y,z in POSITIONS[1:])
        second = tuple(tuple(0 if v == 0 else v+3 for v in reversed(f)) for f in FACES)
        report = analyze_dielectric_boundary(tetrahedron(positions=positions, faces=FACES+second))
        self.assertIn('nonmanifold_vertex', codes(report))
        self.assertNotIn('nonmanifold_edge', codes(report))

    def test_disconnected_face_fans_are_not_a_thin_wall_manifold(self):
        positions = POSITIONS + ((-1.,0.,0.),(0.,-1.,0.))
        report = analyze_dielectric_boundary(tetrahedron(positions=positions, faces=((0,1,2),(0,4,5))), thin_walled=True)
        self.assertIn('nonmanifold_vertex', codes(report))

    def test_duplicate_face_is_reported_including_reversed_duplicate(self):
        for duplicate in (FACES[0], tuple(reversed(FACES[0]))):
            report = analyze_dielectric_boundary(tetrahedron(faces=FACES+(duplicate,)))
            issue = next(i for i in report.issues if i.code == 'duplicate_face')
            self.assertEqual(issue.face_indices, (0, 4))

    def test_closed_flat_double_sheet_has_zero_volume(self):
        positions = ((0.,0.,0.), (1.,0.,0.), (0.,1.,0.), (1.,1.,0.))
        report = analyze_dielectric_boundary(tetrahedron(positions=positions))
        self.assertIn('zero_volume', codes(report))

    def test_defensive_finite_position_and_face_diagnostics(self):
        for value in (math.nan, math.inf, True):
            with self.subTest(value=value):
                report = analyze_dielectric_boundary(unchecked(positions=((value,0.,0.), *POSITIONS[1:])))
                self.assertIn('invalid_position', codes(report))
                self.assertIn('invalid_face_position', codes(report))

    def test_defensive_invalid_indices_are_face_addressable(self):
        for index in (-1, 4, True, 1.5):
            with self.subTest(index=index):
                report = analyze_dielectric_boundary(unchecked(triangles=((index,1,2), *FACES[1:])))
                issue = next(i for i in report.issues if i.code == 'invalid_index')
                self.assertEqual(issue.face_indices, (0,))

    def test_defensive_degenerate_faces_are_rejected_for_thin_walls(self):
        mesh = unchecked(triangles=((0,0,1),))
        report = analyze_dielectric_boundary(mesh, thin_walled=True)
        self.assertIn('degenerate_face', codes(report))
        self.assertFalse(report.valid)

    def test_defensive_normal_validation(self):
        for normal in ((math.nan,0.,1.), (0.,0.,0.), (0.,0.,2.)):
            report = analyze_dielectric_boundary(unchecked(normals=(normal, *((0.,0.,1.),)*3)))
            self.assertIn('invalid_normal', codes(report))
        self.assertIn('normal_count', codes(analyze_dielectric_boundary(unchecked(normals=()))))

    def test_types_are_explicit(self):
        with self.assertRaises(TypeError):
            analyze_dielectric_boundary(object())
        with self.assertRaises(TypeError):
            analyze_dielectric_boundary(tetrahedron(), thin_walled=1)


if __name__ == '__main__':
    unittest.main()
