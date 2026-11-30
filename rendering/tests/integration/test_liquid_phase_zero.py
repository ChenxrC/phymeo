"""Actual authored geometry and material consumers for the liquid foundation.

These tests prove input/preparation seams, not transparent GPU image accuracy.
"""

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from phymeo_rendering import DielectricMaterial
from phymeo_rendering.assets import Mesh
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.backends._native_resident import _LIMITS
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.dielectric_geometry import (
    DielectricBoundaryError, validate_dielectric_boundary,
)
from phymeo_rendering.gltf_dielectric import dielectric_from_gltf, dielectric_to_gltf
from phymeo_rendering.mesh_data import load_mesh
from phymeo_rendering.scene import Instance, VisualScene


class LiquidPhaseZeroIntegrationTests(unittest.TestCase):
    def setUp(self):
        fixture = Path(__file__).resolve().parents[1] / 'fixtures/g1/block.gltf'
        self.mesh = Mesh('block', fixture.as_uri())
        self.decoded = load_mesh(self.mesh)

    def test_actual_gltf_hard_edges_form_one_outward_metre_boundary(self):
        report = validate_dielectric_boundary(self.decoded)
        self.assertEqual((report.vertex_count, report.topology_vertex_count,
                          report.face_count, report.component_count), (24, 8, 12, 1))
        self.assertTrue(report.closed)
        self.assertAlmostEqual(report.signed_volume_m3, .125**3)

    def test_gltf_coefficients_survive_preparation_and_native_refuses_opaque_fallback(self):
        water = DielectricMaterial('water', (1., 1., 1.), 0., .03,
                                   ior=1.333, attenuation_color=(.8, .9, 1.),
                                   attenuation_distance=2.)
        material = dielectric_from_gltf(
            dielectric_to_gltf(water, thickness_factor=.125), id='water')
        scene = VisualScene('liquid-foundation', (self.mesh,), (material,),
                            (Instance(1, 'block', 'water', 'body'),))
        backend = NativeBackend(resident=True)
        device = Mock()
        device.info.return_value = {
            **{'resident_'+k:v for k,v in _LIMITS.items()},
            'device_name':'contract-test', 'device_uuid':'contract-test',
        }
        with patch('phymeo_rendering.backends.native.require_library'), \
             patch.object(backend, '_scene_device', return_value=device):
            prepared = backend.prepare_scene(scene)
        self.assertIs(prepared.scene.materials[0], material)
        self.assertEqual(prepared.scene.materials[0], water)
        device.close.assert_called_once()
        with patch('phymeo_rendering.backends.native.require_library') as library:
            with self.assertRaisesRegex(UnsupportedRequestError, 'dielectric'):
                backend.open_scene(prepared)
        library.assert_not_called()

    def test_loaded_geometry_selects_solid_and_thin_wall_policies_explicitly(self):
        wall = replace(self.decoded, triangles=self.decoded.triangles[:1])
        report = validate_dielectric_boundary(wall, thin_walled=True)
        self.assertFalse(report.closed)
        self.assertIsNone(report.signed_volume_m3)
        with self.assertRaises(DielectricBoundaryError) as caught:
            validate_dielectric_boundary(wall)
        self.assertIn('open_edge', {issue.code for issue in caught.exception.report.issues})


if __name__ == '__main__':
    unittest.main()
