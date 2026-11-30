"""glTF coefficient mapping and its explicit non-lossy subset boundary."""
from copy import deepcopy
from fractions import Fraction
import json
import math
import unittest

from phymeo_rendering.assets import DielectricMaterial, Material
from phymeo_rendering.gltf_dielectric import dielectric_from_gltf, dielectric_to_gltf


class GltfDielectricTests(unittest.TestCase):
    def setUp(self):
        self.solid = DielectricMaterial('water', (.8, .9, 1.), 0., .03,
                                        transmission=.95, ior=1.333,
                                        attenuation_color=(.2, .7, .9), attenuation_distance=2.)
        self.document = dielectric_to_gltf(self.solid, thickness_factor=.25)

    def test_solid_coefficients_roundtrip_without_coverage_or_distance_confusion(self):
        doc = self.document
        self.assertEqual(doc['alphaMode'], 'OPAQUE')
        self.assertEqual(doc['pbrMetallicRoughness']['baseColorFactor'][3], 1.)
        self.assertEqual(doc['extensions']['KHR_materials_transmission']['transmissionFactor'], .95)
        volume = doc['extensions']['KHR_materials_volume']
        self.assertEqual((volume['thicknessFactor'], volume['attenuationDistance']), (.25, 2.))
        self.assertEqual(dielectric_from_gltf(json.loads(json.dumps(doc, allow_nan=False)), id='water'), self.solid)

    def test_unattenuating_interior_omits_distance_in_strict_json(self):
        solid = DielectricMaterial('clear', (1.,)*3, 0., 0.)
        doc = dielectric_to_gltf(solid, thickness_factor=1.)
        self.assertNotIn('attenuationDistance', doc['extensions']['KHR_materials_volume'])
        self.assertEqual(dielectric_from_gltf(json.loads(json.dumps(doc, allow_nan=False)), id='clear'), solid)

    def test_thin_wall_omits_volume_and_does_not_change_geometric_coverage(self):
        wall = DielectricMaterial('wall', (.4, .6, 1.), 0., .2, thin_walled=True)
        for thickness in (None, 0):
            doc = dielectric_to_gltf(wall, thickness_factor=thickness)
            self.assertNotIn('KHR_materials_volume', doc['extensions'])
            self.assertEqual(doc['alphaMode'], 'OPAQUE')
            self.assertEqual(dielectric_from_gltf(doc, id='wall'), wall)

    def test_glTF_defaults_thickness_zero_and_ior_one_point_five(self):
        doc = {'pbrMetallicRoughness': {'metallicFactor': 0.},
               'extensions': {'KHR_materials_volume': {}}}
        value = dielectric_from_gltf(doc, id='defaults')
        self.assertTrue(value.thin_walled)
        self.assertEqual((value.ior, value.transmission), (1.5, 0.))
        self.assertIsNone(value.attenuation_distance)
        doc['extensions']['KHR_materials_volume']['thicknessFactor'] = 1e-9
        self.assertFalse(dielectric_from_gltf(doc, id='solid').thin_walled)

    def test_solid_export_requires_explicit_positive_geometric_thickness_estimate(self):
        for thickness in (None, 0, -1, True, math.inf, math.nan):
            with self.subTest(thickness=thickness), self.assertRaises((TypeError, ValueError)):
                dielectric_to_gltf(self.solid, thickness_factor=thickness)
        wall = DielectricMaterial('wall', (1.,)*3, 0., .1, thin_walled=True)
        with self.assertRaisesRegex(ValueError, 'thin walls'):
            dielectric_to_gltf(wall, thickness_factor=1.)

    def test_exterior_medium_context_is_never_invented_as_a_gltf_extension(self):
        bubble = DielectricMaterial('bubble', (1.,)*3, 0., .01, ior=1., exterior_ior=1.333)
        with self.assertRaisesRegex(ValueError, 'exterior_ior'):
            dielectric_to_gltf(bubble, thickness_factor=1.)
        value = dielectric_from_gltf(self.document, id='inside', exterior_ior=1.333, medium_id='explicit')
        self.assertEqual((value.exterior_ior, value.interior_medium_id), (1.333, 'explicit'))
        value = DielectricMaterial('medium', (1.,)*3, 0., .1, medium_id='explicit')
        with self.assertRaisesRegex(ValueError, 'medium_id'):
            dielectric_to_gltf(value, thickness_factor=1.)

    def test_textures_emission_alpha_and_unknown_extensions_are_rejected(self):
        cases = []
        for field, value in (('alphaMode', 'BLEND'), ('doubleSided', True),
                             ('emissiveFactor', [1., 1., 1.])):
            doc = deepcopy(self.document); doc[field] = value; cases.append(doc)
        doc = deepcopy(self.document); doc['pbrMetallicRoughness']['baseColorTexture'] = {'index': 0}; cases.append(doc)
        doc = deepcopy(self.document); doc['pbrMetallicRoughness']['baseColorFactor'][3] = .5; cases.append(doc)
        for extension, field in (('KHR_materials_transmission', 'transmissionTexture'),
                                 ('KHR_materials_volume', 'thicknessTexture')):
            doc = deepcopy(self.document); doc['extensions'][extension][field] = {'index': 0}; cases.append(doc)
        doc = deepcopy(self.document); doc['extensions']['KHR_materials_iridescence'] = {}; cases.append(doc)
        for doc in cases:
            with self.subTest(doc=doc), self.assertRaises(ValueError):
                dielectric_from_gltf(doc, id='unsupported')

    def test_null_nonfinite_and_nonpositive_volume_distance_are_rejected(self):
        for value in (None, 0, -1, True, math.nan, math.inf):
            doc = deepcopy(self.document)
            doc['extensions']['KHR_materials_volume']['attenuationDistance'] = value
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                dielectric_from_gltf(doc, id='bad-distance')

    def test_invalid_shapes_coefficients_and_legacy_ior_zero_are_rejected(self):
        for doc in (None, [], {'pbrMetallicRoughness': []}, {'extensions': []},
                    {'pbrMetallicRoughness': {'metallicFactor': 0., 'baseColorFactor': [1, 1, 1]}},
                    {'pbrMetallicRoughness': {'metallicFactor': 0.}, 'extensions': {'KHR_materials_ior': {'ior': 0}}}):
            with self.subTest(doc=doc), self.assertRaises((TypeError, ValueError)):
                dielectric_from_gltf(doc, id='bad')
        # glTF's metallic default is 1, not 0: a partial document cannot be
        # silently interpreted as a nonmetallic dielectric.
        with self.assertRaisesRegex(ValueError, 'metallic'):
            dielectric_from_gltf({}, id='metal-default')

    def test_roundtrip_does_not_mutate_source_document(self):
        before = deepcopy(self.document)
        dielectric_from_gltf(self.document, id='water')
        self.assertEqual(self.document, before)
        with self.assertRaises(TypeError):
            dielectric_to_gltf(Material('opaque', (1.,)*3, 0., .1), thickness_factor=1.)

    def test_positive_thickness_underflow_cannot_silently_switch_to_thin_wall(self):
        with self.assertRaisesRegex(ValueError, 'underflows'):
            dielectric_to_gltf(self.solid, thickness_factor=Fraction(1, 10**1000))


if __name__ == '__main__':
    unittest.main()
