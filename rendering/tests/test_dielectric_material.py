"""Dielectric declarations and adapter admission; these are not GPU pixel tests."""

from dataclasses import FrozenInstanceError, asdict, replace
from fractions import Fraction
import math
import unittest
from unittest.mock import patch

from phymeo_rendering.assets import DielectricMaterial, Material, Mesh, TextureMap, TexturedMaterial
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.backends.sapien import SapienBackend
from phymeo_rendering.scene import Instance, VisualScene


def material(**kwargs):
    return DielectricMaterial('water', (1., 1., 1.), 0., .03, **kwargs)


class DielectricContractTests(unittest.TestCase):
    def test_opaque_and_texture_positional_signatures_are_unchanged(self):
        self.assertEqual(asdict(Material('opaque', (.2, .3, .4), .5, .6)),
                         dict(id='opaque', base_color=(.2, .3, .4), metallic=.5, roughness=.6))
        image = TextureMap('color.png', 'a'*64)
        texture = TexturedMaterial('textured', (1.,)*3, 0., .5, image)
        self.assertIs(texture.base_color_map, image)
        self.assertIsNone(texture.normal_map)
        with self.assertRaises(TypeError):
            DielectricMaterial('new', (1.,)*3, 0., .5, .9)

    def test_default_coefficients_and_public_import(self):
        from phymeo_rendering import DielectricMaterial as Public
        declared = material()
        self.assertIs(Public, DielectricMaterial)
        self.assertIsInstance(declared, Material)
        self.assertEqual((declared.transmission, declared.ior, declared.exterior_ior), (1., 1.5, 1.))
        self.assertIsNone(declared.attenuation_distance)
        self.assertFalse(declared.thin_walled)
        self.assertEqual(declared.interior_medium_id, 'water')

    def test_clearcoat_cannot_be_silently_dropped_from_a_dielectric_boundary(self):
        with self.assertRaisesRegex(TypeError, "coat_weight"):
            material(coat_weight=.4)

    def test_rational_values_identity_and_freezing_are_preserved(self):
        half = Fraction(1, 2)
        declared = material(ior=Fraction(4, 3), transmission=half,
                            attenuation_color=(half, 0, 1), attenuation_distance=half,
                            medium_id='  medium.α  ')
        self.assertIs(declared.transmission, half)
        self.assertIs(declared.attenuation_distance, half)
        self.assertEqual(declared.interior_medium_id, '  medium.α  ')
        with self.assertRaises(FrozenInstanceError):
            declared.ior = 1.0

    def test_air_bubble_can_declare_water_outside_and_air_inside(self):
        declared = material(ior=1., exterior_ior=1.333, medium_id='air')
        self.assertEqual((declared.ior, declared.exterior_ior, declared.interior_medium_id),
                         (1., 1.333, 'air'))

    def test_thin_wall_has_no_volume(self):
        declared = material(thin_walled=True)
        self.assertIsNone(declared.interior_medium_id)
        for kwargs in (dict(medium_id='interior'), dict(attenuation_distance=1.),
                       dict(attenuation_color=(.8, 1., 1.))):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, 'thin walls'):
                material(thin_walled=True, **kwargs)

    def test_real_coefficients_reject_bools_and_non_numbers(self):
        for field in ('transmission', 'ior', 'exterior_ior', 'attenuation_distance'):
            for value in (True, False, '1', complex(1), [], object()):
                with self.subTest(field=field, value=value), self.assertRaises(TypeError):
                    material(**{field: value})

    def test_nonfinite_values_and_unsupported_ior_have_explicit_errors(self):
        for field in ('transmission', 'ior', 'exterior_ior', 'attenuation_distance'):
            for value in (math.nan, math.inf, -math.inf, 10**1000):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    material(**{field: value})
        for field in ('ior', 'exterior_ior'):
            for value in (0, -.2, .999999):
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, '>= 1'):
                    material(**{field: value})
        for value in (0, -1):
            with self.assertRaisesRegex(ValueError, 'metres'):
                material(attenuation_distance=value)

    def test_transmission_range_metal_and_absorption_color(self):
        for value in (-.001, 1.001):
            with self.assertRaisesRegex(ValueError, 'transmission'):
                material(transmission=value)
        with self.assertRaisesRegex(ValueError, 'metallic'):
            DielectricMaterial('metal', (1.,)*3, 1., .1)
        for value in ([1., 1., 1.], None, 'rgb'):
            with self.assertRaises(TypeError):
                material(attenuation_color=value)
        for value in ((), (1., 1.), (1., 1., 1., 1.), (0., 1.1, 0.), (True, 0., 0.),
                      (math.nan, 0., 0.)):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                material(attenuation_color=value)

    def test_modes_and_medium_identity_are_typed(self):
        for value in (0, 1, None, 'solid'):
            with self.assertRaises(TypeError):
                material(thin_walled=value)
        for value in ('', ' ', '\n'):
            with self.assertRaises(ValueError):
                material(medium_id=value)
        for value in (True, 1, object()):
            with self.assertRaises(TypeError):
                material(medium_id=value)

    def test_scene_accepts_the_declared_subtype_without_loading_resources(self):
        with patch('builtins.open', side_effect=AssertionError('unexpected file I/O')):
            scene = VisualScene('dielectric', (Mesh('surface', 'not-loaded.gltf'),),
                                (material(),), (Instance(1, 'surface', 'water', 'node'),))
        self.assertEqual(scene.materials[0].interior_medium_id, 'water')

    def test_sapien_rejects_bound_dielectric_before_dependency_or_mesh_loading(self):
        scene = VisualScene('dielectric', (Mesh('surface', 'not-loaded.gltf'),),
                            (material(),), (Instance(1, 'surface', 'water', 'node'),))
        zero_transmission = replace(scene, materials=(material(transmission=0),))
        with patch('builtins.__import__', side_effect=AssertionError('unexpected backend import')):
            with self.assertRaisesRegex(UnsupportedRequestError, 'dielectric'):
                SapienBackend().open_scene(scene)
            with self.assertRaisesRegex(UnsupportedRequestError, 'dielectric'):
                SapienBackend().open_scene(zero_transmission)


if __name__ == '__main__':
    unittest.main()
