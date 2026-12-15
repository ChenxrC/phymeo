"""Physical parameter conversion checks independent of the runtime shader."""

from unittest import TestCase

from phymeo_rendering.assets import (CoatedMaterial, DielectricMaterial, Material,
                                     TextureMap, TexturedMaterial)
from phymeo_rendering.surface_optics import clearcoat_from_ior, conductor_f0


class SurfaceOpticsTests(TestCase):
    def test_complex_ior_and_scene_material(self):
        n = (.2, .7, 2.)
        k = (2.1, 2.8, 3.3)
        outside = 1.33
        rgb = conductor_f0(n, k, exterior_ior=outside)
        for f0, real, imag in zip(rgb, n, k):
            z = complex(real, imag)
            self.assertAlmostEqual(f0, abs((z-outside)/(z+outside))**2, places=14)
        metal = Material('brushed', rgb, 1., .4)
        self.assertEqual(metal.base_color, rgb)
        for got, expected in zip(conductor_f0((0.,1.,1.5), (1.,0.,0.)), (1.,0.,.04)):
            self.assertAlmostEqual(got, expected)

    def test_large_absolute_values(self):
        self.assertEqual(conductor_f0((1e308,)*3,(1e308,)*3), (1.,)*3)

    def test_layer_preserves_maps_and_has_correct_weighted_reflectance(self):
        tex = TextureMap('example.png', '0'*64)
        base = TexturedMaterial('paint', (.2,.4,.8), .05,.4, tex, normal_map=tex)
        coated = clearcoat_from_ior(base, ior=1.33, weight=.75, roughness=.21)
        self.assertIsInstance(coated, CoatedMaterial)
        self.assertEqual(coated.coat_roughness, .21)
        self.assertAlmostEqual(coated.coat_weight * .04, .75*(.33/2.33)**2)
        for field in ('id','base_color','metallic','roughness','base_color_map','normal_map'):
            self.assertEqual(getattr(base, field),getattr(coated, field))
        bare = Material('metal', (.5,)*3, 1., .15)
        self.assertEqual(clearcoat_from_ior(bare).coat_weight, 1.)
        self.assertEqual(clearcoat_from_ior(bare, ior=1.).coat_weight, 0.)
        self.assertAlmostEqual(clearcoat_from_ior(bare, ior=2., weight=.25).coat_weight, .25/9/.04)

    def test_invalid_optical_constants(self):
        for v in (True, -1., float('nan'), float('inf')):
            for component in range(2):
                values = [(1.,)*3, (1.,)*3]
                values[component] = (v,0.,0.)
                with self.assertRaises((TypeError, ValueError)):
                    conductor_f0(*values)
        with self.assertRaises(TypeError):
            conductor_f0((.2,.2), (3.,)*3)
        with self.assertRaises(ValueError):
            conductor_f0((1.,)*3, (2.,)*3, exterior_ior=.9)

    def test_no_lossy_layer_conversion(self):
        src = Material('m', (.5,)*3, 0., .5)
        for option in ({'ior':1.7}, {'ior':.8}, {'weight':1.1}, {'weight':-1.}, {'roughness':2.}):
            with self.assertRaises(ValueError):
                clearcoat_from_ior(src, **option)
        for material in (clearcoat_from_ior(src), DielectricMaterial('glass', (1.,)*3,0.,.1)):
            with self.assertRaises(TypeError):
                clearcoat_from_ior(material)
