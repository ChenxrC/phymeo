"""Independent analytic anchors for dielectric reference optics, without a GPU."""
from dataclasses import FrozenInstanceError, replace
import math
import sys
import unittest

from phymeo_rendering.assets import DielectricMaterial, Material
from phymeo_rendering.dielectric_optics import (
    MediumLayer, MediumStack, fresnel_dielectric, medium_transmittance, refract_direction,
)

N = (0., 0., 1.)


def water(**changes):
    base = DielectricMaterial('water', (1.,)*3, 0., 0., ior=1.333)
    return replace(base, **changes)


class FresnelReferenceTests(unittest.TestCase):
    def test_normal_incidence_air_water_and_glass(self):
        self.assertAlmostEqual(fresnel_dielectric(1., 1., 1.5), .04, places=15)
        self.assertAlmostEqual(fresnel_dielectric(1., 1., 1.333), .020373187841971414, places=14)
        self.assertAlmostEqual(fresnel_dielectric(1., 1.5, 1.), .04, places=15)

    def test_equal_media_are_invisible_even_at_grazing_or_large_ior(self):
        for ior in (1., 1.333, sys.float_info.max):
            for cosine in (0., .1, .9, 1.):
                self.assertEqual(fresnel_dielectric(cosine, ior, ior), 0.)

    def test_brewster_angle_has_zero_parallel_polarization(self):
        # At tan(theta)=n_t/n_i, the p-polarized reflected power vanishes.
        # For n_i=1,n_t=1.5 the remaining s power is (5/13)^2.
        cosine = 2 / math.sqrt(13)
        self.assertAlmostEqual(fresnel_dielectric(cosine, 1., 1.5), .5 * (5/13)**2, places=14)

    def test_reciprocity_under_snell_angle_pair(self):
        for ni, nt in ((1., 1.333), (1., 1.5), (1.333, 1.5)):
            theta_i = math.radians(30)
            theta_t = math.asin(ni / nt * math.sin(theta_i))
            self.assertAlmostEqual(fresnel_dielectric(math.cos(theta_i), ni, nt),
                                   fresnel_dielectric(math.cos(theta_t), nt, ni), places=14)

    def test_critical_angle_and_total_internal_reflection(self):
        critical = math.asin(1 / 1.5)
        self.assertLess(fresnel_dielectric(math.cos(critical - 1e-6), 1.5, 1.), 1.)
        self.assertEqual(fresnel_dielectric(math.cos(critical + 1e-6), 1.5, 1.), 1.)
        self.assertEqual(fresnel_dielectric(math.sqrt(3)/2, 2., 1.), 1.)
        self.assertEqual(fresnel_dielectric(0., 1., 1.5), 1.)

    def test_extreme_finite_indices_and_lossless_power_are_bounded(self):
        indices = (1., 1.333, 1.5, 1e100, sys.float_info.max)
        for ni in indices:
            for nt in indices:
                for cosine in (0., math.ulp(0.), 1e-10, .1, .5, .9, 1.):
                    with self.subTest(ni=ni, nt=nt, cosine=cosine):
                        reflected = fresnel_dielectric(cosine, ni, nt)
                        self.assertTrue(math.isfinite(reflected))
                        self.assertGreaterEqual(reflected, 0.)
                        self.assertLessEqual(reflected, 1.)
                        self.assertEqual(reflected + (1-reflected), 1.)

    def test_invalid_signed_cosine_indices_and_nonfinite_inputs_fail(self):
        for value in (-.1, 1.01, math.nan, math.inf):
            with self.assertRaises(ValueError):
                fresnel_dielectric(value, 1., 1.5)
        for value in (True, '0.5', None):
            with self.assertRaises(TypeError):
                fresnel_dielectric(value, 1., 1.5)
        for value in (0, .999, math.nan, math.inf, 10**1000):
            with self.assertRaises(ValueError):
                fresnel_dielectric(.5, value, 1.5)
            with self.assertRaises(ValueError):
                fresnel_dielectric(.5, 1., value)


class SnellReferenceTests(unittest.TestCase):
    def assertVector(self, actual, expected):
        self.assertIsNotNone(actual)
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=14)
        self.assertAlmostEqual(math.hypot(*actual), 1., places=14)

    def test_entry_at_thirty_degrees_matches_hand_computed_sine_one_third(self):
        incident = (.5, 0., -math.sqrt(3)/2)
        self.assertVector(refract_direction(incident, N, 1., 1.5),
                          (1/3, 0., -math.sqrt(8)/3))

    def test_exit_at_thirty_degrees_matches_sine_three_quarters(self):
        incident = (.5, 0., math.sqrt(3)/2)
        self.assertVector(refract_direction(incident, N, 1.5, 1.),
                          (.75, 0., math.sqrt(7)/4))

    def test_rotation_and_normal_sign_do_not_change_explicit_media(self):
        self.assertVector(refract_direction((-math.sqrt(3)/2, .5, 0.), (1., 0., 0.), 1., 1.5),
                          (-math.sqrt(8)/3, 1/3, 0.))
        incident = (.5, 0., -math.sqrt(3)/2)
        self.assertEqual(refract_direction(incident, N, 1., 1.5),
                         refract_direction(incident, (0., 0., -1.), 1., 1.5))

    def test_same_medium_normal_and_grazing_directions(self):
        for direction in ((0., 0., -1.), (1., 0., 0.), (.6, 0., .8)):
            self.assertEqual(refract_direction(direction, N, 1.333, 1.333), direction)
        self.assertVector(refract_direction((0., 0., -1.), N, 1., 1.333), (0., 0., -1.))
        self.assertVector(refract_direction((0., 0., 1.), N, 1.333, 1.), (0., 0., 1.))

    def test_reverse_transmitted_path_returns_reverse_incident(self):
        incoming = (.5, 0., -math.sqrt(3)/2)
        transmitted = refract_direction(incoming, N, 1., 1.333)
        returned = refract_direction(tuple(-c for c in transmitted), N, 1.333, 1.)
        self.assertVector(returned, tuple(-c for c in incoming))

    def test_critical_tangent_has_no_transmitted_crossing(self):
        self.assertIsNone(refract_direction((.5, 0., math.sqrt(3)/2), N, 2., 1.))
        angle = math.asin(1/1.333)
        for offset, expect_tir in ((-1e-6, False), (1e-6, True)):
            theta = angle + offset
            direction = (math.sin(theta), 0., math.cos(theta))
            self.assertEqual(refract_direction(direction, N, 1.333, 1.) is None, expect_tir)

    def test_near_normal_tangent_survives_large_ior_ratio_without_nan(self):
        self.assertIsNone(refract_direction((1e-200, 0., -1.), N, 1e308, 1.))
        self.assertVector(refract_direction((0., 0., -1.), N, sys.float_info.max, 1.), (0., 0., -1.))
        value = refract_direction((.5, 0., -math.sqrt(3)/2), N, 1., sys.float_info.max)
        self.assertTrue(all(math.isfinite(c) for c in value))
        self.assertGreater(value[0], 0.)
        self.assertAlmostEqual(value[2], -1.)

    def test_unit_inputs_are_required_with_only_roundoff_normalization(self):
        for invalid in ((0., 0., 0.), (0., 0., -2.), (math.nan, 0., 1.), (True, 0., 1.)):
            with self.assertRaises((TypeError, ValueError)):
                refract_direction(invalid, N, 1., 1.5)
        for invalid in ((0., 0., 2.), (0., 0., 0.), (math.inf, 0., 1.)):
            with self.assertRaises(ValueError):
                refract_direction((0., 0., -1.), invalid, 1., 1.5)
        with self.assertRaises(TypeError):
            refract_direction([0., 0., -1.], N, 1., 1.5)
        self.assertVector(refract_direction((0., 0., -.9999999), N, 1., 1.5), (0., 0., -1.))


class AbsorptionReferenceTests(unittest.TestCase):
    def test_reference_distance_and_path_multiplication(self):
        material = water(attenuation_color=(.25, .5, 1.), attenuation_distance=2.)
        one = medium_transmittance(material, 1.)
        two = medium_transmittance(material, 2.)
        four = medium_transmittance(material, 4.)
        self.assertEqual(two, (.25, .5, 1.))
        for a, b, c in zip(one, two, four):
            self.assertAlmostEqual(a*a, b, places=15)
            self.assertAlmostEqual(b*b, c, places=15)

    def test_zero_distance_none_reference_black_and_white_endpoints(self):
        material = water(attenuation_color=(0., .5, 1.), attenuation_distance=1.)
        self.assertEqual(medium_transmittance(material, 0.), (1., 1., 1.))
        self.assertEqual(medium_transmittance(material, 1.), (0., .5, 1.))
        self.assertEqual(medium_transmittance(replace(material, attenuation_distance=None), 1e308), (1.,)*3)
        self.assertEqual(medium_transmittance(water(thin_walled=True), 100.), (1.,)*3)

    def test_extreme_distance_ratios_and_subnormal_reference_have_no_nan(self):
        for distance, reference, expected in ((1e308, 1e-308, (0., 0., 1.)),
                                               (1e-308, 1e308, (1., 1., 1.)),
                                               (1e308, 1e308, (1e-300, .5, 1.)),
                                               (math.ulp(0.), math.ulp(0.), (1e-300, .5, 1.))):
            material = water(attenuation_color=(1e-300, .5, 1.), attenuation_distance=reference)
            value = medium_transmittance(material, distance)
            self.assertTrue(all(math.isfinite(c) and 0 <= c <= 1 for c in value))
            for actual, anchor in zip(value, expected):
                self.assertTrue(math.isclose(actual, anchor, rel_tol=1e-13, abs_tol=0.))

    def test_absorption_is_separate_from_surface_transmission_and_fresnel(self):
        material = water(transmission=0., attenuation_color=(.25,)*3, attenuation_distance=1.)
        self.assertEqual(medium_transmittance(material, 1.), (.25,)*3)

    def test_invalid_material_and_distance_are_explicit(self):
        with self.assertRaises(TypeError):
            medium_transmittance(Material('opaque', (1.,)*3, 0., .1), 1.)
        for distance in (-1., math.inf, math.nan, 10**1000):
            with self.assertRaises(ValueError):
                medium_transmittance(water(), distance)
        for distance in (True, '1', None):
            with self.assertRaises(TypeError):
                medium_transmittance(water(), distance)


class MediumStackReferenceTests(unittest.TestCase):
    def setUp(self):
        self.glass = DielectricMaterial('glass', (1.,)*3, 0., 0., ior=1.5, medium_id='glass')
        self.water = water(exterior_ior=1.5)
        self.bubble = DielectricMaterial('bubble', (1.,)*3, 0., 0., ior=1., exterior_ior=1.333, medium_id='air')

    def test_nested_glass_water_air_and_lifo_exit_indices(self):
        stack = MediumStack()
        layers = ((1, self.glass), (2, self.water), (3, self.bubble))
        for (identity, material), expected in zip(layers, ((1., 1.5), (1.5, 1.333), (1.333, 1.))):
            proposal = stack.transition(identity, material, entering=True)
            self.assertEqual((proposal.eta_i, proposal.eta_t), expected)
            self.assertEqual(proposal.stack_after.current_material, material)
            stack = proposal.stack_after
        for identity, material in reversed(layers):
            proposal = stack.transition(identity, material, entering=False)
            self.assertEqual(proposal.eta_i, material.ior)
            self.assertEqual(proposal.eta_t, material.exterior_ior)
            stack = proposal.stack_after
        self.assertEqual(stack, MediumStack())
        self.assertIsNone(stack.current_material)

    def test_immersed_camera_is_explicitly_seeded_outer_to_inner(self):
        seeded = MediumStack(layers=(MediumLayer(1, self.glass), MediumLayer(2, self.water)))
        self.assertEqual(seeded.current_ior, 1.333)
        self.assertEqual(seeded.transition(2, self.water, entering=False).eta_t, 1.5)
        with self.assertRaisesRegex(ValueError, 'unseeded'):
            MediumStack().transition(2, self.water, entering=False)

    def test_tir_or_reflection_does_not_mutate_stack_proposal(self):
        stack = MediumStack(layers=(MediumLayer(1, self.glass),))
        proposed_exit = stack.transition(1, self.glass, entering=False)
        self.assertIsNone(refract_direction((math.sqrt(3)/2, 0., .5), N,
                                            proposed_exit.eta_i, proposed_exit.eta_t))
        self.assertEqual(stack.current_ior, 1.5)
        self.assertEqual(len(stack.layers), 1)
        with self.assertRaises(FrozenInstanceError):
            stack.layers = ()

    def test_overlap_duplicate_wrong_exterior_and_material_mismatch_fail(self):
        stack = MediumStack(layers=(MediumLayer(1, self.glass), MediumLayer(2, self.water)))
        with self.assertRaisesRegex(ValueError, 'non-LIFO'):
            stack.transition(1, self.glass, entering=False)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            stack.transition(2, self.bubble, entering=True)
        with self.assertRaisesRegex(ValueError, 'exterior'):
            MediumStack().transition(2, self.water, entering=True)
        with self.assertRaisesRegex(ValueError, 'mismatched'):
            stack.transition(2, replace(self.water, roughness=.1), entering=False)

    def test_thin_wall_bad_seed_identity_and_entering_flag_fail(self):
        with self.assertRaisesRegex(ValueError, 'thin wall'):
            MediumLayer(1, water(thin_walled=True))
        for identity in (0, -1, True, '1'):
            with self.assertRaises((TypeError, ValueError)):
                MediumLayer(identity, self.glass)
        with self.assertRaises(TypeError):
            MediumStack(layers=[MediumLayer(1, self.glass)])
        with self.assertRaises(TypeError):
            MediumStack().transition(1, self.glass, entering=1)
        with self.assertRaises(ValueError):
            MediumStack(layers=(MediumLayer(2, self.water), MediumLayer(1, self.glass)))


if __name__ == '__main__':
    unittest.main()
