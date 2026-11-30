import math
import random
from unittest import TestCase, mock

from phymeo_rendering.dielectric_microfacet import (
    eval_dielectric, ggx_ndf, sample_dielectric, sample_visible_normal,
    smith_g1, visible_normal_pdf,
)


def view(cosine):
    return (math.sqrt(1-cosine*cosine), 0., cosine)


class DielectricMicrofacetContract(TestCase):
    def test_ranges_are_rejected_instead_of_clamped(self):
        for r in (-.1, .001, .019999, 1.001, math.nan, math.inf, True):
            with self.subTest(r=r), self.assertRaises((ValueError, TypeError)):
                sample_dielectric((0.,0.,1.), r, 1., 1.5, (.3,.7), .5)
        with self.assertRaises(ValueError):
            eval_dielectric((0.,0.,1.), (0.,0.,-1.), .3, 1., 4.1)
        with self.assertRaises(ValueError):
            sample_dielectric((0.,0.,-1.), .3, 1., 1.5, (.3,.7), .5)
        with self.assertRaises(ValueError):
            eval_dielectric((0.,0.,1.), (0.,0.,-1.), .3, 1., 1.5, 'power')

    def test_open_uniforms_and_extreme_valid_endpoints(self):
        for value in (0., 1., -.1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                sample_dielectric((0.,0.,1.), .02, 1., 1.5, (value,.7), .5)
            with self.assertRaises(ValueError):
                sample_dielectric((0.,0.,1.), .02, 1., 1.5, (.3,.7), value)
        for u in (math.nextafter(0.,1.), 1e-12, math.nextafter(1.,0.)):
            for z in (1., .01, 1e-8):
                value=sample_dielectric(view(z), .02, 1., 1.5, (u,.13), u)
                for x in (value.f,value.pdf,value.weight):
                    self.assertTrue(math.isfinite(x))
                if value.valid:self.assertAlmostEqual(math.hypot(*value.wi),1.)

    def test_ndf_smith_and_normal_incidence_vndf_analytic_values(self):
        self.assertAlmostEqual(ggx_ndf((0.,0.,1.), .0004), 1/(math.pi*.0004**2))
        self.assertEqual(smith_g1((0.,0.,1.), .0004), 1.)
        self.assertEqual(smith_g1((1.,0.,0.), .3), 0.)
        for u in (.1,.3,.9):
            m=sample_visible_normal((0.,0.,1.),1.,(u,.37))
            self.assertAlmostEqual(m[2],math.sqrt(1-u),places=13)
            self.assertAlmostEqual(visible_normal_pdf((0.,0.,1.),m,1.),m[2]/math.pi,places=13)

    def test_matched_ior_has_discrete_unit_transmission_at_every_roughness(self):
        wo=view(.3)
        for r in (0.,.02,.15,1.):
            value=sample_dielectric(wo,r,1.333,1.333,(.2,.9),.4)
            self.assertTrue(value.delta and value.valid)
            self.assertEqual(value.event,'transmission')
            self.assertEqual(value.pdf,1.)
            self.assertEqual(value.weight,1.)
            self.assertEqual(value.wi,tuple(-x for x in wo))
            self.assertEqual(eval_dielectric(wo,value.wi,r,1.333,1.333).pdf,0.)

    def test_zero_roughness_has_delta_fresnel_and_eta_weight(self):
        reflected=sample_dielectric((0.,0.,1.),0.,1.,1.5,(.2,.3),.01)
        transmitted=sample_dielectric((0.,0.,1.),0.,1.,1.5,(.2,.3),.5)
        self.assertTrue(reflected.delta and transmitted.delta)
        self.assertAlmostEqual(reflected.pdf,.04)
        self.assertAlmostEqual(transmitted.pdf,.96)
        self.assertAlmostEqual(transmitted.weight,1/2.25)
        self.assertEqual(transmitted.wi,(0.,0.,-1.))
        # The r0 reference preserves the wider existing smooth-IOR domain.
        self.assertTrue(sample_dielectric((0.,0.,1.),0.,1.,7.,(.2,.3),.999).valid)

    def test_tir_is_reflection_and_critical_limit_is_finite(self):
        for r in (0.,.02):
            value=sample_dielectric(view(.5),r,1.5,1.,(.2,.4),.9999)
            self.assertEqual(value.event,'reflection')
            self.assertTrue(value.valid)
        critical=sample_dielectric(view(math.sqrt(1-1/2.25)),0.,1.5,1.,(.2,.4),.5)
        self.assertTrue(critical.valid)
        self.assertEqual(critical.event,'reflection')
        self.assertTrue(math.isfinite(critical.f))

    def test_invalid_macro_direction_is_one_null_draw_without_retry(self):
        import phymeo_rendering.dielectric_microfacet as module
        with mock.patch.object(module,'sample_visible_normal',wraps=module.sample_visible_normal) as normal:
            value=sample_dielectric((0.,0.,1.),1.,1.,1.5,(.9,.123),1e-12)
            self.assertEqual(normal.call_count,1)
        self.assertFalse(value.valid)
        self.assertEqual((value.event,value.f,value.pdf,value.weight),('null',0.,0.,0.))
        self.assertLess(value.wi[2],0.)

    def test_grazing_zero_and_null_density_are_finite(self):
        self.assertFalse(sample_dielectric((1.,0.,0.),.2,1.,1.5,(.3,.7),.5).valid)
        self.assertEqual(eval_dielectric((0.,0.,1.),(1.,0.,0.),.2,1.,1.5).pdf,0.)
        self.assertEqual(visible_normal_pdf((0.,0.,1.),(0.,0.,-1.),.2),0.)

    def test_radiance_eta_applied_once_and_reverse_adjoint_reciprocity(self):
        for ni,nt in ((1.,1.5),(1.5,1.),(1.,1.333),(4.,1.)):
            wo=view(.8)
            for j in range(1,21):
                s=sample_dielectric(wo,.4,ni,nt,(j/22.,.37),.9)
                if not s.valid:continue
                fwd=eval_dielectric(wo,s.wi,.4,ni,nt,'radiance')
                imp=eval_dielectric(wo,s.wi,.4,ni,nt,'importance')
                if s.event=='reflection':
                    rev=eval_dielectric(s.wi,wo,.4,ni,nt,'radiance')
                    self.assertAlmostEqual(fwd.f,rev.f,delta=max(1e-12,fwd.f*1e-10))
                    self.assertEqual(fwd.f,imp.f)
                else:
                    rev=eval_dielectric(tuple(-x for x in s.wi),tuple(-x for x in wo),.4,nt,ni,'importance')
                    self.assertAlmostEqual(fwd.f,rev.f,delta=max(1e-12,fwd.f*1e-9))
                    self.assertAlmostEqual(imp.f,fwd.f*(nt/ni)**2,delta=max(1e-12,imp.f*1e-10))
                self.assertAlmostEqual(s.weight,s.f*abs(s.wi[2])/s.pdf)

    def test_small_supported_roughness_remains_continuous_and_tends_to_delta(self):
        wo=view(.8)
        smooth=sample_dielectric(wo,0.,1.,1.5,(.4,.7),.9)
        rough=sample_dielectric(wo,.02,1.,1.5,(.4,.7),.9)
        self.assertTrue(rough.valid and not rough.delta)
        self.assertLess(math.dist(rough.wi,smooth.wi),.002)

    def test_nearly_matched_and_very_grazing_draws_have_bounded_power(self):
        rng=random.Random(24)
        for _ in range(1200):
            z=10**rng.uniform(-8,0)
            ni,nt=rng.choice(((1.,math.nextafter(1.,2.)),(1.,1.000001),(4.,1.),(1.,4.),(1.5,1.)))
            r=rng.choice((.02,.05,.3,1.))
            sample=sample_dielectric(view(z),r,ni,nt,(rng.random(),rng.random()),rng.random(),'importance')
            self.assertTrue(math.isfinite(sample.weight))
            self.assertLessEqual(sample.weight,1.000001)

    def test_isotropic_rotation_does_not_change_eval_or_mixture_pdf(self):
        wo=view(.6);s=sample_dielectric(wo,.3,1.,1.5,(.7,.2),.9)
        self.assertTrue(s.valid)
        angle=.731;c,sine=math.cos(angle),math.sin(angle)
        rotate=lambda v:(c*v[0]-sine*v[1],sine*v[0]+c*v[1],v[2])
        original=eval_dielectric(wo,s.wi,.3,1.,1.5)
        rotated=eval_dielectric(rotate(wo),rotate(s.wi),.3,1.,1.5)
        self.assertAlmostEqual(original.f,rotated.f,delta=original.f*1e-10)
        self.assertAlmostEqual(original.pdf,rotated.pdf,delta=original.pdf*1e-10)
