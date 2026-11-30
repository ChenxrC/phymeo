"""Continuous same-u world maps precede trace quantization and keep chart failures."""
import math,struct
from unittest import TestCase
from phymeo_rendering.dielectric_microfacet import sample_visible_normal
from phymeo_rendering.dielectric_optics import fresnel_dielectric
from phymeo_rendering.dielectric_microfacet_world import (
    world_frame,_world_inputs,sample_dielectric_world,sample_dielectric_world_latent,
)
from phymeo_rendering.dielectric_microfacet_differentials import world_fixed_uniform_differentials

ZERO=(0.,0.,0.)
def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def unit(v):return tuple(x/math.hypot(*v) for x in v)
def dot(a,b):return math.fsum(x*y for x,y in zip(a,b))
def tangent(v,d):return tuple(x-dot(v,d)*y for x,y in zip(d,v))
def latent(D,N,r,ni,nt,u):
    _,frame,wo=_world_inputs(D,N)
    return sample_dielectric_world_latent(frame,wo,r,ni,nt,u)
def perturb(v,d,h):return unit(tuple(x+h*y for x,y in zip(v,d)))


class ContinuousWorldMicrofacetMap(TestCase):
    def test_latent_world_cast_preserves_existing_trace_direction_bits(self):
        uniforms=tuple(map(f32,(.37,.63,.9)))
        for N in ((0.,0.,1.),unit((.3,.8,.5)),unit((.8,-.6,-.2))):
            for wo in ((0.,0.,1.),unit((.6,.1,.8))):
                frame=world_frame(N)
                D=tuple(-math.fsum(wo[j]*frame[j][i] for j in range(3)) for i in range(3))
                for r in (f32(.02),f32(.3),1.):
                    for ni,nt in ((1.,1.5),(1.5,1.),(1.5,1.5)):
                        a=latent(D,N,r,ni,nt,uniforms)
                        b=sample_dielectric_world(D,N,r,ni,nt,uniforms[:2],uniforms[2])
                        self.assertEqual(a.valid,b.valid)
                        self.assertEqual(a.event,b.event)
                        if not a.valid:continue
                        self.assertAlmostEqual(math.hypot(*a.wi_world),1.,delta=3e-16)
                        self.assertAlmostEqual(math.hypot(*a.micro_normal_world),1.,delta=3e-16)
                        if ni==nt:self.assertEqual(b.wi,D)
                        else:self.assertEqual(tuple(map(f32,a.wi_world)),b.wi)

    def test_precast_validity_does_not_claim_f32_trace_representability(self):
        wo=tuple(map(f32,(math.sqrt(.75),0.,.5)));D=tuple(-x for x in wo);N=(0.,0.,1.)
        maximum=8388607.5/8388608;u=(maximum,f32(.63),maximum);r=f32(.7);ni=f32(1/.95)
        a=latent(D,N,r,ni,1.,u)
        b=sample_dielectric_world(D,N,r,ni,1.,u[:2],u[2])
        self.assertTrue(a.supported and a.valid)
        self.assertFalse(b.supported)
        self.assertEqual(b.reason,'quantized_direction_without_support')
        self.assertNotEqual(a.wi_world,tuple(map(f32,a.wi_world)))

    def test_model_null_is_not_retried_and_mode_does_not_change_direction(self):
        frame=world_frame((0.,0.,1.));wo=(0.,0.,1.)
        a=sample_dielectric_world_latent(frame,wo,1.,1.,1.5,(.9,.123,1e-12))
        self.assertTrue(a.supported);self.assertFalse(a.valid);self.assertEqual(a.event,'null')
        u=(f32(.37),f32(.63),f32(.9));wo=unit((.6,.1,.8))
        rad=sample_dielectric_world_latent(frame,wo,.3,1.,1.5,u,'radiance')
        imp=sample_dielectric_world_latent(frame,wo,.3,1.,1.5,u,'importance')
        self.assertEqual(rad,imp)

    def test_resampled_microfacet_continuous_derivative_matches_same_u_oracle(self):
        D=unit((-.5,.1,-1.));N=unit((.2,.3,1.));dD=tangent(D,(.03,-.02,.01));dN=tangent(N,(-.02,.04,.01))
        r=f32(.3);u=tuple(map(f32,(.37,.63,.9)));h=5e-4
        a=latent(perturb(D,dD,h),perturb(N,dN,h),r,1.,1.5,u)
        b=latent(perturb(D,dD,-h),perturb(N,dN,-h),r,1.,1.5,u)
        derivative=tuple((x-y)/(2*h) for x,y in zip(a.wi_world,b.wi_world))
        dm=tuple((x-y)/(2*h) for x,y in zip(a.micro_normal_world,b.micro_normal_world))
        expected=world_fixed_uniform_differentials(D,N,dD,ZERO,dN,ZERO,r,1.,1.5,u[:2],u[2])
        self.assertTrue(expected.stable,expected.reason)
        self.assertLess(math.dist(derivative,expected.dwi_dx),2e-8)
        self.assertLess(math.dist(dm,expected.dm_dx),2e-8)
        self.assertGreater(math.hypot(*dm),.001)

    def test_common_normal_incidence_rotation_has_independent_rotation_derivative(self):
        r=f32(.3);u=tuple(map(f32,(.37,.63,.9)));h=5e-4
        D=(0.,0.,-1.);N=(0.,0.,1.);dD=(-1.,0.,0.);dN=(1.,0.,0.)
        centre=latent(D,N,r,1.,1.5,u)
        a=latent(perturb(D,dD,h),perturb(N,dN,h),r,1.,1.5,u)
        b=latent(perturb(D,dD,-h),perturb(N,dN,-h),r,1.,1.5,u)
        derivative=tuple((x-y)/(2*h) for x,y in zip(a.wi_world,b.wi_world))
        wi=centre.wi_world
        self.assertLess(math.dist(derivative,(wi[2],0.,-wi[0])),2e-7)

    def test_branch_and_pole_changes_remain_unstable_in_differential_oracle(self):
        wo=(.6,0.,.8);u=(.4,.7);m=sample_visible_normal(wo,.3,u)
        choice=fresnel_dielectric(dot(wo,m),1.,1.5)
        changed=world_fixed_uniform_differentials(tuple(-x for x in wo),(0.,0.,1.),
            (-.1,0.,.075),ZERO,ZERO,ZERO,.3,1.,1.5,u,choice)
        self.assertFalse(changed.stable);self.assertEqual(changed.reason,'branch_or_null_change')
        pole=world_fixed_uniform_differentials((0.,0.,-1.),(0.,0.,1.),(.1,0.,0.),ZERO,ZERO,ZERO,.3,1.,1.5,(.37,.63),.9)
        self.assertFalse(pole.stable);self.assertEqual(pole.reason,'vndf_normal_incidence_chart')
        self.assertIsNone(pole.dwi_dx)

    def test_nonconverged_full_and_half_steps_are_not_published_as_derivatives(self):
        D=unit((-.5,.1,-1.));N=unit((.2,.3,1.));dD=tangent(D,(.3,-.2,.1));dN=tangent(N,(-.2,.4,.1))
        result=world_fixed_uniform_differentials(D,N,dD,ZERO,dN,ZERO,.3,1.,1.5,(.37,.63),.9,
            step=.05,atol=1e-12,rtol=1e-10)
        self.assertFalse(result.stable)
        self.assertEqual(result.reason,'finite_difference_not_converged')
        self.assertIsNone(result.dwi_dx)
        self.assertIsNone(result.dm_dx)

    def test_invalid_frame_and_open_endpoint_fail_explicitly(self):
        identity=world_frame((0.,0.,1.));left=(identity[0],identity[1],tuple(-x for x in identity[2]))
        with self.assertRaises(ValueError):sample_dielectric_world_latent(left,(0.,0.,1.),.3,1.,1.5,(.3,.4,.9))
        for u in ((0.,.4,.9),(.3,1.,.9),(.3,.4,math.nan)):
            with self.assertRaises(ValueError):sample_dielectric_world_latent(identity,(0.,0.,1.),.3,1.,1.5,u)
