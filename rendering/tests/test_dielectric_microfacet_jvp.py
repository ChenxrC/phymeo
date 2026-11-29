"""Fixed-facet forward JVP against same-u finite differences and analytic limits."""
import math,struct
from unittest import TestCase
from phymeo_rendering.dielectric_microfacet import sample_visible_normal
from phymeo_rendering.dielectric_microfacet_world import _world_inputs,sample_dielectric_world_latent
from phymeo_rendering.dielectric_microfacet_differentials import world_fixed_uniform_differentials
from phymeo_rendering.dielectric_microfacet_jvp import fixed_ng_jvp
from phymeo_rendering.dielectric_optics import fresnel_dielectric

ZERO=(0.,0.,0.)
def unit(v):return tuple(x/math.hypot(*v) for x in v)
def dot(a,b):return math.fsum(x*y for x,y in zip(a,b))
def tangent(v,d):return tuple(x-dot(v,d)*n for x,n in zip(d,v))
def f32(v):return struct.unpack('<f',struct.pack('<f',v))[0]
def world(v,f):return tuple(math.fsum(v[j]*f[j][i] for j in range(3)) for i in range(3))


class FixedGeometricNormalJvp(TestCase):
    def test_analytic_forward_sweep_matches_two_axis_same_u_h_half_h_oracle(self):
        accepted=0
        from phymeo_rendering.dielectric_microfacet_world import world_frame
        for N in (unit((.2,.3,1.)),unit((.3,-.2,-1.))):
            frame=world_frame(N)
            for cosine in (.1,.5,.95):
                D=tuple(-x for x in world((math.sqrt(1-cosine*cosine),0.,cosine),frame))
                dx=tangent(D,(.0007,-.0003,.0002));dy=tangent(D,(-.0002,.0008,.0001))
                for r in (f32(.02),f32(.15),f32(.7)):
                    for ni,nt in ((1.,1.333),(1.333,1.),(1.,1.5),(1.5,1.)):
                        for branch in (.001,.9):
                            result=fixed_ng_jvp(D,N,dx,dy,r,ni,nt,(.37,.63,branch))
                            oracle=world_fixed_uniform_differentials(D,N,dx,dy,ZERO,ZERO,r,ni,nt,(.37,.63),branch)
                            if not result.valid or not oracle.stable:continue
                            accepted+=1
                            for actual,expected in ((result.dwi_dx,oracle.dwi_dx),(result.dwi_dy,oracle.dwi_dy),
                                                    (result.dm_dx,oracle.dm_dx),(result.dm_dy,oracle.dm_dy)):
                                self.assertLess(math.dist(actual,expected),2e-8,(r,ni,nt,cosine,result,oracle))
                            _,f,wo=_world_inputs(D,N);latent=sample_dielectric_world_latent(f,wo,r,ni,nt,(.37,.63,branch))
                            self.assertLess(math.dist(result.wi_world,latent.wi_world),3e-12)
                            self.assertLess(math.dist(result.micro_normal_world,latent.micro_normal_world),3e-12)
                            self.assertEqual(result.primal_evaluations,1)
        self.assertGreater(accepted,90)

    def test_microfacet_motion_is_retained_and_tiny_tangents_are_not_fabricated_zero(self):
        D=unit((-.6,-.1,-.8));N=(0.,0.,1.);dx=tangent(D,(.001,-.002,.0003))
        result=fixed_ng_jvp(D,N,dx,ZERO,.7,1.,1.5,(.7,.2,.9))
        self.assertTrue(result.valid,result.reason)
        self.assertGreater(math.hypot(*result.dm_dx),1e-5)
        tiny=tuple(x*1e-28 for x in dx)
        small=fixed_ng_jvp(D,N,tiny,ZERO,.7,1.,1.5,(.7,.2,.9))
        self.assertTrue(small.valid,small.reason)
        self.assertGreater(math.hypot(*small.dwi_dx),0.)
        self.assertLess(math.dist(tuple(x/1e-28 for x in small.dwi_dx),result.dwi_dx),1e-15)

    def test_matched_ior_is_exact_incoming_derivative_identity_even_at_pole(self):
        D=(0.,0.,-1.);dx=(.001,.0002,0.);dy=(.0003,-.0007,0.)
        result=fixed_ng_jvp(D,(0.,0.,1.),dx,dy,f32(.02),1.5,1.5,(.37,.63,.9),guard_radius=.5)
        self.assertTrue(result.valid,result.reason)
        self.assertEqual((result.wi_world,result.dwi_dx,result.dwi_dy),(D,dx,dy))
        self.assertEqual((result.dm_dx,result.dm_dy),(ZERO,ZERO))
        self.assertEqual(result.primal_evaluations,0)

    def test_strict_pole_grazing_r0_and_nonfinite_have_explicit_fallback(self):
        cases=[((0.,0.,-1.),.3,(.001,0.,0.),'vndf_pole'),
               ((1.,0.,0.),.3,ZERO,'grazing_input'),
               ((0.,0.,-1.),0.,ZERO,'smooth_path_required'),
               ((0.,0.,-1.),.3,(math.inf,0.,0.),'invalid_input')]
        for D,r,dx,reason in cases:
            result=fixed_ng_jvp(D,(0.,0.,1.),dx,ZERO,r,1.,1.5,(.37,.63,.9))
            self.assertFalse(result.valid);self.assertEqual(result.reason,reason);self.assertIsNone(result.dwi_dx)

    def test_critical_and_ambiguous_branch_are_not_differentiated(self):
        wo=(.6,0.,.8);D=tuple(-x for x in wo);u=(.37,.63);m=sample_visible_normal(wo,.3,u)
        ci=dot(wo,m);critical=1/math.sqrt((1-ci)*(1+ci))
        result=fixed_ng_jvp(D,(0.,0.,1.),(.001,0.,-.00075),ZERO,.3,critical,1.,(*u,.9))
        self.assertFalse(result.valid);self.assertEqual(result.reason,'critical_angle')
        branch=fresnel_dielectric(ci,1.,1.5)
        result=fixed_ng_jvp(D,(0.,0.,1.),(.001,0.,-.00075),ZERO,.3,1.,1.5,(*u,branch))
        self.assertFalse(result.valid);self.assertEqual(result.reason,'branch_ambiguous')

    def test_half_cell_hybrid_uses_at_most_five_primal_maps(self):
        D=unit((-.6,-.1,-.8));N=(0.,0.,1.);dx=tangent(D,(.001,-.002,.0003));dy=tangent(D,(-.001,.0005,.0002))
        result=fixed_ng_jvp(D,N,dx,dy,.3,1.,1.5,(.37,.63,.9),guard_radius=.5)
        self.assertTrue(result.valid,result.reason)
        self.assertEqual(result.primal_evaluations,5)

    def test_neighbour_pole_and_nonlinearity_reject_with_distinct_reasons(self):
        D=(-.02,0.,-math.sqrt(1-.02**2))
        result=fixed_ng_jvp(D,(0.,0.,1.),(.1,0.,0.),ZERO,.3,1.,1.5,(.37,.63,.9),guard_radius=.5)
        self.assertFalse(result.valid);self.assertEqual(result.reason,'neighbour_pole')
        D=(-.6,0.,-.8)
        result=fixed_ng_jvp(D,(0.,0.,1.),(.8,0.,-.6),ZERO,.3,1.,1.5,(.37,.63,.9),guard_radius=.5)
        self.assertFalse(result.valid);self.assertEqual(result.reason,'linearization_error')

    def test_model_null_remains_a_fallback_not_a_resampled_derivative(self):
        D=(-.1,0.,-math.sqrt(.99))
        result=fixed_ng_jvp(D,(0.,0.,1.),(.001,0.,0.),ZERO,1.,1.,1.5,(.9,.123,1e-12))
        self.assertFalse(result.valid);self.assertEqual(result.reason,'central_model_null')
        self.assertIsNone(result.dwi_dx)

    def test_half_cell_branch_change_is_rejected_before_using_a_secant(self):
        wo=(.6,0.,.8);u=(.37,.63);m=sample_visible_normal(wo,.3,u)
        branch=fresnel_dielectric(dot(wo,m),1.,1.5)+1e-4
        D=tuple(-x for x in wo);dx=(-.1,0.,.075)
        point=fixed_ng_jvp(D,(0.,0.,1.),dx,ZERO,.3,1.,1.5,(*u,branch))
        self.assertTrue(point.valid,point.reason)
        guarded=fixed_ng_jvp(D,(0.,0.,1.),dx,ZERO,.3,1.,1.5,(*u,branch),guard_radius=.5)
        self.assertFalse(guarded.valid)
        self.assertEqual(guarded.reason,'neighbour_branch_or_null')
