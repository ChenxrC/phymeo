import math
from unittest import TestCase

from phymeo_rendering.dielectric_microfacet import sample_visible_normal
from phymeo_rendering.dielectric_optics import fresnel_dielectric,refract_direction
from phymeo_rendering.dielectric_microfacet_differentials import (
    duff_frame,fixed_uniform_differentials,world_fixed_uniform_differentials,
)

ZERO=(0.,0.,0.)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def unit(a):return tuple(x/math.hypot(*a) for x in a)
def tangent(v,d):return tuple(x-dot(v,d)*n for x,n in zip(d,v))


class FixedUniformMicrofacetDifferentials(TestCase):
    def close_vec(self,a,b,tolerance=1e-7):
        self.assertLessEqual(math.dist(a,b),tolerance)

    def test_duff_frame_is_orthonormal_and_right_handed(self):
        for n in ((0.,0.,1.),(0.,0.,-1.),unit((.2,.3,.4)),unit((.2,-.3,-.4)),(1.,0.,0.)):
            t,b,n=duff_frame(n)
            for v in (t,b,n):self.assertAlmostEqual(dot(v,v),1.,places=13)
            self.assertAlmostEqual(dot(t,b),0.,places=13)
            self.assertAlmostEqual(dot(t,n),0.,places=13)
            self.assertAlmostEqual(dot(b,n),0.,places=13)
            self.close_vec((t[1]*b[2]-t[2]*b[1],t[2]*b[0]-t[0]*b[2],t[0]*b[1]-t[1]*b[0]),n,1e-14)

    def test_matched_ior_local_derivative_is_minus_wo_derivative(self):
        wo=unit((.6,.2,.8));dx=tangent(wo,(.1,.2,.0));dy=tangent(wo,(-.1,.0,.2))
        d=fixed_uniform_differentials(wo,dx,dy,.3,1.5,1.5,(.37,.63),.9)
        self.assertTrue(d.stable,d.reason)
        self.close_vec(d.dwi_dx,tuple(-x for x in dx))
        self.close_vec(d.dwi_dy,tuple(-x for x in dy))
        self.close_vec(d.dm_dx,ZERO,1e-12)

    def test_smooth_local_snell_derivative_matches_independent_analytic_jacobian(self):
        wo=(.6,0.,.8);dx=(.1,.03,-.075);eta=1/1.5;ct=math.sqrt(1-eta*eta*(1-wo[2]*wo[2]))
        expected=(-eta*dx[0],-eta*dx[1],eta*eta*(wo[0]*dx[0]+wo[1]*dx[1])/ct)
        result=fixed_uniform_differentials(wo,dx,ZERO,0.,1.,1.5,(.37,.63),.9)
        self.assertTrue(result.stable,result.reason)
        self.close_vec(result.dwi_dx,expected,1e-8)

    def test_smooth_world_reflection_matches_analytic_D_and_N_jacobian(self):
        D=unit((-.5,.1,-1.));N=unit((.2,.3,1.));dD=tangent(D,(.03,-.02,.01));dN=tangent(N,(-.02,.04,.01))
        projection=dot(dD,N)+dot(D,dN)
        expected=tuple(dD[i]-2*(projection*N[i]+dot(D,N)*dN[i]) for i in range(3))
        result=world_fixed_uniform_differentials(D,N,dD,ZERO,dN,ZERO,0.,1.,1.5,(.37,.63),.001)
        self.assertTrue(result.stable,result.reason)
        self.assertEqual(result.sample.event,'reflection')
        self.close_vec(result.dwi_dx,expected,1e-8)

    def test_matched_world_transmission_cancels_normal_frame_motion(self):
        D=unit((-.5,.1,-1.));N=unit((.2,.3,1.));dD=tangent(D,(.03,-.02,.01));dN=tangent(N,(-.02,.04,.01))
        result=world_fixed_uniform_differentials(D,N,dD,ZERO,dN,ZERO,.3,1.5,1.5,(.37,.63),.9)
        self.assertTrue(result.stable,result.reason)
        self.close_vec(result.dwi_dx,dD,1e-8)
        self.close_vec(result.dm_dx,dN,1e-8)

    def test_rough_derivative_resamples_visible_normal_not_fixed_world_m(self):
        wo=unit((.6,.1,.8));dx=tangent(wo,(.1,-.2,.03));uv=(.7,.2)
        result=fixed_uniform_differentials(wo,dx,ZERO,.7,1.,1.5,uv,.9)
        self.assertTrue(result.stable,result.reason)
        self.assertEqual(result.sample.event,'transmission')
        m=sample_visible_normal(wo,.7,uv);h=1e-4
        directions=[]
        for sign in (1.,-1.):
            p=unit(tuple(x+sign*h*v for x,v in zip(wo,dx)))
            directions.append(refract_direction(tuple(-x for x in p),m,1.,1.5))
        frozen=tuple((a-b)/(2*h) for a,b in zip(*directions))
        self.assertGreater(math.hypot(*result.dm_dx),.01)
        self.assertGreater(math.dist(result.dwi_dx,frozen),.01)
        self.assertLess(abs(dot(result.sample.wi,result.dwi_dx)),1e-7)

    def test_two_axes_are_linear_and_half_step_converges(self):
        wo=unit((.6,.1,.8));dx=tangent(wo,(.1,-.2,.03));dy=tuple(2*x for x in dx)
        result=fixed_uniform_differentials(wo,dx,dy,.3,1.,1.5,(.37,.63),.9)
        finer=fixed_uniform_differentials(wo,dx,dy,.3,1.,1.5,(.37,.63),.9,step=5e-4)
        self.assertTrue(result.stable,result.reason);self.assertTrue(finer.stable,finer.reason)
        self.close_vec(result.dwi_dy,tuple(2*x for x in result.dwi_dx),1e-7)
        self.close_vec(result.dwi_dx,finer.dwi_dx,1e-7)

    def test_vndf_chart_pole_does_not_report_zero_as_a_stable_derivative(self):
        result=fixed_uniform_differentials((0.,0.,1.),(.1,0.,0.),ZERO,.3,1.,1.5,(.37,.63),.9)
        self.assertFalse(result.stable)
        self.assertEqual(result.reason,'vndf_normal_incidence_chart')
        self.assertIsNone(result.dwi_dx)
        self.assertIsNone(result.dm_dx)

    def test_duff_world_chart_crossing_is_explicit(self):
        result=world_fixed_uniform_differentials((-.8,0.,-.6),(1.,0.,0.),ZERO,ZERO,(0.,0.,.1),ZERO,
            .3,1.,1.5,(.2,.6),.9)
        self.assertFalse(result.stable)
        self.assertEqual(result.reason,'duff_frame_chart_change')
        self.assertIsNone(result.dwi_dx)

    def test_fresnel_branch_change_is_not_differentiated_through(self):
        wo=(.6,0.,.8);uv=(.4,.7);m=sample_visible_normal(wo,.3,uv)
        choice=fresnel_dielectric(dot(wo,m),1.,1.5)
        result=fixed_uniform_differentials(wo,(.1,0.,-.075),ZERO,.3,1.,1.5,uv,choice)
        self.assertFalse(result.stable)
        self.assertEqual(result.reason,'branch_or_null_change')
        self.assertIsNone(result.dwi_dx)

    def test_null_central_sample_has_no_fabricated_direction_differential(self):
        result=fixed_uniform_differentials((0.,0.,1.),(.1,0.,0.),ZERO,1.,1.,1.5,(.9,.123),1e-12)
        self.assertFalse(result.stable)
        self.assertEqual(result.reason,'central_model_null')
        self.assertIsNone(result.dwi_dx)

    def test_validation_and_exact_constant_map(self):
        for step in (0.,-1.,math.inf,math.nextafter(0.,1.)):
            with self.assertRaises(ValueError):fixed_uniform_differentials((0.,0.,1.),ZERO,ZERO,.3,1.,1.5,(.37,.63),.9,step=step)
        with self.assertRaises(ValueError):world_fixed_uniform_differentials((0.,0.,1.),(0.,0.,1.),ZERO,ZERO,ZERO,ZERO,.3,1.,1.5,(.37,.63),.9)
        result=fixed_uniform_differentials((0.,0.,1.),ZERO,ZERO,.3,1.,1.5,(.37,.63),.9)
        self.assertTrue(result.stable,result.reason)
        self.close_vec(result.dwi_dx,ZERO,0.)

    def test_tiny_nonzero_tangent_is_unrepresentable_not_a_stable_zero(self):
        wo=unit((.6,0.,.8));tiny=(.8e-30,0.,-.6e-30)
        for ni,nt in ((1.,1.5),(1.5,1.)):
            with self.subTest(ni=ni,nt=nt):
                result=fixed_uniform_differentials(wo,tiny,ZERO,.3,ni,nt,(.37,.63),.9)
                self.assertFalse(result.stable)
                self.assertEqual(result.reason,'nonrepresentable_perturbation')
                self.assertIsNone(result.dwi_dx)
                self.assertIsNone(result.dm_dx)
        # The world wrapper must check both incident and normal inputs.
        D=tuple(-x for x in wo);N=unit((.2,.3,1.))
        for dD,dN in ((tiny,ZERO),(ZERO,(1e-30,0.,0.))):
            result=world_fixed_uniform_differentials(D,N,dD,ZERO,dN,ZERO,.3,1.,1.5,(.37,.63),.9)
            self.assertFalse(result.stable)
            self.assertEqual(result.reason,'nonrepresentable_perturbation')
            self.assertIsNone(result.dwi_dx)

    def test_exact_longitudinal_inputs_are_true_constant_maps(self):
        wo=unit((.6,0.,.8))
        for scale in (0.,2.,2.**-100):
            d=tuple(scale*x for x in wo)
            result=fixed_uniform_differentials(wo,d,ZERO,.3,1.,1.5,(.37,.63),.9)
            self.assertTrue(result.stable,result.reason)
            self.close_vec(result.dwi_dx,ZERO,0.)
            self.close_vec(result.dm_dx,ZERO,0.)

    def test_common_y_rotation_at_exact_normal_incidence_has_rotation_derivative(self):
        # D(theta)=-N(theta), N(theta)=(sin(theta),0,cos(theta)). Every
        # perturbed sample is the same exact local VNDF map, rotated to world.
        # For ANY sampled wi, independent Y-rotation derivative is (wi.z,0,-wi.x).
        result=world_fixed_uniform_differentials((0.,0.,-1.),(0.,0.,1.),
            (-1.,0.,0.),ZERO,(1.,0.,0.),ZERO,.3,1.,1.5,(.37,.63),.9)
        self.assertTrue(result.stable,result.reason)
        wi=result.sample.wi;m=result.micro_normal
        self.close_vec(result.dwi_dx,(wi[2],0.,-wi[0]),2e-7)
        self.close_vec(result.dm_dx,(m[2],0.,-m[0]),2e-7)
        self.close_vec(result.dwi_dy,ZERO,0.)
