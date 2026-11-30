"""Analytic Q02 normal/direction references; these do not prove GPU image quality."""
from dataclasses import FrozenInstanceError
import math
from pathlib import Path
import unittest

from phymeo_rendering.assets import DielectricMaterial
from phymeo_rendering.dielectric_optics import MediumStack, fresnel_dielectric, refract_direction
from phymeo_rendering.dielectric_normals import interpolate_shading_normal, optical_directions

NG=(0.,0.,1.)
I3=((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))


def unit(v):
    n=math.hypot(*v)
    return tuple(c/n for c in v)


def tilted(degrees):
    t=math.radians(degrees)
    return (math.sin(t),0.,math.cos(t))


def incoming(degrees):
    t=math.radians(degrees)
    return (math.sin(t),0.,-math.cos(t))


def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


class InterpolatedNormalReference(unittest.TestCase):
    def assertVector(self,a,b):
        self.assertIsNotNone(a)
        for x,y in zip(a,b): self.assertAlmostEqual(x,y,places=13)

    def test_flat_triangle_stays_flat_under_barycentric_interpolation(self):
        for weights in ((1.,0.,0.),(.2,.3,.5),(0.,.5,.5)):
            self.assertEqual(interpolate_shading_normal((NG,)*3,weights,geometric_normal=NG),NG)

    def test_inverse_transpose_after_blending_matches_nonuniform_scale_anchor(self):
        normals=tuple(unit(n) for n in ((1.,0.,1.),(0.,1.,1.),(-1.,0.,1.)))
        normal_matrix=((.5,0.,0.),(0.,1.,0.),(0.,0.,2.)) # world scale=(2,1,.5)
        result=interpolate_shading_normal(normals,(.2,.3,.5),normal_matrix,geometric_normal=NG)
        self.assertVector(result,unit((-.15,.3,2.)))
        naive=unit((-.6,.3,.5)) # multiplying a normal by world scale is wrong
        self.assertGreater(math.dist(result,naive),.1)

    def test_rotation_uses_world_normal_space_and_ignores_translation(self):
        rotate=((0.,0.,1.),(0.,1.,0.),(-1.,0.,0.))
        result=interpolate_shading_normal((NG,)*3,(.2,.3,.5),rotate,geometric_normal=(1.,0.,0.))
        self.assertVector(result,(1.,0.,0.))

    def test_missing_zero_nan_and_reversed_vertices_are_not_guessed(self):
        for normals in (None,(),(NG,)*2,(NG,NG,None),(NG,NG,(0.,0.,0.)),
                        (NG,NG,(math.nan,0.,1.)),(NG,NG,(0.,0.,-1.))):
            with self.subTest(normals=normals):
                self.assertIsNone(interpolate_shading_normal(normals,(1.,0.,0.),geometric_normal=NG))

    def test_invalid_weights_and_normal_transform_fall_back(self):
        for weights in ((.1,.2,.3),(2.,-1.,0.),(math.nan,0.,1.),(True,0.,0.),None):
            self.assertIsNone(interpolate_shading_normal((NG,)*3,weights,geometric_normal=NG))
        for matrix in ((),((1.,),)*3,((math.inf,0.,0.),*I3[1:]),
                       ((True,0.,0.),*I3[1:]),((0.,)*3,)*3):
            self.assertIsNone(interpolate_shading_normal((NG,)*3,(1.,0.,0.),matrix,geometric_normal=NG))

    def test_shared_sphere_edge_has_continuous_optics_despite_two_face_normals(self):
        p00,p10,p01,p11=(unit(p) for p in ((-.18,-.12,1.),(.20,-.12,1.),(-.18,.25,1.),(.20,.25,1.)))
        def face(a,b,c): return unit(cross(tuple(y-x for x,y in zip(a,b)),tuple(y-x for x,y in zip(a,c))))
        ga,gb=face(p00,p10,p01),face(p10,p11,p01)
        self.assertGreater(math.dist(ga,gb),1e-5)
        na=interpolate_shading_normal((p00,p10,p01),(0.,.4,.6),geometric_normal=ga)
        nb=interpolate_shading_normal((p10,p11,p01),(.4,0.,.6),geometric_normal=gb)
        self.assertVector(na,nb)
        a=optical_directions((0.,0.,-1.),ga,na,1.,1.5)
        b=optical_directions((0.,0.,-1.),gb,nb,1.,1.5)
        self.assertTrue(a.used_smooth and b.used_smooth)
        self.assertVector(a.reflected,b.reflected)
        self.assertVector(a.refracted,b.refracted)


class SafeOpticalNormalReference(unittest.TestCase):
    def assertDirection(self,actual,expected):
        if expected is None:
            self.assertIsNone(actual)
        else:
            self.assertIsNotNone(actual)
            self.assertLess(math.dist(actual,expected),3e-15)

    def test_flat_slab_and_tir_are_identical_to_original_geometric_optics(self):
        for direction,ni,nt in ((incoming(30),1.,1.333),(tilted(50),1.333,1.),
                                (tilted(30),1.5,1.),((1.,0.,0.),1.,1.)):
            result=optical_directions(direction,NG,NG,ni,nt)
            self.assertDirection(result.refracted,refract_direction(direction,NG,ni,nt))
            self.assertAlmostEqual(result.fresnel,fresnel_dielectric(abs(direction[2]),ni,nt),places=14)
            self.assertEqual(result.tir,result.refracted is None)

    def test_missing_invalid_reversed_and_large_tilt_fall_back_as_whole_interface(self):
        direction=incoming(25)
        for ns in (None,(0.,0.,0.),(math.nan,0.,1.),(0.,0.,-1.),tilted(35)):
            result=optical_directions(direction,NG,ns,1.,1.5)
            self.assertFalse(result.used_smooth)
            self.assertEqual(result.normal,NG)
            self.assertDirection(result.refracted,refract_direction(direction,NG,1.,1.5))
            self.assertAlmostEqual(result.fresnel,fresnel_dielectric(abs(direction[2]),1.,1.5))

    def test_grazing_incidence_uses_ng_before_sampling(self):
        for direction in (incoming(89.999),incoming(80)):
            ns=tilted(15)
            result=optical_directions(direction,NG,ns,1.,1.5)
            self.assertFalse(result.used_smooth)
            self.assertEqual(result.fallback_reason,'grazing-or-backfacing')

    def test_bad_reflection_rejects_ns_even_when_transmission_would_be_selected(self):
        direction=incoming(70)
        result=optical_directions(direction,NG,tilted(15),1.,1.5)
        self.assertFalse(result.used_smooth)
        self.assertEqual(result.fallback_reason,'reflection-geometric-hemisphere')
        self.assertEqual(result.normal,NG)
        self.assertAlmostEqual(result.fresnel,fresnel_dielectric(math.cos(math.radians(70)),1.,1.5))

    def test_bad_transmission_falls_back_before_it_can_pop_a_medium(self):
        direction=tilted(65)
        result=optical_directions(direction,NG,tilted(25),1.5,1.)
        self.assertFalse(result.used_smooth)
        self.assertEqual(result.fallback_reason,'transmission-geometric-hemisphere')
        self.assertTrue(result.tir)
        self.assertEqual(result.fresnel,1.)
        self.assertIsNone(result.refracted)

    def test_safe_smooth_reflection_and_transmission_respect_geometric_hemispheres(self):
        for theta in (0,10,25,40):
            for tilt in (-10,-5,0,5,10):
                result=optical_directions(incoming(theta),NG,tilted(tilt),1.,1.5)
                if result.used_smooth:
                    self.assertGreater(result.reflected[2],1e-5)
                    if result.refracted is not None:self.assertLess(result.refracted[2],-1e-5)

    def test_smooth_tir_and_reciprocal_safe_transmission(self):
        tir=optical_directions(tilted(55),NG,tilted(-5),1.333,1.)
        self.assertTrue(tir.used_smooth and tir.tir)
        self.assertEqual(tir.fresnel,1.)
        forward=optical_directions(incoming(25),NG,tilted(5),1.,1.5)
        backward=optical_directions(tuple(-c for c in forward.refracted),NG,tilted(5),1.5,1.)
        self.assertTrue(forward.used_smooth and backward.used_smooth)
        for actual,expected in zip(backward.refracted,incoming(25)):
            self.assertAlmostEqual(actual,-expected,places=13)
        self.assertAlmostEqual(forward.fresnel,backward.fresnel,places=13)

    def test_interface_power_matches_independent_electric_field_transmission(self):
        result=optical_directions(incoming(30),NG,tilted(5),1.,1.5)
        ci=-sum(a*b for a,b in zip(incoming(30),result.normal))
        ct=math.sqrt(1-(math.sqrt(1-ci*ci)/1.5)**2)
        ts=2*ci/(ci+1.5*ct)
        tp=2*ci/(1.5*ci+ct)
        power_t=1.5*ct/ci*.5*(ts*ts+tp*tp)
        self.assertAlmostEqual(result.fresnel+power_t,1.,places=13)
        self.assertAlmostEqual((1/1.5)**2*(1.5/1)**2,1.,places=15)

    def test_geometry_alone_controls_stack_and_result_is_immutable(self):
        glass=DielectricMaterial('glass',(1.,)*3,0.,0.,ior=1.5)
        before=MediumStack()
        proposal=before.transition(7,glass,entering=True)
        result=optical_directions(incoming(25),NG,tilted(5),proposal.eta_i,proposal.eta_t)
        self.assertTrue(result.used_smooth)
        self.assertEqual(before.current_ior,1.)
        self.assertEqual(proposal.stack_after.current_ior,1.5)
        with self.assertRaises(FrozenInstanceError):result.normal=(0.,0.,-1.)


class ShaderCounterAndContractTests(unittest.TestCase):
    def test_gpu_helper_marker_and_bounded_atomic_overflow_failure_contract(self):
        # Source contract only; compilation and atomic GPU execution belong to
        # the root single GPU queue, not this CPU reference suite.
        path=Path(__file__).resolve().parents[1]/'src/phymeo_rendering/backends/_shaders/resident_dielectric.glsl'
        text=path.read_text(encoding='utf-8')
        body=text.split('void dielectricCount(',1)[1].split('void dielectricFail(',1)[0]
        # Raw failed-draw counters may wrap; they are NOT valid statistics.
        # fatal32 is mandatory and the host separately refuses publication.
        self.assertIn('atomicAdd',body)
        self.assertNotIn('atomicCompSwap',body)
        self.assertIn('old>0xffffffffu-amount',body)
        self.assertIn('atomicOr(dielectricStatus.words[0],32u)',body)
        self.assertNotIn('for(',body)
        self.assertNotIn('while(',body)
        self.assertIn('constant_id=78',text)
        self.assertIn('PR_DIELECTRIC_NORMAL_ABI!=1u',text)


if __name__=='__main__':unittest.main()
