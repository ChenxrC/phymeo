"""World direction quantization must precede the density/throughput evaluation."""
import math
import struct
from unittest import TestCase

from phymeo_rendering.dielectric_microfacet import (
    eval_dielectric,sample_dielectric,ggx_ndf,native_microfacet_supported,
    MIN_FP32_ROUGHNESS,MIN_FP32_ALPHA,
)
from phymeo_rendering.dielectric_microfacet_world import (
    world_frame,sample_dielectric_world,eval_dielectric_world,_world_inputs,
)

def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def unit(v):return tuple(x/math.hypot(*v) for x in v)
def dot(a,b):return math.fsum(x*y for x,y in zip(a,b))
def world(v,frame):return tuple(math.fsum(v[j]*frame[j][i] for j in range(3)) for i in range(3))


class WorldMicrofacetQuantization(TestCase):
    def test_double_frame_rotation_covariance_without_trace_quantization(self):
        wo=unit((.6,.1,.8));r=.3;u=(.37,.63)
        for N in (unit((.3,.8,.5)),unit((.8,-.6,-.2)),(0.,0.,-1.)):
            frame=world_frame(N);D=tuple(-x for x in world(wo,frame))
            for branch in (.001,.9):
                expected=sample_dielectric(wo,r,1.,1.5,u,branch)
                actual=sample_dielectric_world(D,N,r,1.,1.5,u,branch,trace_float32=False)
                self.assertTrue(actual.supported and actual.valid)
                self.assertLess(math.dist(actual.wi,world(expected.wi,frame)),2e-15)
                self.assertAlmostEqual(actual.pdf/expected.pdf,1.,delta=5e-13)
                self.assertAlmostEqual(actual.weight,expected.weight,delta=1e-14)

    def test_quantized_world_sample_is_evaluated_at_actual_returned_ray(self):
        N=tuple(map(f32,unit((.3,.8,.5))));D=tuple(map(f32,unit((-.8,-.2,-.5))))
        for r in map(f32,(.02,.05,.15,.3,.7,1.)):
            for ni,nt in ((1.,1.333),(1.333,1.),(1.,1.5),(1.5,1.)):
                for branch in (.001,.9):
                    sample=sample_dielectric_world(D,N,r,ni,nt,(.37,.63),branch)
                    self.assertTrue(sample.supported,sample.reason)
                    if not sample.valid:continue
                    self.assertEqual(sample.wi,tuple(map(f32,sample.wi)))
                    value=eval_dielectric_world(D,N,sample.wi,r,ni,nt)
                    cosine=abs(dot(unit(sample.wi),unit(N)))
                    self.assertAlmostEqual(sample.f,value.f,delta=max(1e-12,abs(value.f)*1e-12))
                    self.assertAlmostEqual(sample.pdf,value.pdf,delta=max(1e-12,abs(value.pdf)*1e-12))
                    self.assertAlmostEqual(sample.weight,value.f*cosine/value.pdf,delta=1e-12)

    def test_original_incident_bits_are_preserved_for_exact_matched_ior(self):
        D=tuple(map(f32,unit((-.8,-.2,-.5))));N=tuple(map(f32,unit((.3,.8,.5))))
        for r in (.02,.3,1.):
            sample=sample_dielectric_world(D,N,r,1.5,1.5,(.37,.63),.9)
            self.assertTrue(sample.valid and sample.supported and sample.delta)
            self.assertEqual(sample.wi,D)
            self.assertEqual(sample.event,'transmission')
            self.assertEqual(sample.weight,1.)
            self.assertEqual(sample.pdf,1.)

    def test_world_model_null_is_distinct_from_quantized_unsupported(self):
        maximum=8388607.5/8388608
        null=sample_dielectric_world((0.,0.,-1.),(0.,0.,1.),1.,1.,1.5,(.9,.123),1e-12)
        self.assertTrue(null.supported)
        self.assertFalse(null.valid)
        self.assertEqual(null.event,'null')
        wo=tuple(map(f32,(math.sqrt(.75),0.,.5)))
        bad=sample_dielectric_world(tuple(-x for x in wo),(0.,0.,1.),f32(.7),f32(1/.95),1.,
            (maximum,f32(.63)),maximum)
        self.assertFalse(bad.supported)
        self.assertFalse(bad.valid)
        self.assertEqual(bad.reason,'quantized_direction_without_support')

    def test_legacy_two_quantization_counterexample_has_zero_final_support(self):
        # Fixed captured CPU witness: production candidate0 evaluated local
        # PDF first, then F32 frame*wi/normalize changed its support. Inverse
        # below uses F64 to exclude a false issue from F32 transpose alone.
        import numpy as np
        f=np.float32
        N=np.array((.793958306312561,-.584123432636261,-.1686117798089981),dtype=f)
        D=np.array((-.7958552241325378,-.05162495747208595,-.6032822132110596),dtype=f)
        x,y,z=N;s=f(-1);a=f(-1)/f(s+z);b=f(x*y*a)
        frame=np.column_stack((np.array((f(1+s*x*x*a),f(s*b),f(-s*x)),dtype=f),
                               np.array((b,f(s+y*y*a),f(-y)),dtype=f),N))
        wo=tuple(map(float,frame.T@(-D)));r=f32(.7);ni=1.;nt=f32(1.0526317358016968)
        maximum=8388607.5/8388608;uv=(maximum,f32(.63))
        latent=sample_dielectric(wo,r,ni,nt,uv,maximum)
        local=np.asarray(latent.wi,dtype=f)
        self.assertGreater(eval_dielectric(wo,tuple(map(float,local)),r,ni,nt).pdf,1.)
        mapped=frame@local;ray=mapped/np.sqrt(np.sum(mapped*mapped,dtype=f),dtype=f)
        recovered=np.linalg.solve(frame.astype(float),ray.astype(float));recovered/=np.linalg.norm(recovered)
        self.assertEqual(eval_dielectric(wo,tuple(map(float,recovered)),r,ni,nt).pdf,0.)
        # New reference either rejects the final world direction or provides
        # its actual density. Never quietly accepts the old local PDF.
        actual=sample_dielectric_world(tuple(map(float,D)),tuple(map(float,N)),r,ni,nt,uv,maximum)
        if actual.supported and actual.valid:
            evaluated=eval_dielectric_world(tuple(map(float,D)),tuple(map(float,N)),actual.wi,r,ni,nt)
            self.assertGreater(evaluated.pdf,0.)
            self.assertAlmostEqual(actual.pdf,evaluated.pdf,delta=actual.pdf*1e-12)
        else:
            self.assertFalse(actual.supported)

    def test_world_radiance_transmission_eta_factor_occurs_once(self):
        N=unit((.3,.8,.5));D=unit((-.8,-.2,-.5))
        radiance=sample_dielectric_world(D,N,.3,1.,1.5,(.37,.63),.9,'radiance')
        importance=sample_dielectric_world(D,N,.3,1.,1.5,(.37,.63),.9,'importance')
        self.assertEqual(radiance.wi,importance.wi)
        self.assertEqual(radiance.event,'transmission')
        self.assertAlmostEqual(radiance.weight/importance.weight,(1/1.5)**2,delta=1e-14)

    def test_world_orientation_and_open_uniforms_are_explicit(self):
        with self.assertRaises(ValueError):sample_dielectric_world((0.,0.,1.),(0.,0.,1.),.3,1.,1.5,(.37,.63),.9)
        with self.assertRaises(ValueError):sample_dielectric_world((0.,0.,-1.),(0.,0.,1.),.3,1.,1.5,(0.,.63),.9)

    def test_actual_encoded_minimum_and_adjacent_f32_values_are_not_clamped(self):
        minimum=f32(.02);bits=struct.unpack('<I',struct.pack('<f',minimum))[0]
        lower=struct.unpack('<f',struct.pack('<I',bits-1))[0]
        upper=struct.unpack('<f',struct.pack('<I',bits+1))[0]
        self.assertEqual(minimum,MIN_FP32_ROUGHNESS)
        self.assertEqual(minimum*minimum,MIN_FP32_ALPHA)
        self.assertLess(minimum,.02)
        D=tuple(map(f32,unit((-.8,-.2,-.5))));N=tuple(map(f32,unit((.3,.8,.5))))
        for r in (minimum,.02,upper):
            for ni,nt in ((1.,1.5),(1.5,1.),(1.5,1.5)):
                sample=sample_dielectric_world(D,N,r,ni,nt,(f32(.37),f32(.63)),f32(.9))
                self.assertTrue(sample.supported and sample.valid,sample.reason)
                actual=eval_dielectric_world(D,N,sample.wi,r,ni,nt)
                if not sample.delta:self.assertGreater(actual.pdf,0.)
        for operation in (
            lambda:sample_dielectric_world(D,N,lower,1.,1.5,(.37,.63),.9),
            lambda:eval_dielectric_world(D,N,D,lower,1.,1.5),
            lambda:sample_dielectric_world(D,N,math.nextafter(minimum,.02),1.,1.5,(.37,.63),.9),
        ):
            with self.assertRaises(ValueError):operation()
        # Exact r-encoding is retained in D(alpha), not silently replaced by
        # nominal .02. The peak differs detectably despite the tiny r gap.
        peak=ggx_ndf((0.,0.,1.),minimum*minimum)
        self.assertAlmostEqual(peak/(1/(math.pi*minimum**4)),1.,delta=5e-16)
        self.assertGreater(peak,ggx_ndf((0.,0.,1.),.02**2))
        # Host receives ORIGINAL requests and must reject the encoded value
        # if someone supplies it as an authored r below .02, including match.
        for ni,nt in ((1.,1.5),(1.5,1.5)):
            for r in (lower,minimum,math.nextafter(.02,0.)):
                with self.assertRaises(ValueError):native_microfacet_supported(r,ni,nt)
            self.assertTrue(native_microfacet_supported(.02,ni,nt))
            self.assertTrue(native_microfacet_supported(upper,ni,nt))

    def test_exact_antiparallel_inputs_use_the_normal_incidence_identity(self):
        N=(.30304574966430664,.8081220388412476,.5050762891769409)
        D=tuple(-x for x in N)
        _,frame,wo=_world_inputs(D,N)
        self.assertEqual(wo,(0.,0.,1.))
        u=(f32(.37),f32(.63));branch=f32(.001);r=f32(.02);nt=f32(1.333)
        expected=sample_dielectric((0.,0.,1.),r,1.,nt,u,branch)
        mapped=tuple(map(f32,unit(world(expected.wi,frame))))
        actual=sample_dielectric_world(D,N,r,1.,nt,u,branch)
        self.assertTrue(actual.valid and actual.supported)
        self.assertEqual(actual.wi,mapped)
        evaluated=eval_dielectric_world(D,N,actual.wi,r,1.,nt)
        self.assertAlmostEqual(actual.pdf,evaluated.pdf,delta=actual.pdf*1e-12)

    def test_scaled_exact_antiparallel_and_nearby_noncollinear_are_distinct(self):
        # Common dyadic scale factors give exactly proportional, non-axis F32
        # vectors with slightly different lengths, still within the unit gate.
        base=f32(1/3);bits=struct.unpack('<I',struct.pack('<f',base))[0]
        scaled=struct.unpack('<f',struct.pack('<I',bits+1))[0]
        N=(2*base,base,2*base);D=(-2*scaled,-scaled,-2*scaled)
        self.assertNotEqual(D,tuple(-x for x in N))
        self.assertEqual(_world_inputs(D,N)[2],(0.,0.,1.))
        D_bits=struct.unpack('<I',struct.pack('<f',D[0]))[0]
        perturbed=(struct.unpack('<f',struct.pack('<I',D_bits+1))[0],D[1],D[2])
        self.assertNotEqual(_world_inputs(perturbed,N)[2],(0.,0.,1.))
        # Even a much smaller FP64-only tangent is not snapped by the CPU exact
        # predicate. This reference also accepts high precision math inputs.
        N64=(.6,0.,.8);near=(-.6,1e-30,-.8)
        self.assertNotEqual(_world_inputs(near,N64)[2],(0.,0.,1.))
