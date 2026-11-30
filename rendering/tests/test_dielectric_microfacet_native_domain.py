"""Actual-FP32 symmetric support boundary and double disk construction checks."""
import math
import struct
from unittest import TestCase
from phymeo_rendering.dielectric_microfacet import (
    _disk_sincos,native_microfacet_supported,eval_dielectric,sample_dielectric,
)


def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def neighbor(x,up):
    bits=struct.unpack('<I',struct.pack('<f',x))[0]
    return struct.unpack('<f',struct.pack('<I',bits+(1 if up else -1)))[0]


class DielectricNativeNumericalDomain(TestCase):
    def test_symmetric_boundary_uses_actual_f32_at_multiple_ior_scales(self):
        for hi,lo in ((1/.95,1.),(1.5,1.425),(4.,3.8),(2.5,2.375)):
            hi,lo=f32(hi),f32(lo)
            for a in (neighbor(lo,False),lo,neighbor(lo,True)):
                if a<1:
                    with self.assertRaises(ValueError):native_microfacet_supported(.02,a,hi)
                    continue
                expected=abs(a-hi)/max(a,hi)>=.05
                self.assertEqual(native_microfacet_supported(.02,a,hi),expected)
                self.assertEqual(native_microfacet_supported(.3,hi,a),expected)
        self.assertTrue(native_microfacet_supported(.3,2.375,2.5))
        # Original request below threshold may round across it: still reject.
        self.assertGreaterEqual(abs(f32(1.42500001)-f32(1.5))/1.5,.05)
        # The other crossing is rejected too: an admitted original request
        # cannot round into an unsupported actual interface.
        self.assertGreaterEqual(abs(1.04500002-f32(1.1))/f32(1.1),.05)
        self.assertLess(abs(f32(1.04500002)-f32(1.1))/f32(1.1),.05)
        for a,b in ((1.42500001,1.5),(1.04500002,f32(1.1))):
            self.assertFalse(native_microfacet_supported(.3,a,b))
            self.assertFalse(native_microfacet_supported(.3,b,a))

    def test_native_rejects_close_pair_without_changing_fp64_math_domain(self):
        ni=1.;nt=neighbor(1.,True)
        self.assertFalse(native_microfacet_supported(.02,ni,nt))
        self.assertFalse(native_microfacet_supported(.3,1.,1.01))
        # Contrast disappearing on upload is also NOT a matched native delta.
        self.assertFalse(native_microfacet_supported(.3,1.,math.nextafter(1.,2.)))
        s=sample_dielectric((0.,0.,1.),.02,ni,nt,(.37,.63),.9)
        self.assertTrue(s.valid and not s.delta)
        self.assertGreater(eval_dielectric((0.,0.,1.),s.wi,.02,ni,nt).pdf,0)

    def test_exact_match_r0_and_common_interfaces_keep_their_own_contract(self):
        self.assertTrue(native_microfacet_supported(.3,1.5,1.5))
        self.assertTrue(native_microfacet_supported(0.,1.,1.00001))
        self.assertTrue(native_microfacet_supported(0.,1.,7.))
        for a,b in ((1.,1.333),(1.,1.5),(1.333,1.5),(1.,4.)):
            self.assertTrue(native_microfacet_supported(.02,a,b))
            self.assertTrue(native_microfacet_supported(.02,b,a))
        with self.assertRaises(ValueError):native_microfacet_supported(.01,1.,1.5)
        with self.assertRaises(ValueError):native_microfacet_supported(.2,1.,4.01)

    def test_double_disk_polynomial_matches_independent_libm_and_unit_circle(self):
        points=[(i+.5)/4096 for i in range(4096)]
        points += [.5/8388608,8388607.5/8388608,math.nextafter(0.,1.),math.nextafter(1.,0.)]
        for u in points:
            c,s=_disk_sincos(u)
            self.assertAlmostEqual(c,math.cos(2*math.pi*u),delta=1e-15)
            self.assertAlmostEqual(s,math.sin(2*math.pi*u),delta=1e-15)
            self.assertAlmostEqual(c*c+s*s,1.,delta=5e-16)

    def test_admitted_tail_quantization_is_not_a_model_null_or_a_success(self):
        # Required-rejection examples: host admission is not an all-uniform
        # representability theorem. The exact mathematical sample is valid,
        # but the actual F32 trace direction has zero continuous support.
        maximum=8388607.5/8388608
        for ni,nt,z in ((f32(1/.95),1.,.5),(f32(1.333),1.5,.1)):
            wo=tuple(map(f32,(math.sqrt(1-z*z),0.,z)))
            self.assertTrue(native_microfacet_supported(1.,ni,nt))
            sample=sample_dielectric(wo,1.,ni,nt,(maximum,f32(.63)),maximum)
            self.assertTrue(sample.valid)
            quantized=tuple(map(f32,sample.wi))
            self.assertEqual(eval_dielectric(wo,quantized,1.,ni,nt).pdf,0.)
