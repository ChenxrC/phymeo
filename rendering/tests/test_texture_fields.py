"""Independent continuous-bilinear L0 and polynomial integral oracles."""
import hashlib, math, struct, unittest
from fractions import Fraction
from phymeo_rendering.texture_data import TextureData
from phymeo_rendering.texture_filtering import (field_color_mips,field_normal_mips,mip_atlas,
    _bilinear_scalar,_roughness_cell_moment)


def image(w,h,raw):
    raw=bytes(raw);return TextureData(w,h,raw,hashlib.sha256(raw).hexdigest())
def floats(raw):return struct.unpack('<'+'f'*(len(raw)//4),raw)

class ContinuousFieldTests(unittest.TestCase):
    def test_roughness_midpoint_reconstructs_authored_linear_field(self):
        mip=field_color_mips(None,image(2,1,(0,0,0,255,255,255)))
        a=floats(mip.levels[0].rgba32f)
        self.assertEqual((a[3],a[7]),(0,1))
        r=_bilinear_scalar((a[3],a[7]),2,1,1,.5)
        self.assertEqual(r,.5);self.assertEqual(r**4,.0625)
        self.assertNotEqual(r,.5**.25)
        # Integral over a complete periodic 0->1->0 ramp is 1/5, not 1/2.
        self.assertAlmostEqual(floats(mip.levels[-1].rgba32f)[3],1/5,delta=1e-8)

    def test_tiny_roughness_cell_has_analytic_fourth_moment(self):
        delta=Fraction(1,200)
        expected=Fraction(1,16)+delta**2/2+delta**4/5
        actual=_roughness_cell_moment((0,1),2,1,1-float(delta),1+float(delta),.4,.6)
        self.assertAlmostEqual(actual,float(expected),delta=3e-16)

    def test_normal_l0_preserves_raw_magnified_bilinear_field(self):
        src=image(2,1,(204,128,230,51,128,230));m=field_normal_mips(src)
        a=floats(m.levels[0].rgba32f)
        expected=tuple(struct.unpack('<f',struct.pack('<f',2*v/255-1))[0] for v in src.rgb8)
        self.assertEqual(a[:3],expected[:3]);self.assertEqual(a[4:7],expected[3:])
        self.assertNotAlmostEqual(math.hypot(*a[:3]),1,places=4)
        raw=tuple((a[c]+a[4+c])/2 for c in range(3));normal=tuple(v/math.hypot(*raw) for v in raw)
        self.assertAlmostEqual(normal[0],0,delta=1e-7)
        # No raw interpolated vector length is advertised as unresolved variance.
        self.assertEqual(a[3],1);self.assertEqual(m.semantic,'raw_normal_field_v2')

    def test_npot_roughness_cell_integral_conserves_full_period(self):
        src=image(5,3,[v for i in range(15) for v in ((i*43)%256,)*3]);m=field_color_mips(None,src)
        base=floats(m.levels[0].rgba32f);values=base[3::4]
        whole=_roughness_cell_moment(values,5,3,0,5,0,3)
        coarse=m.levels[1];a=floats(coarse.rgba32f)
        self.assertAlmostEqual(sum(a[3::4])/(coarse.width*coarse.height),whole,delta=2e-8)
        self.assertAlmostEqual(floats(m.levels[-1].rgba32f)[3],whole,delta=2e-8)

    def test_field_atlas_still_has_exact_independent_periodic_guards(self):
        src=image(3,1,(0,128,255,255,128,255,128,128,255));chain=field_normal_mips(src);a=mip_atlas((chain,))
        for mip,(ox,oy,w,h) in zip(chain.levels,a.rectangles[0]):
            for y in range(-1,h+1):
                for x in range(-1,w+1):
                    offset=((oy+y)*a.width+ox+x)*16
                    source=((y%h)*w+x%w)*16
                    self.assertEqual(a.rgba32f[offset:offset+16],mip.rgba32f[source:source+16])

if __name__=='__main__':unittest.main()
