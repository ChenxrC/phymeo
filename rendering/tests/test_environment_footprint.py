"""Pixel-cube CPU oracles independent of native rendering and GGX levels."""
from fractions import Fraction
import hashlib
import struct
import unittest
from phymeo_rendering._environment_ibl import NativeEnvironmentData
from phymeo_rendering.environment_footprint import pixel_environment_mips


def data(side,base,tail=.123):
    levels=side.bit_length();rest=sum(6*(side>>i)**2 for i in range(1,levels))
    return NativeEnvironmentData(side,levels,base+struct.pack('<4f',tail,tail,tail,1)*rest,b'\0'*144,{'source':'synthetic independent input'})


class PixelEnvironmentTests(unittest.TestCase):
    def test_mip0_is_public_converter_prefix_bit_for_bit_and_other_ggx_levels_unused(self):
        base=struct.pack('<4f',-0.,.1,99.,1)*24
        a=data(2,base,tail=0);b=data(2,base,tail=100)
        x,y=pixel_environment_mips(a),pixel_environment_mips(b)
        self.assertEqual(x.rgba_f32le[:len(base)],base)
        self.assertEqual(x.rgba_f32le,y.rgba_f32le)
        self.assertEqual(x.diagnostics['mip0_sha256'],hashlib.sha256(base).hexdigest())
        self.assertFalse(x.diagnostics['source_ggx_levels_consumed'])

    def test_every_face_and_level_match_direct_fractional_box_integral(self):
        side=8;pixels=[]
        for face in range(6):
            for y in range(side):
                for x in range(side):pixels.extend((float(face+x+y),float(x*x),float(y*y),1.))
        result=pixel_environment_mips(data(side,struct.pack('<'+str(len(pixels))+'f',*pixels)))
        values=struct.unpack('<'+str(len(result.rgba_f32le)//4)+'f',result.rgba_f32le);offset=0
        for level in range(side.bit_length()):
            size=side>>level;block=1<<level
            for face in range(6):
                for y in range(size):
                    for x in range(size):
                        for c in range(3):
                            exact=sum((Fraction(pixels[((face*side+y*block+dy)*side+x*block+dx)*4+c]) for dy in range(block) for dx in range(block)),Fraction())/(block*block)
                            self.assertEqual(values[offset+((face*size+y)*size+x)*4+c],float(exact))
            offset+=6*size*size*4
        self.assertEqual(offset,len(values))

    def test_constant_cube_and_face_isolation_remain_exact(self):
        base=b''.join(struct.pack('<4f',float(f),float(f),float(f),1)*16 for f in range(6))
        result=pixel_environment_mips(data(4,base))
        tail=result.rgba_f32le[-6*16:]
        self.assertEqual(tail,b''.join(struct.pack('<4f',float(f),float(f),float(f),1) for f in range(6)))

    def test_invalid_layout_and_nonfinite_base_reject_instead_of_hidden_resize(self):
        good=data(2,struct.pack('<4f',1,1,1,1)*24)
        from dataclasses import replace
        for bad in (replace(good,side=3),replace(good,mip_levels=1),replace(good,rgba_f32le=b''),
                    replace(good,rgba_f32le=struct.pack('<f',float('nan'))+good.rgba_f32le[4:])):
            with self.assertRaises(ValueError):pixel_environment_mips(bad)


if __name__=='__main__':unittest.main()
