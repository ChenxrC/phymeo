"""Ordinary pixel-footprint cubemap mips, separate from material GGX IBL.

Input is the PUBLIC prepared environment. Its first six faces are copied BIT
FOR BIT. Coarser levels are equal face-UV-area boxes of that mip0, not the
roughness-prefiltered levels. No native image is sampled to calibrate them.
This does not replace source-HDR reference integration or diffuse SH.
"""
from array import array
from dataclasses import dataclass
import hashlib
import json
import math
import sys

from ._environment_ibl import NativeEnvironmentData


@dataclass(frozen=True, slots=True)
class PixelEnvironmentData:
    side: int
    mip_levels: int
    rgba_f32le: bytes
    provenance: str

    @property
    def diagnostics(self):
        return json.loads(self.provenance)


def _decode(raw):
    values=array('f');values.frombytes(raw)
    if sys.byteorder!='little':values.byteswap()
    return values


def _encode(values):
    if sys.byteorder=='little':return values.tobytes()
    values=array('f',values);values.byteswap();return values.tobytes()


def pixel_environment_mips(data: NativeEnvironmentData) -> PixelEnvironmentData:
    """Generate ordinary cube mips while preserving converter mip0 exactly.

    Shape/order are level-major, then Vulkan faces +X,-X,+Y,-Y,+Z,-Z,
    top-row-first RGBA32F LE; shader axes remain world XYZ -> cube XZY.
    The box kernel is in face UV. It is neither an angular GGX convolution nor
    an assertion of exact spherical/pixel integration at visibility seams.
    """
    if not isinstance(data,NativeEnvironmentData):
        raise TypeError('pixel environment requires public NativeEnvironmentData')
    side=data.side;levels=data.mip_levels
    if type(side) is not int or not 2<=side<=1024 or side&(side-1):
        raise ValueError('pixel cube side must be power of two in [2,1024]')
    if type(levels) is not int or levels!=side.bit_length():
        raise ValueError('pixel cube requires complete mip chain through 1x1')
    expected=sum(6*(side>>i)**2*16 for i in range(levels))
    if not isinstance(data.rgba_f32le,bytes) or len(data.rgba_f32le)!=expected or expected>128*1024*1024:
        raise ValueError('prepared environment byte range/capacity mismatch')
    base_bytes=data.rgba_f32le[:6*side*side*16]
    base=_decode(base_bytes)
    for i,v in enumerate(base):
        if not math.isfinite(v) or (i%4==3 and v!=1.) or (i%4!=3 and not 0<=v<=100):
            raise ValueError('pixel cube mip0 needs finite RGB [0,100] and A1')
    output=bytearray(base_bytes)
    # Direct from ORIGINAL base, rather than cascading FP32 means, so every
    # logical level has one final FP32 rounding and a known equal-area kernel.
    for level in range(1,levels):
        size=side>>level;block=1<<level
        result=array('f',[1.])*(6*size*size*4)
        for face in range(6):
            for y in range(size):
                for x in range(size):
                    destination=((face*size+y)*size+x)*4
                    for c in range(3):
                        total=math.fsum(base[((face*side+y*block+dy)*side+x*block+dx)*4+c]
                                       for dy in range(block) for dx in range(block))
                        result[destination+c]=total/(block*block)
        output.extend(_encode(result))
    assert len(output)==expected
    provenance=dict(source=data.diagnostics,
        layout='level-major six faces +X,-X,+Y,-Y,+Z,-Z, top-row-first RGBA32F LE',
        axis_transform='world xyz -> sampler xzy',
        mip0='bitwise-identical prefix of public prepare_native_environment().rgba_f32le',
        mip0_sha256=hashlib.sha256(base_bytes).hexdigest(),
        rgba_sha256=hashlib.sha256(output).hexdigest(),
        filtering='ordinary equal-face-UV-area box from mip0; FP64 sums and one FP32 output rounding per level',
        distinction='pixel footprint spatial mip levels; NOT material roughness GGX-prefilter levels',
        source_ggx_levels_consumed=False,
        limitations='local face-UV box approximation, not exact spherical/pixel integral; dedicated native sampler required')
    return PixelEnvironmentData(side,levels,bytes(output),json.dumps(provenance,allow_nan=False))
