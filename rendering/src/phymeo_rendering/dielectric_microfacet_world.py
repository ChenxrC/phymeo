"""CPU reference for world-space GGX sampling and final trace quantization.

The frame, VNDF, optics and eval use binary64. With trace_float32=True, only
the FINAL WORLD direction is rounded to FP32; f/pdf are evaluated at that
returned direction, never at a local or latent direction. Input parameters
are used as supplied: native probes must supply their actual uploaded FP32
values. Native N1 host admission is a separate, unchanged contract.

This is a numeric oracle, not a GPU implementation or a footprint derivative.
It reuses the independently tested BSDF math; it is not a second independent
BSDF formulation. FloatingPointError/numerical unsupported cannot become a
model-null sample or a retry. Native r0 must still bypass the new GPU sampler.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
import struct

from .dielectric_microfacet import (
    MicrofacetSample, MicrofacetEval, _unit, _parameters, _uniform,
    _dot, _normal, sample_visible_normal, eval_dielectric,
)
from .dielectric_optics import fresnel_dielectric, refract_direction


@dataclass(frozen=True)
class WorldMicrofacetSample(MicrofacetSample):
    supported: bool = True
    reason: str | None = None


@dataclass(frozen=True)
class WorldMicrofacetEval(MicrofacetEval):
    supported: bool = True
    reason: str | None = None


def world_frame(oriented_ng):
    """Binary64 right-handed Duff frame (T,B,Ng), after normalizing Ng."""
    x,y,z=_unit(oriented_ng,'oriented_ng');sign=-1. if z<0 else 1.
    a=-1/(sign+z);b=x*y*a
    return ((1+sign*x*x*a,sign*b,-sign*x),(b,sign+y*y*a,-y),(x,y,z))


def _to_local(v,frame):
    return _normal(tuple(_dot(v,axis) for axis in frame))


def _to_world(v,frame):
    return _normal(tuple(math.fsum(v[j]*frame[j][i] for j in range(3)) for i in range(3)))


def _exact_antiparallel(incident,normal):
    # Exact predicate on original represented dyadic inputs. Do not use an
    # angular tolerance or normalized projection residual to recognize the
    # normal-incidence identity: that would change near-normal sample maps.
    d=tuple(Fraction(x) for x in incident);n=tuple(Fraction(x) for x in normal)
    return (all(d[i]*n[j]==d[j]*n[i] for i,j in ((0,1),(0,2),(1,2)))
            and sum(x*y for x,y in zip(d,n))<0)


def _world_inputs(incident,normal):
    original=incident
    D=_unit(incident,'incident');frame=world_frame(normal)
    wo=(0.,0.,1.) if _exact_antiparallel(incident,normal) else _to_local(tuple(-x for x in D),frame)
    if wo is None or wo[2]<0:
        raise ValueError('oriented_ng must face the incident medium; no side inference')
    return original,frame,wo


def _float32(x):
    return struct.unpack('<f',struct.pack('<f',x))[0]


def _trace_direction(v,quantize):
    try:
        result=tuple(map(_float32,v)) if quantize else v
    except (OverflowError,struct.error):
        return None
    if not all(math.isfinite(x) for x in result) or (quantize and any(0<abs(x)<2**-126 for x in result)):
        return None
    return result if math.isclose(math.hypot(*result),1.,rel_tol=0.,abs_tol=1e-6) else None


def eval_dielectric_world(incident,oriented_ng,scattered,roughness,eta_i,eta_t,mode='radiance'):
    """Solid-angle eval at an actual WORLD direction; delta density is zero."""
    _,frame,wo=_world_inputs(incident,oriented_ng)
    wi=_to_local(_unit(scattered,'scattered'),frame)
    value=eval_dielectric(wo,wi,roughness,eta_i,eta_t,mode)
    return WorldMicrofacetEval(value.f,value.pdf,value.event)


def sample_dielectric_world(incident,oriented_ng,roughness,eta_i,eta_t,uniforms,u_branch,
                            mode='radiance',*,trace_float32=True):
    """Sample once, return world wi and f/pdf/weight for THAT returned ray.

    supported=True, valid=False denotes only the continuous model's macro-
    hemisphere null. Loss of support after trace quantization is unsupported,
    requires whole-frame rejection in native transport, and never resamples.
    Exact matched IOR returns the original incident tuple without any cast or
    normalization, preserving the precision transport's same-line cursor.
    """
    if type(trace_float32) is not bool:raise TypeError('trace_float32 must be bool')
    original,frame,wo=_world_inputs(incident,oriented_ng)
    r,ni,nt=_parameters(roughness,eta_i,eta_t,mode)
    if not isinstance(uniforms,tuple) or len(uniforms)!=2:
        raise TypeError('uniforms must be an independent open two-tuple')
    uniforms=tuple(map(_uniform,uniforms));branch=_uniform(u_branch)
    if wo[2]==0:return WorldMicrofacetSample()
    delta=r==0 or ni==nt
    m=(0.,0.,1.) if delta else sample_visible_normal(wo,r,uniforms)
    if m is None:return WorldMicrofacetSample(supported=False,reason='visible_normal_unrepresentable')
    F=fresnel_dielectric(min(1.,_dot(wo,m)),ni,nt)
    reflected=branch<F
    if reflected:
        incoming=_normal(tuple(2*_dot(wo,m)*m[i]-wo[i] for i in range(3)))
        probability=F;event='reflection'
    else:
        incoming=refract_direction(tuple(-x for x in wo),m,ni,nt)
        probability=1-F;event='transmission'
    if incoming is None:return WorldMicrofacetSample(supported=False,reason='optical_direction_unrepresentable')
    if (incoming[2]<=0 if reflected else incoming[2]>=0):
        return WorldMicrofacetSample()
    world=original if not reflected and ni==nt else _trace_direction(_to_world(incoming,frame),trace_float32)
    if world is None:return WorldMicrofacetSample(supported=False,reason='trace_direction_unrepresentable')
    actual=_to_local(_unit(world,'trace_direction'),frame)
    if actual is None or (actual[2]<=0 if reflected else actual[2]>=0):
        return WorldMicrofacetSample(wi=world,supported=False,reason='quantized_macro_hemisphere')
    if delta:
        weight=(ni/nt)**2 if not reflected and mode=='radiance' else 1.
        return WorldMicrofacetSample(world,probability*weight/abs(actual[2]),probability,weight,event,True,True)
    value=eval_dielectric(wo,actual,r,ni,nt,mode)
    if value.pdf<=0:
        return WorldMicrofacetSample(wi=world,supported=False,reason='quantized_direction_without_support')
    weight=value.f*abs(actual[2])/value.pdf
    if not math.isfinite(weight):return WorldMicrofacetSample(wi=world,supported=False,reason='weight_unrepresentable')
    return WorldMicrofacetSample(world,value.f,value.pdf,weight,event,False,True)
