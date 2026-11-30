"""Fixed-uniform VNDF direction finite-difference ORACLE, not a GPU footprint.

Every perturbed direction resamples the VNDF using the SAME supplied normal
u/v and Fresnel uniform; the micro-normal is not frozen in world space. The
world wrapper rebuilds Duff2017/PBRT CoordinateSystem for each perturbed Ng.
Ng is already oriented against the incident ray; no medium/side is inferred.

This differentiates the continuous FP64 sampling map, before native trace vec3
quantization. It does not differentiate branch probabilities, replace spatial
BSDF integration, update a medium stack, or claim Q08/GPU acceptance. There is
no unique pathwise derivative at a branch/null/chart discontinuity. Such cases
return stable=False and None derivatives, never an invented zero differential.

Duff et al. 2017: https://jcgt.org/published/0006/01/01/paper.pdf
The orthonormal-frame equations are independently implemented mathematical
formulae. VNDF/BSDF sources and provenance: dielectric_microfacet.py.
"""
from dataclasses import dataclass, replace
from fractions import Fraction
import math

from .dielectric_microfacet import (
    MicrofacetSample, sample_dielectric, sample_visible_normal, _unit, _real,
)
from .dielectric_microfacet_world import _exact_antiparallel


@dataclass(frozen=True)
class MicrofacetDifferentials:
    sample: MicrofacetSample
    micro_normal: tuple[float, float, float] | None
    dwi_dx: tuple[float, float, float] | None = None
    dwi_dy: tuple[float, float, float] | None = None
    dm_dx: tuple[float, float, float] | None = None
    dm_dy: tuple[float, float, float] | None = None
    stable: bool = False
    reason: str | None = None
    direction_error_dx: float | None = None
    direction_error_dy: float | None = None
    normal_error_dx: float | None = None
    normal_error_dy: float | None = None
    step: float = 0.


@dataclass(frozen=True)
class _Evaluation:
    sample: MicrofacetSample
    micro_normal: tuple[float, float, float] | None
    wo_local: tuple[float, float, float]
    frame_chart: int = 0


class _Unstable(Exception):
    pass


def _vector(value, name):
    if not isinstance(value, tuple) or len(value) != 3:
        raise TypeError(f'{name} must be a finite three-tuple')
    return tuple(_real(x, name) for x in value)


def _dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


def _perturb(v, differential, amount):
    # Predicate on the exact represented FP64 (dyadic) inputs. A floating
    # cross product may underflow/cancel and label a tiny tangent as zero.
    # This CPU oracle can afford an exact predicate; it is not GPU code.
    exact_v=tuple(Fraction(x) for x in v)
    exact_d=tuple(Fraction(x) for x in differential)
    tangent=any(exact_v[i]*exact_d[j]!=exact_v[j]*exact_d[i]
                for i,j in ((0,1),(0,2),(1,2)))
    p=tuple(x+amount*d for x,d in zip(v,differential))
    length=math.hypot(*p)
    if length==0 or not math.isfinite(length):
        raise _Unstable('nonrepresentable_perturbation')
    base_length=math.hypot(*v)
    base=tuple(x/base_length for x in v)
    result=tuple(x/length for x in p)
    if not tangent and _dot(p,v)>0:
        # normalize((1+h*k)*v) is exactly constant while 1+h*k>0.
        # Avoid reporting roundoff as a differential of that constant map.
        return base
    if tangent and result==base:
        raise _Unstable('nonrepresentable_perturbation')
    return result


def duff_frame(normal):
    """Return right-handed (T,B,Ng); explicitly discontinuous sign chart at Nz=0."""
    x,y,z=_unit(normal,'normal')
    sign=-1. if z<0 else 1.
    a=-1/(sign+z);b=x*y*a
    return ((1+sign*x*x*a,sign*b,-sign*x),(b,sign+y*y*a,-y),(x,y,z))


def _local(wo,r,ni,nt,uniforms,branch,mode):
    wo=_unit(wo,'wo')
    if wo[2]<0:raise _Unstable('geometric_hemisphere_change')
    sample=sample_dielectric(wo,r,ni,nt,uniforms,branch,mode)
    m=(0.,0.,1.) if r==0 or ni==nt else sample_visible_normal(wo,r,uniforms)
    return _Evaluation(sample,m,wo)


def _world(incident,normal,r,ni,nt,uniforms,branch,mode):
    t,b,n=duff_frame(normal)
    wo=((0.,0.,1.) if _exact_antiparallel(incident,normal) else
        tuple(-_dot(incident,axis) for axis in (t,b,n)))
    local=_local(wo,r,ni,nt,uniforms,branch,mode)
    transform=lambda v:tuple(math.fsum(v[j]*axis[k] for j,axis in enumerate((t,b,n))) for k in range(3))
    sample=replace(local.sample,wi=transform(local.sample.wi) if local.sample.wi is not None else None)
    m=transform(local.micro_normal) if local.micro_normal is not None else None
    return _Evaluation(sample,m,local.wo_local,-1 if n[2]<0 else 1)


def _pole_crossing(center, points, rough):
    if not rough:return False
    xy=[p.wo_local[:2] for p in points]
    if any(math.hypot(*v)==0 for v in xy):
        # An exactly constant local wo is a constant map, not a fake zero at
        # the pole. Any nontrivial perturbation through it is unsupported.
        return any(p.wo_local!=center.wo_local for p in points)
    for i in range(1,len(points),2):
        a,b=xy[i],xy[i+1]
        cross=a[0]*b[1]-a[1]*b[0]
        scale=math.hypot(*a)*math.hypot(*b)
        if a[0]*b[0]+a[1]*b[1]<0 and abs(cross)<=32*math.ulp(1.)*scale:return True
    return False


def _compute(center, evaluate, r,ni,nt,step,atol,rtol):
    if not center.sample.valid:
        return MicrofacetDifferentials(center.sample,center.micro_normal,reason='central_model_null',step=step)
    points=[center]
    try:
        # axis x/y, full/half step, each plus then minus. No adaptive retries.
        for axis in (0,1):
            for amount in (step,step*.5):
                points.extend((evaluate(axis,amount),evaluate(axis,-amount)))
    except (_Unstable,FloatingPointError,OverflowError) as error:
        return MicrofacetDifferentials(center.sample,center.micro_normal,reason=str(error),step=step)
    if len({p.frame_chart for p in points})!=1:
        return MicrofacetDifferentials(center.sample,center.micro_normal,reason='duff_frame_chart_change',step=step)
    if _pole_crossing(center,points,r!=0 and ni!=nt):
        return MicrofacetDifferentials(center.sample,center.micro_normal,reason='vndf_normal_incidence_chart',step=step)
    if any(not p.sample.valid or p.sample.event!=center.sample.event or p.sample.delta!=center.sample.delta for p in points):
        return MicrofacetDifferentials(center.sample,center.micro_normal,reason='branch_or_null_change',step=step)
    if any(p.micro_normal is None for p in points):
        return MicrofacetDifferentials(center.sample,center.micro_normal,reason='normal_sample_unrepresentable',step=step)
    results=[];errors=[]
    for start in (1,5):
        plus,minus,halfplus,halfminus=points[start:start+4]
        for field in ('wi','micro_normal'):
            pick=lambda p:getattr(p.sample,'wi') if field=='wi' else p.micro_normal
            full=tuple((a-b)/(2*step) for a,b in zip(pick(plus),pick(minus)))
            half=tuple((a-b)/step for a,b in zip(pick(halfplus),pick(halfminus)))
            error=math.dist(full,half)
            results.append(half);errors.append(error)
    if any(not all(math.isfinite(x) for x in d) for d in results) or not all(math.isfinite(e) for e in errors):
        return MicrofacetDifferentials(center.sample,center.micro_normal,reason='finite_difference_unrepresentable',step=step)
    # Order is x direction, x micro-normal, y direction, y micro-normal.
    stable=all(e<=atol+rtol*math.hypot(*d) for d,e in zip(results,errors))
    if not stable:
        return MicrofacetDifferentials(center.sample,center.micro_normal,reason='finite_difference_not_converged',
            direction_error_dx=errors[0],direction_error_dy=errors[2],normal_error_dx=errors[1],normal_error_dy=errors[3],step=step)
    return MicrofacetDifferentials(center.sample,center.micro_normal,results[0],results[2],results[1],results[3],True,None,
        errors[0],errors[2],errors[1],errors[3],step)


def _settings(step,atol,rtol):
    step,atol,rtol=(_real(v,n) for v,n in ((step,'step'),(atol,'atol'),(rtol,'rtol')))
    if step<=0 or step*.5==0 or atol<0 or rtol<0:raise ValueError('step/half-step must be positive, tolerances nonnegative')
    return step,atol,rtol


def fixed_uniform_differentials(wo,dwo_dx,dwo_dy,roughness,eta_i,eta_t,uniforms,u_branch,
                                mode='radiance',*,step=1e-3,atol=1e-8,rtol=1e-3):
    """Local FP64 dwi/dm per input coordinate, holding all three uniforms fixed.

    Perturbations are normalize(wo +/- h*dwo); any longitudinal derivative is
    projected out by that explicitly defined unit-direction map. Compare h and
    h/2 without automatically reducing h until a branch happens to agree.
    """
    wo=_unit(wo,'wo');derivatives=(_vector(dwo_dx,'dwo_dx'),_vector(dwo_dy,'dwo_dy'))
    if wo[2]<0:raise ValueError('wo must be oriented into +Z')
    settings=_settings(step,atol,rtol)
    center=_local(wo,roughness,eta_i,eta_t,uniforms,u_branch,mode)
    evaluate=lambda axis,h:_local(_perturb(wo,derivatives[axis],h),roughness,eta_i,eta_t,uniforms,u_branch,mode)
    return _compute(center,evaluate,roughness,eta_i,eta_t,*settings)


def world_fixed_uniform_differentials(incident,normal,dincident_dx,dincident_dy,dnormal_dx,dnormal_dy,
                                      roughness,eta_i,eta_t,uniforms,u_branch,mode='radiance',*,
                                      step=1e-3,atol=1e-8,rtol=1e-3):
    """World-space direction and micro-normal derivatives using rebuilt Duff frames.

    incident is a direction OF TRAVEL; normal is already oriented geometric Ng
    toward the current medium. Both are normalized. Derivative inputs are per
    screen/path coordinate. Every perturbed D/Ng is normalized, the frame and
    local wo are rebuilt, and the same uniforms drive a NEW visible normal.
    """
    incident=_unit(incident,'incident');normal=_unit(normal,'normal')
    if _dot(incident,normal)>0:raise ValueError('normal must be oriented against incident, not inferred by this oracle')
    dD=(_vector(dincident_dx,'dincident_dx'),_vector(dincident_dy,'dincident_dy'))
    dN=(_vector(dnormal_dx,'dnormal_dx'),_vector(dnormal_dy,'dnormal_dy'))
    settings=_settings(step,atol,rtol)
    center=_world(incident,normal,roughness,eta_i,eta_t,uniforms,u_branch,mode)
    evaluate=lambda axis,h:_world(_perturb(incident,dD[axis],h),_perturb(normal,dN[axis],h),
        roughness,eta_i,eta_t,uniforms,u_branch,mode)
    return _compute(center,evaluate,roughness,eta_i,eta_t,*settings)
