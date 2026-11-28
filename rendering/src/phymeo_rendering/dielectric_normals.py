"""Bounded shading-normal optics reference; geometric boundaries remain unchanged.

Ng alone decides media, offsets and hit filtering. Ns is a visual approximation
for smooth low-angle normal variation, not analytic curved geometry, a silhouette
fix or a complete bidirectional shading-normal BSDF. Before sampling a branch,
both candidate directions and their Fresnel/TIR values are computed together.
An unsafe candidate falls back as one unit to Ng. No sampled direction is bent,
clipped or renormalized toward a preferred hemisphere after branch selection.

No extra throughput multiplier is introduced. The transport's Fresnel branch
probabilities and radiance eta-squared factors remain separate and unchanged.
Background convergence, noise, true subdivision and roughness remain other work.

Geometric/shading normal distinction and medium conventions:
https://www.pbr-book.org/4ed/Geometry_and_Transformations/Interactions
https://www.pbr-book.org/4ed/Reflection_Models/BSDF_Representation
"""
from dataclasses import dataclass
import math
from numbers import Real

from .dielectric_optics import fresnel_dielectric, refract_direction

MAX_NORMAL_TILT_COS = .8660254  # approximately cos(30 degrees), shared with GLSL
GRAZING_COS_MIN = 1e-4
GEOMETRIC_HEMISPHERE_MIN = 1e-5
IDENTITY_NORMAL_MATRIX = ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))


def _unit(value):
    if not isinstance(value,(tuple,list)) or len(value)!=3:
        return None
    if any(isinstance(c,bool) or not isinstance(c,Real) for c in value):
        return None
    try:
        v=tuple(float(c) for c in value)
    except (OverflowError,ValueError):
        return None
    if not all(math.isfinite(c) for c in v):
        return None
    scale=max(map(abs,v))
    if scale==0:
        return None
    scaled=tuple(c/scale for c in v)
    length=math.hypot(*scaled)
    return tuple(c/length for c in scaled)


def _dot(a,b):
    return math.fsum(x*y for x,y in zip(a,b))


def interpolate_shading_normal(vertex_normals,weights,normal_matrix=IDENTITY_NORMAL_MATRIX,*,geometric_normal):
    """Normalize inverse-transpose(sum(weights*local_unit_vertex_normals)).

    normal_matrix is the ROW-MAJOR 3x3 inverse-transpose of world-from-mesh.
    It excludes translation. GPU uses transpose(mat3(world-to-local)) instead.
    Interpolate before applying the normal matrix; normalizing transformed
    vertices before blending would distort nonuniformly scaled normal fields.
    Missing/invalid data or any reversed transformed vertex returns None.
    """
    ng=_unit(geometric_normal)
    if ng is None or not isinstance(vertex_normals,(tuple,list)) or len(vertex_normals)!=3:
        return None
    normals=tuple(_unit(n) for n in vertex_normals)
    if any(n is None for n in normals):
        return None
    try:
        if len(weights)!=3 or len(normal_matrix)!=3 or any(len(row)!=3 for row in normal_matrix):
            return None
        if any(isinstance(w,bool) or not isinstance(w,Real) for w in weights):
            return None
        if any(isinstance(c,bool) or not isinstance(c,Real) for row in normal_matrix for c in row):
            return None
        w=tuple(float(c) for c in weights)
        matrix=tuple(tuple(float(c) for c in row) for row in normal_matrix)
    except (TypeError,ValueError,OverflowError):
        return None
    if not all(math.isfinite(c) for row in matrix for c in row):
        return None
    if not all(math.isfinite(c) and -1e-5<=c<=1+1e-5 for c in w) or abs(sum(w)-1)>1e-5:
        return None
    def transform(n):
        try:
            return tuple(math.fsum(a*b for a,b in zip(row,n)) for row in matrix)
        except (OverflowError,ValueError):
            return (math.nan,)*3
    for normal in normals:
        transformed=_unit(transform(normal))
        if transformed is None or _dot(transformed,ng)<=0:
            return None
    blended=tuple(math.fsum(w[i]*normals[i][axis] for i in range(3)) for axis in range(3))
    return _unit(transform(blended))


@dataclass(frozen=True,slots=True)
class OpticalNormalResult:
    geometric_normal: tuple[float,float,float]
    normal: tuple[float,float,float]
    reflected: tuple[float,float,float]
    refracted: tuple[float,float,float] | None
    fresnel: float
    tir: bool
    used_smooth: bool
    fallback_reason: str | None


def _directions(direction,normal,ni,nt):
    ci=max(0.,min(1.,-_dot(direction,normal)))
    reflected=_unit(tuple(d+2*ci*n for d,n in zip(direction,normal)))
    refracted=refract_direction(direction,normal,ni,nt)
    f=fresnel_dielectric(ci,ni,nt)
    return reflected,refracted,f,refracted is None


def optical_directions(incident,geometric_normal,shading_normal,eta_i,eta_t) -> OpticalNormalResult:
    """Choose an entire safe optical interface BEFORE a random branch is chosen.

    Incident is the direction of travel. Geometric normal is outward. Explicit
    indices already come from the Ng-defined medium transition; no swapping or
    medium update occurs here. Ns is oriented using Ng's entry/exit side only.
    At most ~30 degree tilt is allowed, both incoming cosines must exceed 1e-4,
    reflection must have Ng cosine >1e-5 and a non-TIR transmission <-1e-5.
    TIR is evaluated from the ultimately selected optical normal. A flat Ns=Ng
    reproduces the original interface, including its exact critical-angle limit.
    """
    direction,ng=_unit(incident),_unit(geometric_normal)
    if direction is None or ng is None:
        raise ValueError('incident and geometric_normal must be finite nonzero vectors')
    entering=_dot(direction,ng)<0
    oriented=ng if entering else tuple(-c for c in ng)
    fallback=_directions(direction,oriented,eta_i,eta_t)
    def result(values,normal,used,reason):
        return OpticalNormalResult(ng,normal,*values,used,reason)
    ns=_unit(shading_normal)
    if ns is None:
        return result(fallback,oriented,False,'missing-or-invalid-normal')
    if _dot(ns,ng)<MAX_NORMAL_TILT_COS:
        return result(fallback,oriented,False,'reversed-or-excessive-tilt')
    candidate=ns if entering else tuple(-c for c in ns)
    if -_dot(direction,oriented)<=GRAZING_COS_MIN or -_dot(direction,candidate)<=GRAZING_COS_MIN:
        return result(fallback,oriented,False,'grazing-or-backfacing')
    values=_directions(direction,candidate,eta_i,eta_t)
    reflected,refracted,_,_=values
    if reflected is None or _dot(reflected,oriented)<=GEOMETRIC_HEMISPHERE_MIN:
        return result(fallback,oriented,False,'reflection-geometric-hemisphere')
    if refracted is not None and _dot(refracted,oriented)>=-GEOMETRIC_HEMISPHERE_MIN:
        return result(fallback,oriented,False,'transmission-geometric-hemisphere')
    return result(values,candidate,True,None)
