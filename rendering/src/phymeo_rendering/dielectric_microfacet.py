"""Isotropic, single-scattering GGX dielectric reference; no renderer or RNG.

Independent implementation of Walter et al. 2007 (rough transmission), Heitz
2018 (projected-hemisphere GGX visible normals), and PBRT4 sections9.5/9.6
(height-correlated Smith and radiance/importance distinction). No third-party
source code is copied. Source/revision/license notes are in the B3A artifact.

Local +Z is the oriented GEOMETRIC normal: wo and wi point AWAY from the
interface, wo.z>=0. For an exit, construct the opposite local frame and pass the
actual current/target IORs; this module never swaps media from a cosine sign.
Nonzero authored roughness is explicitly [.02,1], alpha=roughness**2, and both
IORs are [1,4]. The numeric reference also accepts the EXACT encoded endpoint
float32(.02) and its alpha square, calculating at that supplied value rather
than replacing it by .02. Native ORIGINAL request admission remains strictly
[.02,1]; this one encoding sentinel does not broaden the authoring domain.
No material parameter is clamped. Zero roughness is a delta
reference (the native caller must keep its existing delta path/RNG). Matched
IOR is straight delta transmission at every roughness. Delta eval/PDF in solid
angle are zero; sample.pdf is DISCRETE probability when sample.delta is true.

The continuous PDF includes Fresnel branch probability and the normal->direction
Jacobian. Invalid macro-hemisphere samples are retained as zero-contribution
null events, never resampled. Their missing probability mass is intentional.
The model has no multiple-scattering compensation. Radiance transmission has
(eta_i/eta_t)**2 exactly once; energy tests use importance/power, or apply its
inverse to the radiance transmission integral. No shading-normal correction.
"""
from dataclasses import dataclass
import math
import struct
from numbers import Real

from .dielectric_optics import fresnel_dielectric, refract_direction

MIN_ROUGHNESS = .02
MIN_FP32_ROUGHNESS = struct.unpack('<f',struct.pack('<f',MIN_ROUGHNESS))[0]
MIN_FP32_ALPHA = MIN_FP32_ROUGHNESS**2
MAX_ROUGH_IOR = 4.
MIN_NATIVE_IOR_CONTRAST = .05


@dataclass(frozen=True)
class MicrofacetEval:
    f: float = 0.
    pdf: float = 0.
    event: str = 'null'


@dataclass(frozen=True)
class MicrofacetSample:
    wi: tuple[float, float, float] | None = None
    f: float = 0.
    pdf: float = 0.
    weight: float = 0.
    event: str = 'null'
    delta: bool = False
    valid: bool = False


def _real(x, name):
    if isinstance(x, bool) or not isinstance(x, Real):
        raise TypeError(f'{name} must be a real number, not bool')
    value = float(x)
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    return value


def _unit(v, name):
    if not isinstance(v, tuple) or len(v) != 3:
        raise TypeError(f'{name} must be a unit three-tuple')
    values = tuple(_real(x, name) for x in v)
    length = math.hypot(*values)
    if not math.isclose(length, 1., rel_tol=0., abs_tol=1e-6):
        raise ValueError(f'{name} must have unit length within 1e-6')
    return tuple(x/length for x in values)


def _parameters(roughness, eta_i, eta_t, mode):
    r, ni, nt = (_real(x, n) for x, n in ((roughness, 'roughness'), (eta_i, 'eta_i'), (eta_t, 'eta_t')))
    if r != 0 and r != MIN_FP32_ROUGHNESS and not MIN_ROUGHNESS <= r <= 1:
        raise ValueError('roughness must be zero, in [.02,1], or exact float32(.02) encoded endpoint; no implicit alpha floor')
    if ni < 1 or nt < 1 or (r != 0 and max(ni, nt) > MAX_ROUGH_IOR):
        raise ValueError('IOR must be >=1; nonzero roughness IOR must be in [1,4]')
    if mode not in ('radiance', 'importance'):
        raise ValueError('mode must be radiance or importance')
    return r, ni, nt


def _uniform(x):
    value = _real(x, 'uniform')
    if not 0 < value < 1:
        raise ValueError('uniforms must be in the OPEN interval (0,1)')
    return value


def native_microfacet_supported(roughness, eta_i, eta_t):
    """Native numerical admission, separate from the FP64 mathematical BSDF.

    Pass original request values. Validate them before packing; then use ACTUAL
    FP32 indices and binary64 symmetric contrast. Nonzero distinct rough pairs
    require abs(ni-nt)/max(ni,nt)>=.05. No snapping, flooring or hidden delta.
    r0 preserves the existing wider smooth-IOR domain; its native packing is
    still the existing backend's responsibility. Exact match remains delta.
    This measured conservative scope is not a guarantee for every direction.
    """
    # This function accepts ORIGINAL requests, not an uploaded-r reference.
    # Do not let the math oracle's explicit encoded-min sentinel relax host
    # admission, even for exact matched IOR.
    requested_r=_real(roughness,'roughness')
    if 0<requested_r<MIN_ROUGHNESS:
        raise ValueError('original nonzero roughness must be in [.02,1]')
    r,ni,nt=_parameters(requested_r,eta_i,eta_t,'radiance')
    if r==0 or ni==nt:
        return True
    if abs(ni-nt)/max(ni,nt)<MIN_NATIVE_IOR_CONTRAST:
        return False
    ni,nt=(struct.unpack('<f',struct.pack('<f',n))[0] for n in (ni,nt))
    return ni!=nt and abs(ni-nt)/max(ni,nt)>=MIN_NATIVE_IOR_CONTRAST


def _dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


def _normal(v):
    length = math.hypot(*v)
    return tuple(x/length for x in v) if length > 0 and math.isfinite(length) else None


def _disk_sincos(u):
    """Double Taylor on [-pi/4,pi/4], also usable in GLSL without double trig.

    Analytic degree17/16 remainder <3e-18. This is a trigonometric evaluation
    approximation, not a change to input distribution or a normal-Z floor.
    """
    quarter=math.floor(4*u+.5)
    x=(u-.25*quarter)*(2*math.pi);z=x*x
    s=1/355687428096000
    for coefficient in (-1/1307674368000,1/6227020800,-1/39916800,1/362880,-1/5040,1/120,-1/6):
        s=coefficient+z*s
    s=x*(1+z*s)
    c=1/20922789888000
    for coefficient in (-1/87178291200,1/479001600,-1/3628800,1/40320,-1/720,1/24,-.5):
        c=coefficient+z*c
    c=1+z*c
    return ((c,s),(-s,c),(-c,-s),(s,-c))[quarter&3]


def ggx_ndf(m, alpha):
    """D(m); alpha in [.0004,1] or the exact encoded-min roughness square."""
    m = _unit(m, 'm')
    a = _real(alpha, 'alpha')
    if a != MIN_FP32_ALPHA and not MIN_ROUGHNESS**2 <= a <= 1:
        raise ValueError('alpha must be in [.0004,1] or the exact encoded-min square')
    if m[2] <= 0:
        return 0.
    denominator = m[0]*m[0] + m[1]*m[1] + (a*m[2])**2
    return a*a/(math.pi*denominator*denominator)


def _root(w, alpha):
    return math.hypot(abs(w[2]), alpha*math.hypot(w[0], w[1]))


def smith_g1(w, alpha):
    w = _unit(w, 'w')
    a = _real(alpha, 'alpha')
    if a != MIN_FP32_ALPHA and not MIN_ROUGHNESS**2 <= a <= 1:
        raise ValueError('alpha must be in [.0004,1] or the exact encoded-min square')
    return 2*abs(w[2])/(abs(w[2])+_root(w, a))


def visible_normal_pdf(wo, m, roughness):
    wo, m = _unit(wo, 'wo'), _unit(m, 'm')
    r, _, _ = _parameters(roughness, 1., 1., 'importance')
    if r == 0:
        return 0.
    if wo[2] < 0:
        raise ValueError('wo must be in the oriented +Z hemisphere')
    if wo[2] == 0 or m[2] <= 0 or _dot(wo, m) <= 0:
        return 0.
    a = r*r
    # G1(wo)/cos_o written without an intermediate grazing-angle division.
    return 2*ggx_ndf(m, a)*_dot(wo, m)/(wo[2]+_root(wo, a))


def sample_visible_normal(wo, roughness, uniforms):
    """Heitz projected-hemisphere construction; independent open 2D uniforms.

    max(0,radicand) only implements the nonnegative square-root domain under
    roundoff. No positive normal-Z/roughness floor changes the distribution.
    """
    wo = _unit(wo, 'wo')
    r, _, _ = _parameters(roughness, 1., 1., 'importance')
    if r == 0:
        raise ValueError('a delta interface has no continuous visible-normal sampler')
    if not isinstance(uniforms, tuple) or len(uniforms) != 2:
        raise TypeError('uniforms must be an independent open two-tuple')
    u, v = map(_uniform, uniforms)
    if wo[2] < 0:
        raise ValueError('wo must be in the oriented +Z hemisphere')
    if wo[2] == 0:
        return None
    a = r*r
    view = _normal((a*wo[0], a*wo[1], wo[2]))
    xy = math.hypot(view[0], view[1])
    t1 = (-view[1]/xy, view[0]/xy, 0.) if xy > 0 else (1., 0., 0.)
    t2 = (view[1]*t1[2]-view[2]*t1[1], view[2]*t1[0]-view[0]*t1[2], view[0]*t1[1]-view[1]*t1[0])
    radius = math.sqrt(u)
    c,s = _disk_sincos(v)
    x, y = radius*c, radius*s
    fraction = (1+view[2])*.5
    y = (1-fraction)*math.sqrt(max(0., 1-x*x)) + fraction*y
    z = math.sqrt(max(0., 1-x*x-y*y))
    normal = tuple(x*t1[i]+y*t2[i]+z*view[i] for i in range(3))
    m = _normal((a*normal[0], a*normal[1], normal[2]))
    return m if m is not None and m[2] > 0 and _dot(wo, m) > 0 else None


def eval_dielectric(wo, wi, roughness, eta_i, eta_t, mode='radiance'):
    """Evaluate full R+T mixture density in SOLID ANGLE, without conditioning on success."""
    wo, wi = _unit(wo, 'wo'), _unit(wi, 'wi')
    r, ni, nt = _parameters(roughness, eta_i, eta_t, mode)
    if wo[2] < 0:
        raise ValueError('wo must be in the oriented +Z hemisphere; orient the frame explicitly')
    if r == 0 or ni == nt or wo[2] == 0 or wi[2] == 0:
        return MicrofacetEval()
    reflection = wi[2] > 0
    q = 1. if reflection else nt/ni
    h = tuple(wo[i]+q*wi[i] for i in range(3))
    length = math.hypot(*h)
    if length == 0:
        return MicrofacetEval()
    m = tuple(x/length for x in h)
    if m[2] < 0:
        m = tuple(-x for x in m)
    om, im = _dot(wo, m), _dot(wi, m)
    if m[2] <= 0 or om <= 0 or (im <= 0 if reflection else im >= 0):
        return MicrofacetEval()
    a = r*r
    D = ggx_ndf(m, a)
    F = fresnel_dielectric(min(1., om), ni, nt)
    co, ci = wo[2], abs(wi[2])
    so, si = _root(wo, a), _root(wi, a)
    geometry = ci*so+co*si
    if geometry == 0:
        raise FloatingPointError('grazing BSDF denominator is not representable')
    if reflection:
        f = F*D/(2*geometry)
        pdf = F*D/(2*(co+so))
        event = 'reflection'
    else:
        # ||wo+q*wi||²/q² equals the refraction half-vector Jacobian denominator.
        # This form avoids subtracting nearly equal microfacet cosine terms.
        jacobian = abs(im)*(q/length)**2
        pm = 2*D*om/(co+so)
        pdf = (1-F)*pm*jacobian
        factor = 1. if mode == 'radiance' else q*q
        f = (1-F)*2*D*abs(om*im)*factor/(geometry*length*length)
        event = 'transmission'
    if not math.isfinite(f) or not math.isfinite(pdf) or f < 0 or pdf < 0:
        raise FloatingPointError('BSDF or PDF is not representable')
    return MicrofacetEval(f, pdf, event)


def sample_dielectric(wo, roughness, eta_i, eta_t, uniforms, u_branch, mode='radiance'):
    """Sample one normal and one Fresnel branch, exactly once; null means zero contribution.

    ``weight=f*abs(wi.z)/pdf`` for a continuous accepted sample. For a delta
    sample this uses its discrete branch probability and delta coefficient.
    No geometry stack is changed here. Native r=0 must keep its old RNG stream.
    """
    wo = _unit(wo, 'wo')
    r, ni, nt = _parameters(roughness, eta_i, eta_t, mode)
    if not isinstance(uniforms, tuple) or len(uniforms) != 2:
        raise TypeError('uniforms must be an independent open two-tuple')
    uniforms = tuple(map(_uniform, uniforms));branch = _uniform(u_branch)
    if wo[2] < 0:
        raise ValueError('wo must be in the oriented +Z hemisphere')
    if wo[2] == 0:
        return MicrofacetSample()
    delta = r == 0 or ni == nt
    m = (0., 0., 1.) if delta else sample_visible_normal(wo, r, uniforms)
    if m is None:
        return MicrofacetSample()
    F = fresnel_dielectric(min(1., _dot(wo, m)), ni, nt)
    if branch < F:
        wi = _normal(tuple(2*_dot(wo, m)*m[i]-wo[i] for i in range(3)))
        event, probability = 'reflection', F
    else:
        wi = refract_direction(tuple(-x for x in wo), m, ni, nt)
        event, probability = 'transmission', 1-F
    if wi is None or (wi[2] <= 0 if event == 'reflection' else wi[2] >= 0):
        return MicrofacetSample(wi=wi)
    if delta:
        weight = (ni/nt)**2 if event == 'transmission' and mode == 'radiance' else 1.
        return MicrofacetSample(wi, probability*weight/abs(wi[2]), probability, weight, event, True, True)
    value = eval_dielectric(wo, wi, r, ni, nt, mode)
    if value.pdf <= 0:
        return MicrofacetSample(wi=wi)
    return MicrofacetSample(wi, value.f, value.pdf, value.f*abs(wi[2])/value.pdf, event, False, True)
