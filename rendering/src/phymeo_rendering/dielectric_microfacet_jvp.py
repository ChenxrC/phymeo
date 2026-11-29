"""Fixed-Ng GGX same-uniform forward-mode JVP, before trace quantization.

One primal/two-tangent VNDF+optics sweep. The micro-normal is differentiated,
not frozen. Optional axis-endpoint/secant checks are a hybrid guard, not proof
of smoothness throughout a two-dimensional cell. Existing samplers/ABI and
finite-difference oracle tolerances are unchanged. No BSDF/eta weight, medium
stack, RNG, GPU resource or final trace direction is changed by this module.
"""
from dataclasses import dataclass
import math
from .dielectric_microfacet import _unit,_real,_parameters,_uniform,_disk_sincos
from .dielectric_microfacet_world import _world_inputs,_to_local,sample_dielectric_world_latent
from .dielectric_optics import fresnel_dielectric

ATOL=1e-8
RTOL=1e-3
ROUND_GUARD=128*math.ulp(1.)

@dataclass(frozen=True)
class FixedNgJvp:
    wi_world: tuple | None = None
    micro_normal_world: tuple | None = None
    dwi_dx: tuple | None = None
    dwi_dy: tuple | None = None
    dm_dx: tuple | None = None
    dm_dy: tuple | None = None
    event: str = 'null'
    valid: bool = False
    reason: str | None = None
    guard_radius: float = 0.
    primal_evaluations: int = 0

class _Fallback(Exception):pass

@dataclass(frozen=True)
class _D:
    v: float
    x: float=0.
    y: float=0.
    def __add__(a,b):
        b=_d(b);return _D(a.v+b.v,a.x+b.x,a.y+b.y)
    __radd__=__add__
    def __neg__(a):return _D(-a.v,-a.x,-a.y)
    def __sub__(a,b):return a+-_d(b)
    def __rsub__(a,b):return _d(b)+-a
    def __mul__(a,b):
        b=_d(b);return _D(a.v*b.v,a.x*b.v+a.v*b.x,a.y*b.v+a.v*b.y)
    __rmul__=__mul__
    def __truediv__(a,b):
        b=_d(b)
        if b.v==0:raise _Fallback('nonfinite')
        q=a.v/b.v;return _D(q,(a.x-q*b.x)/b.v,(a.y-q*b.y)/b.v)
    def __rtruediv__(a,b):return _d(b)/a
def _d(x):return x if isinstance(x,_D) else _D(float(x))
def _sqrt(a):
    a=_d(a)
    if a.v<=0:raise _Fallback('nondifferentiable_radicand')
    s=math.sqrt(a.v);return _D(s,a.x/(2*s),a.y/(2*s))
def _dot(a,b):return sum((x*y for x,y in zip(a,b)),_D(0.))
def _normalize(v):
    length=_sqrt(_dot(v,v));return tuple(x/length for x in v)
def _cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def _values(v):return tuple(x.v for x in v)
def _finite(v):return all(math.isfinite(a) for s in v for a in (s.v,s.x,s.y))
def _world(v,frame):return _normalize(tuple(sum((v[j]*frame[j][i] for j in range(3)),_D(0.)) for i in range(3)))
def _vector(v,name):
    if not isinstance(v,tuple) or len(v)!=3:raise TypeError(name+' must be a finite three-tuple')
    return tuple(_real(x,name) for x in v)

def _sweep(frame,wo0,D,dx,dy,r,ni,nt,u):
    incident=_normalize(tuple(_D(v,a,b) for v,a,b in zip(D,dx,dy)))
    projected=_normalize(tuple(-sum((incident[i]*axis[i] for i in range(3)),_D(0.)) for axis in frame))
    # Keep exactly the existing centre/canonical definition; derivatives follow
    # the same mathematical normalized direction map (not rounding derivatives).
    wo=tuple(_D(v,a.x,a.y) for v,a in zip(wo0,projected))
    if wo[2].v<=0:raise _Fallback('grazing_input')
    if math.hypot(wo[0].v,wo[1].v)==0:raise _Fallback('vndf_pole')
    alpha=r*r;view=_normalize((alpha*wo[0],alpha*wo[1],wo[2]))
    xy=_sqrt(view[0]*view[0]+view[1]*view[1])
    t1=(-view[1]/xy,view[0]/xy,_D(0.));t2=_cross(view,t1)
    radius=math.sqrt(u[0]);c,s=_disk_sincos(u[1]);x=_D(radius*c)
    fraction=.5*(1+view[2])
    y=(1-fraction)*math.sqrt(max(0.,1-x.v*x.v))+fraction*(radius*s)
    z=_sqrt(1-x*x-y*y)
    hemisphere=tuple(x*t1[i]+y*t2[i]+z*view[i] for i in range(3))
    m=_normalize((alpha*hemisphere[0],alpha*hemisphere[1],hemisphere[2]))
    om=_dot(wo,m)
    if not _finite(m) or not math.isfinite(om.v):raise _Fallback('nonfinite')
    if m[2].v<=0 or om.v<=0:raise _Fallback('central_model_null')
    if om.v>1:raise _Fallback('roundoff_domain')
    eta=ni/nt;sin2=eta*eta*(1-om.v)*(1+om.v)
    if abs(1-sin2)<=ROUND_GUARD*max(1.,abs(sin2)):raise _Fallback('critical_angle')
    F=fresnel_dielectric(om.v,ni,nt)
    if abs(u[2]-F)<=ROUND_GUARD:raise _Fallback('branch_ambiguous')
    reflected=u[2]<F
    if reflected:wi=_normalize(tuple(2*om*m[i]-wo[i] for i in range(3)))
    else:
        if sin2>=1:raise _Fallback('critical_angle')
        sinT=eta*math.sqrt(max(0.,(1-om.v)*(1+om.v)))
        ct=math.sqrt(max(0.,(1-sinT)*(1+sinT)))
        if ct==0:raise _Fallback('critical_angle')
        coefficient=eta*eta*om.v/ct
        transmitted=_D(ct,coefficient*om.x,coefficient*om.y)
        wi=_normalize(tuple(-eta*wo[i]+(eta*om-transmitted)*m[i] for i in range(3)))
    if (wi[2].v<=0 if reflected else wi[2].v>=0):raise _Fallback('central_model_null')
    w,mw=_world(wi,frame),_world(m,frame)
    if not _finite(w) or not _finite(mw):raise _Fallback('nonfinite')
    return w,mw,'reflection' if reflected else 'transmission'

def fixed_ng_jvp(incident,oriented_ng,dincident_dx,dincident_dy,roughness,eta_i,eta_t,uniforms,*,guard_radius=0.):
    """World-space same-u JVP with constant geometric Ng, per whole-cell dD.

    Only r>0 is supported; r0 belongs to the existing native smooth path.
    Exact matched IOR preserves incoming derivatives without VNDF/eta factors;
    callers provide unit-ray direction derivatives. For other interfaces the
    normalized input-direction map projects longitudinal perturbations away.
    guard_radius=.5 checks +/-half-cell on each axis and secant/JVP agreement;
    it is finite sampled evidence, never a whole-square smoothness guarantee.
    """
    try:
        D=_unit(incident,'incident');normal=_unit(oriented_ng,'oriented_ng')
        dx=_vector(dincident_dx,'dincident_dx');dy=_vector(dincident_dy,'dincident_dy')
        radius=_real(guard_radius,'guard_radius')
    except (ValueError,OverflowError):return FixedNgJvp(reason='invalid_input')
    if radius<0:return FixedNgJvp(reason='invalid_input')
    try:r,ni,nt=_parameters(roughness,eta_i,eta_t,'radiance')
    except (ValueError,OverflowError):return FixedNgJvp(reason='unsupported_parameters',guard_radius=radius)
    if not isinstance(uniforms,tuple) or len(uniforms)!=3:raise TypeError('three fixed open uniforms required')
    try:
        u=tuple(map(_uniform,uniforms));_,frame,wo=_world_inputs(incident,oriented_ng)
    except (ValueError,OverflowError):return FixedNgJvp(reason='invalid_input',guard_radius=radius)
    if r==0:return FixedNgJvp(reason='smooth_path_required',guard_radius=radius)
    if ni==nt:
        return FixedNgJvp(D,normal,dx,dy,(0.,0.,0.),(0.,0.,0.),'transmission',True,None,radius,0)
    evaluations=1
    try:
        w,m,event=_sweep(frame,wo,D,dx,dy,r,ni,nt,u)
        derivatives=(tuple(a.x for a in w),tuple(a.x for a in m),tuple(a.y for a in w),tuple(a.y for a in m))
        if radius>0:
            for axis,derivative in enumerate((dx,dy)):
                # Fixed-Ng local XY before normalization is affine in t.
                # A possible axis pole crossing can therefore be rejected with
                # a numerical error bound, without an arbitrary angular snap.
                a=tuple(-sum(D[i]*f[i] for i in range(3)) for f in frame)
                b=tuple(-sum(derivative[i]*f[i] for i in range(3)) for f in frame)
                b2=b[0]*b[0]+b[1]*b[1]
                if b2>0:
                    t=-(a[0]*b[0]+a[1]*b[1])/b2
                    if abs(t)<=radius:
                        closest=math.hypot(a[0]+t*b[0],a[1]+t*b[1])
                        bound=ROUND_GUARD*(math.hypot(*a[:2])+abs(t)*math.hypot(*b[:2]))
                        if closest<=bound:raise _Fallback('neighbour_pole')
                points=[]
                for sign in (1.,-1.):
                    raw=tuple(x+sign*radius*d for x,d in zip(D,derivative))
                    perturbed=tuple(x/math.hypot(*raw) for x in raw)
                    local=_to_local(tuple(-x for x in perturbed),frame)
                    if local is None or local[2]<=0:raise _Fallback('neighbour_grazing')
                    p=sample_dielectric_world_latent(frame,local,r,ni,nt,u);evaluations+=1
                    if not p.supported:raise _Fallback('neighbour_numerical')
                    if not p.valid or p.event!=event:raise _Fallback('neighbour_branch_or_null')
                    points.append(p)
                for field,slot in (('wi_world',axis*2),('micro_normal_world',axis*2+1)):
                    secant=tuple((x-y)/(2*radius) for x,y in zip(getattr(points[0],field),getattr(points[1],field)))
                    jvp=derivatives[slot]
                    if math.dist(secant,jvp)>ATOL+RTOL*math.hypot(*jvp):raise _Fallback('linearization_error')
        return FixedNgJvp(_values(w),_values(m),derivatives[0],derivatives[2],derivatives[1],derivatives[3],event,True,None,radius,evaluations)
    except _Fallback as error:
        return FixedNgJvp(reason=str(error),guard_radius=radius,primal_evaluations=evaluations)
    except (OverflowError,ZeroDivisionError,FloatingPointError,ValueError):
        return FixedNgJvp(reason='nonfinite',guard_radius=radius,primal_evaluations=evaluations)
