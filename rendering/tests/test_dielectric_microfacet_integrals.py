"""Independent NDF/slope quadrature, direct solid angle, and VNDF Monte Carlo.

The NDF oracle below NEVER calls production eval, PDF, Smith, Fresnel or VNDF.
It integrates GGX projected NDF normals with an explicit change of measure to
visible normals, then smooth facet optics. Direct sphere quadrature supplies a
second coordinate system. No distribution is conditioned on non-null success.
"""
import math
from unittest import TestCase
import numpy as np
from phymeo_rendering.dielectric_microfacet import eval_dielectric,sample_dielectric


def view(z):return (math.sqrt(1-z*z),0.,z)


def radical(index,base):
    value=0.;scale=1/base
    while index:
        index,digit=divmod(index,base);value+=digit*scale;scale/=base
    return value


def ndf_power_oracle(wo,r,ni,nt,order=160,azimuth=256):
    """Independent deterministic slope integral. Returns POWER and probability mass."""
    nodes,weights=np.polynomial.legendre.leggauss(order);u=(nodes+1)*.5
    phi=(np.arange(azimuth)+.5)*(2*math.pi/azimuth)
    alpha=r*r;tan2=alpha*alpha*u/(1-u);z=1/np.sqrt(1+tan2);s=np.sqrt(tan2)*z
    m=np.stack(np.broadcast_arrays(s[:,None]*np.cos(phi),s[:,None]*np.sin(phi),z[:,None]),axis=-1)
    wo=np.asarray(wo);co=wo[2];om=m@wo
    normal_weights=np.broadcast_to(weights[:,None]/(2*azimuth),om.shape)
    so=math.sqrt(co*co+alpha*alpha*(1-co*co));G1=2*co/(co+so)
    visible=G1*np.maximum(om,0)/(co*m[...,2]);ci=np.clip(om,0.,1.)
    eta=ni/nt;sin2_t=eta*eta*np.maximum(0.,1-ci*ci);ct=np.sqrt(np.maximum(0.,1-sin2_t))
    rs=np.divide(ni*ci-nt*ct,ni*ci+nt*ct,out=np.ones_like(ci),where=(ni*ci+nt*ct)>0)
    rp=np.divide(nt*ci-ni*ct,nt*ci+ni*ct,out=np.ones_like(ci),where=(nt*ci+ni*ct)>0)
    F=np.where(sin2_t>=1.,1.,.5*(rs*rs+rp*rp))
    R=2*om[...,None]*m-wo
    T=-eta*wo+(eta*om-ct)[...,None]*m
    rvalid=R[...,2]>0;tvalid=(T[...,2]<0)&(sin2_t<1)
    def correction(w):
        c=np.abs(w[...,2]);root=np.sqrt(c*c+alpha*alpha*(w[...,0]**2+w[...,1]**2))
        return np.divide(c*(co+so),c*so+co*root,out=np.zeros_like(c),where=(c*so+co*root)>0)
    average=lambda x:float(np.sum(normal_weights*x))
    rmass=average(visible*F*rvalid);tmass=average(visible*(1-F)*tvalid)
    return dict(reflection_power=average(visible*F*rvalid*correction(R)),
        transmission_power=average(visible*(1-F)*tvalid*correction(T)),
        reflection_mass=rmass,transmission_mass=tmass,null_mass=1-rmass-tmass,
        visible_mass=average(visible),method='projected NDF Gauss slope/azimuth integral; no production math calls')


def monte_carlo(wo,r,ni,nt,count=8192):
    power=0.;accepted=0;R=0;T=0
    for i in range(1,count+1):
        s=sample_dielectric(wo,r,ni,nt,(radical(i,2),radical(i,3)),radical(i,5),'importance')
        if s.valid:
            accepted+=1;power+=s.weight;R+=s.event=='reflection';T+=s.event=='transmission'
    return dict(power=power/count,valid_mass=accepted/count,null_mass=1-accepted/count,reflection_mass=R/count,transmission_mass=T/count)


def sphere_integral(wo,r,ni,nt,order=100,azimuth=192):
    z,weights=np.polynomial.legendre.leggauss(order);out=dict(pdf=0.,power=0.,radiance_converted_power=0.)
    for cosine,weight in zip(z,weights):
        s=math.sqrt(1-cosine*cosine)
        for j in range(azimuth):
            phi=2*math.pi*(j+.5)/azimuth;wi=(s*math.cos(phi),s*math.sin(phi),float(cosine))
            e=eval_dielectric(wo,wi,r,ni,nt,'importance');rad=eval_dielectric(wo,wi,r,ni,nt,'radiance')
            dw=float(weight)*2*math.pi/azimuth
            out['pdf']+=e.pdf*dw;out['power']+=e.f*abs(cosine)*dw
            out['radiance_converted_power']+=rad.f*abs(cosine)*(1. if cosine>0 else (nt/ni)**2)*dw
    return out


class DielectricMicrofacetIntegrals(TestCase):
    def test_vndf_mc_agrees_with_independent_slope_energy_and_null_mass(self):
        cases=[(.02,1.,1.5,1.),(.15,1.,1.333,.5),(.3,1.,1.5,.1),(.4,1.5,1.,.8),(.8,1.5,1.,.2),(1.,4.,1.,.1)]
        for r,ni,nt,z in cases:
            with self.subTest(r=r,ni=ni,nt=nt,z=z):
                expected=ndf_power_oracle(view(z),r,ni,nt);sampled=monte_carlo(view(z),r,ni,nt)
                power=expected['reflection_power']+expected['transmission_power']
                self.assertLessEqual(power,1.02)
                self.assertLessEqual(sampled['power'],1.02)
                self.assertAlmostEqual(expected['visible_mass'],1.,delta=.012)
                self.assertAlmostEqual(sampled['power'],power,delta=.015)
                for k in ('null_mass','reflection_mass','transmission_mass'):
                    self.assertAlmostEqual(sampled[k],expected[k],delta=.015)

    def test_direct_solid_angle_pdf_plus_null_and_power_crosscheck(self):
        wo=view(.5);r=.8;ni=1.;nt=1.5
        direct=sphere_integral(wo,r,ni,nt)
        independent=ndf_power_oracle(wo,r,ni,nt,order=240,azimuth=384)
        sampled=monte_carlo(wo,r,ni,nt,count=16384)
        self.assertAlmostEqual(direct['pdf']+sampled['null_mass'],1.,delta=.012)
        self.assertAlmostEqual(direct['power'],independent['reflection_power']+independent['transmission_power'],delta=.008)
        self.assertAlmostEqual(direct['power'],direct['radiance_converted_power'],places=12)
        self.assertLessEqual(direct['power'],1.02)

    def test_independent_oracle_converges_without_raising_energy_or_normalizing_null(self):
        wo=view(.5)
        low=ndf_power_oracle(wo,.3,1.,1.5,order=80,azimuth=128)
        high=ndf_power_oracle(wo,.3,1.,1.5,order=240,azimuth=384)
        for key in ('reflection_power','transmission_power','reflection_mass','transmission_mass'):
            self.assertAlmostEqual(low[key],high[key],delta=.006)
        # Rough normal incidence can produce below-macrosurface reflections;
        # missing mass must remain explicit rather than be conditioned away.
        broad=ndf_power_oracle((0.,0.,1.),1.,1.,1.5)
        self.assertGreater(broad['null_mass'],.02)
        self.assertLess(broad['reflection_power']+broad['transmission_power'],.99)
