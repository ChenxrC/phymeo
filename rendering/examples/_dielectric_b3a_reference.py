"""Independent B3A analytic geometry, photometry and pixel quadrature.

This is a small controlled-case integrator, not an independent full renderer.
It never calls the native BVH, mip/footprint code, dielectric sampler/eval/pdf,
or uses a native render as calibration. RGB8/RGBE decoding is an input contract.
Opaque direct lighting uses its existing single-light GGX/uncorrelated-Smith
model; rough dielectric transport/energy has a separate independent oracle.
"""
import math
import numpy as np
from phymeo_rendering.environment import load_environment
from _dielectric_b3a_scene import analytic_panels,texture_bytes


CASES=('oblique_npot','parallel_glass','tir_reflection','normal_hdr','environment_hdr','rough_quartet','geometric_edge')
MEASURE_SEEDS=[0,7,19,42,59,71,83,97]
REFERENCE_SEEDS=[113,127,139,151,163,179,191,211]


def validate_protocol(p):
    if p.get('schema')!='phymeo-b3a-quality-protocol-v1' or p.get('status')!='frozen-before-first-B3-capture':
        raise ValueError('requires reviewed frozen B3A protocol')
    for key,value in dict(seeds=MEASURE_SEEDS,reference_seeds=REFERENCE_SEEDS,camera_samples=16,fresnel_paths=8,
            uniform_batches=8,reference_batches=64,max_events=32,adaptive=False,accumulation=True,guides=True,
            smooth_normals=True,dielectric_mode='ggx',roughness_controls=[0.,.05,.15,.3]).items():
        if p.get(key)!=value:raise ValueError('frozen protocol budget/contract changed: '+key)
    if tuple(p.get('cases',{}))!=CASES:raise ValueError('all seven frozen cases required in declared order')
    expected=dict(alias_rgb_rmse_on_over_off_max=.8,mean_linear_luminance_relative_bias_max=.03,
        resolvable_detail_contrast_reference_ratio_min=.9,detail_rgb_rmse_on_over_off_max=1.02,
        detail_gradient_error_on_over_off_max=1.02,edge_shift_px_max=.5,single_scatter_power_energy_max=1.02)
    if any(p.get('targets',{}).get(k)!=v for k,v in expected.items()):raise ValueError('frozen threshold changed')
    if p.get('variants')!={'off':dict(texture_filtering='legacy',texture_max_anisotropy=8),
                           'on':dict(texture_filtering='footprint',texture_max_anisotropy=8)}:
        raise ValueError('off/on must retain identical anisotropy setting and explicit filtering')
    for name,case in p['cases'].items():
        w,h=case['size']
        for key in ('alias_roi_xyxy','detail_roi_xyxy'):
            if case.get(key):
                a,b,c,d=case[key]
                if not 0<=a<c<=w or not 0<=b<d<=h:raise ValueError('invalid frozen ROI '+name)


def srgb_linear(encoded):
    c=np.asarray(encoded,dtype=float)/255.
    return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)


def bilinear(image,uv,*,clamp_v=False):
    """Repeat at texel centres; optional lat-long vertical clamp."""
    image=np.asarray(image,dtype=float);h,w=image.shape[:2];uv=np.asarray(uv,dtype=float)
    x=uv[...,0]*w-.5;y=uv[...,1]*h-.5
    if clamp_v:y=np.clip(y,0,h-1)
    left=np.floor(x).astype(np.int64);top=np.floor(y).astype(np.int64)
    a=(x-left)[...,None];b=(y-top)[...,None]
    yy=top.clip(0,h-1) if clamp_v else top%h
    yn=(top+1).clip(0,h-1) if clamp_v else (top+1)%h
    return ((1-b)*((1-a)*image[yy,left%w]+a*image[yy,(left+1)%w])
            +b*((1-a)*image[yn,left%w]+a*image[yn,(left+1)%w]))


def ray_directions(camera,pixel_x,pixel_y):
    d=np.stack(((pixel_x-camera.cx_px)/camera.fx_px,(camera.cy_px-pixel_y)/camera.fy_px,-np.ones_like(pixel_x)),axis=-1)
    d/=np.linalg.norm(d,axis=-1,keepdims=True)
    q=np.asarray(camera.world_pose.orientation_xyzw);v=q[:3];c=np.cross(v,d)
    return d+2*(q[3]*c+np.cross(v,c))


def fresnel(cosine,n1,n2):
    cosine=np.asarray(cosine,dtype=float)
    sine2=(n1/n2)**2*np.maximum(0.,1-cosine*cosine)
    ct=np.sqrt(np.maximum(0.,1-sine2))
    rs=(n1*cosine-n2*ct)/(n1*cosine+n2*ct)
    rp=(n2*cosine-n1*ct)/(n2*cosine+n1*ct)
    return np.where(sine2>=1,1.,(rs*rs+rp*rp)*.5)


def direct_rgb(albedo,normal,view,light,illuminance,roughness):
    """Analytic opaque direct BRDF, no stochastic estimator or fitted response."""
    N=np.asarray(normal);V=np.asarray(view);L=np.asarray(light)
    nv=np.maximum(np.sum(N*V,axis=-1),1e-5);nl=np.maximum(np.sum(N*L,axis=-1),0.)
    half=V+L;half/=np.linalg.norm(half,axis=-1,keepdims=True)
    nh=np.maximum(np.sum(N*half,axis=-1),0.);vh=np.maximum(np.sum(V*half,axis=-1),0.)
    a2=max(roughness*roughness,.045*.045)**2
    D=a2/(np.pi*(1+(a2-1)*nh*nh)**2)
    Gv=2*nv/(nv+np.sqrt(a2+(1-a2)*nv*nv));Gl=2*nl/(nl+np.sqrt(a2+(1-a2)*nl*nl))
    F=.04+.96*(1-vh)**5
    spec=D*Gv*Gl*F/np.maximum(4*nv*nl,1e-8)
    return (((1-F)[...,None]*albedo/np.pi+spec[...,None])*nl[...,None])*illuminance


def _panel_radiance(origin,direction,panels,*,normal_map=False,intensity=math.pi,shadow=1.):
    shape=direction.shape[:-1];result=np.zeros(shape+(3,));nearest=np.full(shape,np.inf)
    image=texture_bytes('normal' if normal_map else 'color')
    image=image.astype(float)/255. if normal_map else srgb_linear(image)
    for p in panels:
        den=direction@p['normal'];num=np.sum((p['point']-origin)*p['normal'],axis=-1)
        t=np.divide(num,den,out=np.full_like(den,np.inf),where=den!=0)
        hit=origin+t[...,None]*direction;delta=hit-p['point']
        st=np.stack((delta@p['e1'],delta@p['e2']),axis=-1)@p['inv_gram'].T
        valid=(t>0)&(t<nearest)&(st[...,0]>=0)&(st[...,0]<=1)&(st[...,1]>=0)&(st[...,1]<=1)
        uv=p['uv0']+st[...,:1]*p['uv1']+st[...,1:]*p['uv2']
        texel=bilinear(image,uv)
        if normal_map:
            # This fixture is an untransformed +Z plane, with T=+X/B=+Y.
            normal=2*texel-1;normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
            albedo=np.full_like(normal,.2);roughness=.3
        else:normal=p['normal'];albedo=texel;roughness=1.
        color=direct_rgb(albedo,normal,-direction,p['normal'],intensity,roughness)*shadow
        result=np.where(valid[...,None],color,result);nearest=np.where(valid,t,nearest)
    return result


def point_radiance(case,camera,extra,pixel_x,pixel_y,prepared=None):
    """Exact controlled geometry per point ray, prior to any pixel filtering."""
    d=ray_directions(camera,pixel_x,pixel_y);o=np.asarray(camera.world_pose.position_m)
    prepared=prepared or {}
    if case=='environment_hdr':
        image=prepared.get('environment')
        if image is None:image=load_environment(extra['environment'])
        uv=np.stack((np.arctan2(d[...,1],d[...,0])/(2*np.pi)+.5,
                     np.arccos(np.clip(d[...,2],-1,1))/np.pi),axis=-1)
        return bilinear(image,uv,clamp_v=True)
    panels=prepared.get('panels') or analytic_panels(extra)
    if case in ('oblique_npot','normal_hdr'):
        return _panel_radiance(o,d,panels,normal_map=case=='normal_hdr',intensity=extra['intensity'])
    if case=='tir_reflection':
        f=(extra.get('glass_front_z_m',-1.)-o[2])/d[...,2]
        entry=o+f[...,None]*d
        if np.any(fresnel(-d[...,2],1.5,1.)!=1.):raise ValueError('TIR reference ray is below critical angle')
        reflected=d*np.array((1.,1.,-1.))
        return _panel_radiance(entry,reflected,panels,shadow=1-float(fresnel(1.,1.5,1.)))
    if case=='parallel_glass':
        front_z=extra['glass_front_z_m'];back_z=extra['glass_back_z_m']
        front=o+((front_z-o[2])/d[...,2])[...,None]*d
        inside=np.stack((d[...,0]/1.5,d[...,1]/1.5,-np.sqrt(1-(d[...,0]**2+d[...,1]**2)/1.5**2)),axis=-1)
        step=inside*((front_z-back_z)/-inside[...,2])[...,None]
        F=fresnel(-d[...,2],1.,1.5);result=np.zeros_like(d)
        shadow=(1-float(fresnel(1.,1.,1.5)))**2
        # Opaque N=L, roughness1: diffuse<=1 and spec<=1/(4*cosV)
        # in this scene's pi illuminance. Bound the whole remaining FINITE
        # geometric series, not one term and not an empirical GPU tolerance.
        radiance_bound=1+1/(4*float(np.min(-d[...,2])))
        work=prepared.get('work')
        for k in range(16):
            tail=(1-F)**2*F**(2*k)*(1-F**(2*(16-k)))/(1-F*F)
            omitted_bound=float(np.max(tail))*radiance_bound
            if omitted_bound<=1e-12 and not prepared.get('force_all_slab_terms',False):
                if work is not None:
                    work['max_omitted_absolute_rgb_bound']=max(work.get('max_omitted_absolute_rgb_bound',0.),omitted_bound)
                    work['omitted_point_path_terms']=work.get('omitted_point_path_terms',0)+int(np.prod(d.shape[:-1]))*(16-k)
                    work['minimum_evaluated_slab_terms']=min(work.get('minimum_evaluated_slab_terms',16),k)
                break
            back=front+(2*k+1)*step;back[...,2]=back_z
            result+=((1-F)**2*F**(2*k))[...,None]*_panel_radiance(back,d,panels,shadow=shadow)
        return result
    raise ValueError('no independent full RGB integrator for '+case)


def pixel_reference(case,camera,extra,indices,*,axis=128,chunk_pixels=16,work=None):
    """Tensor Gauss-Legendre unit-square pixel integral, memory bounded."""
    if type(axis) is not int or axis<1:raise ValueError('positive integer quadrature axis required')
    indices=np.asarray(indices,dtype=np.int64)
    if np.any(indices<0) or np.any(indices>=camera.width*camera.height):raise ValueError('reference pixel index outside camera')
    node,weight=np.polynomial.legendre.leggauss(axis);node=(node+1)*.5;weight=weight*.5
    yy,xx=np.meshgrid(node,node,indexing='ij');weights=(weight[:,None]*weight[None,:]).reshape(-1)
    prepared=({'environment':load_environment(extra['environment'])} if case=='environment_hdr' else {'panels':analytic_panels(extra)})
    if work is not None:prepared['work']=work
    result=np.empty((len(indices),3),dtype=np.float64)
    for start in range(0,len(indices),chunk_pixels):
        part=indices[start:start+chunk_pixels];x=part%camera.width;y=part//camera.width
        points=point_radiance(case,camera,extra,x[:,None]+xx.ravel(),y[:,None]+yy.ravel(),prepared)
        result[start:start+len(part)]=np.sum(points*weights[None,:,None],axis=1)
    return result


def bounded_ratio(numerator,denominator,*,zero_zero=None):
    if not math.isfinite(numerator) or not math.isfinite(denominator) or numerator<0 or denominator<0:
        raise ValueError('nonnegative finite error measures required')
    if denominator==0:return zero_zero if numerator==0 else math.inf
    return numerator/denominator
