// Isotropic GGX/height-correlated Smith dielectric + Heitz2018 VNDF.
// Independent math, no third-party source port; B3A microfacet-math.md has sources.
// Geometric normal +Z; wo/wi away; explicit current ni/target nt. No Ns correction.
// r0 MUST retain native old delta/RNG path. alpha=r*r; no roughness/IOR clamps.
// Rough r[.02,1], IOR[1,4]; distinct rough interface contrast abs(ni-nt)/max>=.05.
// Exact matched IOR is delta T1; never snap nearby indices to matched.
// uniforms=(normal_u,normal_v,branch_u) independent OPEN(0,1), no retries.
// supported=false requires fatal rejection, not a null or resampling.
// supported=true && !valid is model-zero macro-hemisphere NULL.
// f/pdf are solid-angle quantities, except delta uses discrete probability.
// Radiance transmission weight includes (ni/nt)^2 ONCE; no multiscatter repair.
// VNDF/optics/eval use binary64. Final trace vec3 quantization is separately tested.
// ABI2 adds the world-space single-quantization sampling contract.
layout(constant_id=90) const uint PR_DIELECTRIC_MICROFACET_ABI=2u;
const double DMF_PI=3.1415926535897932384626433832795lf;
const uint DMF_NULL=0u,DMF_REFLECTION=1u,DMF_TRANSMISSION=2u;
struct DmfEval {float f,pdf;uint event;bool supported;};
struct DmfSample {vec3 wi;float f,pdf,weight;uint event;bool delta,valid,supported;};
struct DmfDoubleEval {double f,pdf;uint event;bool supported;};
bool dmfFinite(double x){return !isnan(x)&&!isinf(x);}
bool dmfVector(dvec3 x){return !any(isnan(x))&&!any(isinf(x));}
bool dmfInput(vec3 x){
    uvec3 b=floatBitsToUint(x)&uvec3(0x7fffffffu),e=b&uvec3(0x7f800000u),m=b&uvec3(0x007fffffu);
    return !any(equal(e,uvec3(0x7f800000u)))&&!any(bvec3(e.x==0u&&m.x!=0u,e.y==0u&&m.y!=0u,e.z==0u&&m.z!=0u));
}
bool dmfUnit(vec3 x){return dmfInput(x)&&abs(length(dvec3(x))-1.0lf)<=1e-6lf;}
bool dmfParameters(float r,float ni,float nt){
    if(!dmfFinite(double(r))||!dmfFinite(double(ni))||!dmfFinite(double(nt))||ni<1.0||nt<1.0)return false;
    if(r==0.0)return true;
    if(r<.02||r>1.0||ni>4.0||nt>4.0)return false;
    return ni==nt||abs(double(ni)-double(nt))/max(double(ni),double(nt))>=.05lf;
}
DmfSample dmfEmpty(bool supported){return DmfSample(vec3(0.0),0.0,0.0,0.0,DMF_NULL,false,false,supported);}
double dmfRoot(dvec3 w,double a){return length(dvec2(abs(w.z),a*length(w.xy)));}
double dmfD(dvec3 m,double a){
    double denominator=dot(m.xy,m.xy)+(a*m.z)*(a*m.z);
    return a*a/(DMF_PI*denominator*denominator);
}
double dmfFresnel(double ci,double ni,double nt,out double ct){
    if(ni==nt){ct=ci;return 0.0lf;}
    double sinI=sqrt(max(0.0lf,(1.0lf-ci)*(1.0lf+ci))),sinT=(ni/nt)*sinI;
    if(sinT>=1.0lf){ct=0.0lf;return 1.0lf;}
    ct=sqrt(max(0.0lf,(1.0lf-sinT)*(1.0lf+sinT)));
    double scale=max(ni,nt),i=ni/scale,t=nt/scale;
    double rs=(i*ci-t*ct)/(i*ci+t*ct),rp=(t*ci-i*ct)/(t*ci+i*ct);
    return .5lf*(rs*rs+rp*rp);
}
// GLSL double precision has no portable sin/cos overload. u is already OPEN(0,1).
// Reduce by an exactly representable quarter turn to x in [-pi/4,pi/4].
// Degree17/16 Taylor remainders there are <3e-18 (roundoff remains binary64).
dvec2 dmfDiskSincos(double u){
    int quarter=int(floor(4.0lf*u+.5lf));
    double x=(u-.25lf*double(quarter))*(2.0lf*DMF_PI),z=x*x;
    double s=1.0lf/355687428096000.0lf;
    s=-1.0lf/1307674368000.0lf+z*s;s=1.0lf/6227020800.0lf+z*s;
    s=-1.0lf/39916800.0lf+z*s;s=1.0lf/362880.0lf+z*s;
    s=-1.0lf/5040.0lf+z*s;s=1.0lf/120.0lf+z*s;s=-1.0lf/6.0lf+z*s;s=x*(1.0lf+z*s);
    double c=1.0lf/20922789888000.0lf;
    c=-1.0lf/87178291200.0lf+z*c;c=1.0lf/479001600.0lf+z*c;
    c=-1.0lf/3628800.0lf+z*c;c=1.0lf/40320.0lf+z*c;
    c=-1.0lf/720.0lf+z*c;c=1.0lf/24.0lf+z*c;c=-.5lf+z*c;c=1.0lf+z*c;
    int q=quarter&3;
    return q==0?dvec2(c,s):(q==1?dvec2(-s,c):(q==2?dvec2(-c,-s):dvec2(s,-c)));
}
bool dmfVisibleNormal(dvec3 wo,double alpha,dvec2 u,out dvec3 m){
    dvec3 view=normalize(dvec3(alpha*wo.xy,wo.z));double xy=length(view.xy);
    dvec3 t1=xy>0.0lf?dvec3(-view.y/xy,view.x/xy,0.0lf):dvec3(1.0lf,0.0lf,0.0lf),t2=cross(view,t1);
    double radius=sqrt(u.x);
    dvec2 disk=radius*dmfDiskSincos(u.y);double fraction=.5lf*(1.0lf+view.z);
    disk.y=(1.0lf-fraction)*sqrt(max(0.0lf,1.0lf-disk.x*disk.x))+fraction*disk.y;
    double z=sqrt(max(0.0lf,1.0lf-dot(disk,disk)));
    dvec3 hemisphere=disk.x*t1+disk.y*t2+z*view,stretched=dvec3(alpha*hemisphere.xy,hemisphere.z);
    if(!dmfVector(stretched)||length(stretched)==0.0lf){m=dvec3(0.0lf);return false;}
    m=normalize(stretched);return dmfVector(m)&&m.z>0.0lf&&dot(wo,m)>0.0lf;
}
DmfDoubleEval dmfEvalCore(dvec3 wo,dvec3 wi,double r,double ni,double nt,bool radiance){
    DmfDoubleEval result=DmfDoubleEval(0.0lf,0.0lf,DMF_NULL,true);
    if(r==0.0lf||ni==nt||wo.z==0.0lf||wi.z==0.0lf)return result;
    bool reflection=wi.z>0.0lf;double q=reflection?1.0lf:nt/ni;
    dvec3 h=wo+q*wi;double hLength=length(h);if(hLength==0.0lf)return result;
    dvec3 m=h/hLength;if(m.z<0.0lf)m=-m;
    double om=dot(wo,m),im=dot(wi,m);
    if(m.z<=0.0lf||om<=0.0lf||(reflection?im<=0.0lf:im>=0.0lf))return result;
    double alpha=r*r,D=dmfD(m,alpha),ct,F=dmfFresnel(clamp(om,0.0lf,1.0lf),ni,nt,ct);
    double co=wo.z,ci=abs(wi.z),so=dmfRoot(wo,alpha),si=dmfRoot(wi,alpha),geometry=ci*so+co*si;
    if(geometry<=0.0lf||!dmfFinite(geometry)){result.supported=false;return result;}
    if(reflection){
        result.f=F*D/(2.0lf*geometry);result.pdf=F*D/(2.0lf*(co+so));result.event=DMF_REFLECTION;
    }else{
        double jacobian=abs(im)*(q/hLength)*(q/hLength),pm=2.0lf*D*om/(co+so);
        result.pdf=(1.0lf-F)*pm*jacobian;
        result.f=(1.0lf-F)*2.0lf*D*abs(om*im)*(radiance?1.0lf:q*q)/(geometry*hLength*hLength);
        result.event=DMF_TRANSMISSION;
    }
    result.supported=dmfFinite(result.f)&&dmfFinite(result.pdf)&&result.f>=0.0lf&&result.pdf>=0.0lf;
    return result;
}
DmfEval dmfEval(vec3 wo,vec3 wi,float r,float ni,float nt,bool radiance){
    if(!dmfParameters(r,ni,nt)||!dmfUnit(wo)||!dmfUnit(wi)||wo.z<0.0)return DmfEval(0.0,0.0,DMF_NULL,false);
    DmfDoubleEval e=dmfEvalCore(normalize(dvec3(wo)),normalize(dvec3(wi)),double(r),double(ni),double(nt),radiance);
    float f=float(e.f),pdf=float(e.pdf);
    bool representable=dmfFinite(double(f))&&dmfFinite(double(pdf))&&(e.f==0.0lf||f>0.0)&&(e.pdf==0.0lf||pdf>0.0);
    return DmfEval(f,pdf,e.event,e.supported&&representable);
}
DmfSample dmfSample(vec3 wo,float r,float ni,float nt,vec3 uniforms,bool radiance){
    DmfSample result=dmfEmpty(false);
    if(!dmfParameters(r,ni,nt)||!dmfUnit(wo)||wo.z<0.0||!dmfInput(uniforms)||
       any(lessThanEqual(uniforms,vec3(0.0)))||any(greaterThanEqual(uniforms,vec3(1.0))))return result;
    result.supported=true;if(wo.z==0.0)return result;
    dvec3 outgoing=normalize(dvec3(wo)),m=dvec3(0.0lf,0.0lf,1.0lf);
    double a=double(r)*double(r),i=double(ni),t=double(nt);
    bool delta=r==0.0||ni==nt;
    if(!delta&&!dmfVisibleNormal(outgoing,a,dvec2(uniforms.xy),m)){result.supported=false;return result;}
    double om=clamp(dot(outgoing,m),0.0lf,1.0lf),ct,F=dmfFresnel(om,i,t,ct),probability;
    bool reflection=double(uniforms.z)<F;dvec3 incoming;
    if(reflection){incoming=normalize(2.0lf*om*m-outgoing);probability=F;result.event=DMF_REFLECTION;}
    else{incoming=i==t?-outgoing:normalize(-(i/t)*outgoing+((i/t)*om-ct)*m);probability=1.0lf-F;result.event=DMF_TRANSMISSION;}
    if(!dmfVector(incoming)){result.supported=false;return result;}
    if(reflection?incoming.z<=0.0lf:incoming.z>=0.0lf){result.event=DMF_NULL;return result;}
    // Quantize ONCE for trace; do not claim a latent direction's density as the
    // PDF of another returned direction. This does not eliminate trace quantization.
    result.wi=vec3(incoming);
    if(!dmfUnit(result.wi)||(reflection?result.wi.z<=0.0:result.wi.z>=0.0)){result.supported=false;return result;}
    dvec3 actual=normalize(dvec3(result.wi));double value,pdf,weight;
    if(delta){
        result.delta=true;pdf=probability;weight=!reflection&&radiance?(i/t)*(i/t):1.0lf;
        value=probability*weight/abs(actual.z);
    }else{
        DmfDoubleEval e=dmfEvalCore(outgoing,actual,double(r),i,t,radiance);
        if(!e.supported||e.pdf<=0.0lf){result.supported=false;return result;}
        value=e.f;pdf=e.pdf;weight=e.f*abs(actual.z)/e.pdf;
    }
    result.f=float(value);result.pdf=float(pdf);result.weight=float(weight);
    result.supported=dmfFinite(double(result.f))&&dmfFinite(double(result.pdf))&&dmfFinite(double(result.weight))&&
        (value==0.0lf||result.f>0.0)&&result.pdf>0.0;
    result.valid=result.supported;return result;
}

// Native transport must use this WORLD interface, rather than transforming a
// local vec3 sample and thereby quantizing a second direction after its PDF.
// Inputs are original FP32 ray/Ng, incident points toward the interface, and
// Ng is already oriented toward the current medium. No stack/side inference.
dmat3 dmfWorldFrame(dvec3 N){
    double signZ=N.z<0.0lf?-1.0lf:1.0lf,a=-1.0lf/(signZ+N.z),b=N.x*N.y*a;
    return dmat3(dvec3(1.0lf+signZ*N.x*N.x*a,signZ*b,-signZ*N.x),
                 dvec3(b,signZ+N.y*N.y*a,-N.y),N);
}
dvec3 dmfWorldOutgoing(vec3 incident,vec3 orientedNg,dmat3 frame){
    // Test the ORIGINAL FP32 inputs before normalization/frame projection.
    // Each F32 significand product has <=48 bits and is exact in binary64;
    // accepted non-subnormal F32 ranges cannot underflow the products/difference.
    // Hence zero cross + opposite sign is an algebraic identity, not an angle
    // epsilon. It includes exactly scaled antiparallel vectors. A generic Duff
    // projection can leave ~1e-16 XY at this VNDF coordinate-system pole.
    dvec3 d=dvec3(incident),n=dvec3(orientedNg);
    precise dvec3 c=dvec3(d.y*n.z-d.z*n.y,d.z*n.x-d.x*n.z,d.x*n.y-d.y*n.x);
    if(all(equal(c,dvec3(0.0lf)))&&dot(d,n)<0.0lf)return dvec3(0.0lf,0.0lf,1.0lf);
    return normalize(transpose(frame)*(-normalize(d)));
}
DmfEval dmfEvalWorld(vec3 incident,vec3 orientedNg,vec3 scattered,float r,float ni,float nt,bool radiance){
    if(!dmfParameters(r,ni,nt)||!dmfUnit(incident)||!dmfUnit(orientedNg)||!dmfUnit(scattered))
        return DmfEval(0.0,0.0,DMF_NULL,false);
    dmat3 frame=dmfWorldFrame(normalize(dvec3(orientedNg)));
    dvec3 wo=dmfWorldOutgoing(incident,orientedNg,frame);
    dvec3 wi=normalize(transpose(frame)*normalize(dvec3(scattered)));
    if(wo.z<0.0lf)return DmfEval(0.0,0.0,DMF_NULL,false);
    DmfDoubleEval e=dmfEvalCore(wo,wi,double(r),double(ni),double(nt),radiance);
    float f=float(e.f),pdf=float(e.pdf);
    bool representable=dmfFinite(double(f))&&dmfFinite(double(pdf))&&(e.f==0.0lf||f>0.0)&&(e.pdf==0.0lf||pdf>0.0);
    return DmfEval(f,pdf,e.event,e.supported&&representable);
}
DmfSample dmfSampleWorld(vec3 incident,vec3 orientedNg,float r,float ni,float nt,vec3 uniforms,bool radiance){
    DmfSample result=dmfEmpty(false);
    if(!dmfParameters(r,ni,nt)||!dmfUnit(incident)||!dmfUnit(orientedNg)||!dmfInput(uniforms)||
       any(lessThanEqual(uniforms,vec3(0.0)))||any(greaterThanEqual(uniforms,vec3(1.0))))return result;
    dmat3 frame=dmfWorldFrame(normalize(dvec3(orientedNg)));
    dvec3 outgoing=dmfWorldOutgoing(incident,orientedNg,frame);
    if(outgoing.z<0.0lf)return result;
    result.supported=true;if(outgoing.z==0.0lf)return result;
    dvec3 m=dvec3(0.0lf,0.0lf,1.0lf);double i=double(ni),t=double(nt);
    bool delta=r==0.0||ni==nt;
    if(!delta&&!dmfVisibleNormal(outgoing,double(r)*double(r),dvec2(uniforms.xy),m)){result.supported=false;return result;}
    double om=clamp(dot(outgoing,m),0.0lf,1.0lf),ct,F=dmfFresnel(om,i,t,ct),probability;
    bool reflection=double(uniforms.z)<F;dvec3 incoming;
    if(reflection){incoming=normalize(2.0lf*om*m-outgoing);probability=F;result.event=DMF_REFLECTION;}
    else{incoming=i==t?-outgoing:normalize(-(i/t)*outgoing+((i/t)*om-ct)*m);probability=1.0lf-F;result.event=DMF_TRANSMISSION;}
    if(!dmfVector(incoming)){result.supported=false;return result;}
    // This is the continuous model's null mass, before trace quantization.
    if(reflection?incoming.z<=0.0lf:incoming.z>=0.0lf){result.event=DMF_NULL;return result;}
    // EXACT matched-IOR T keeps the original ray for the precision global cursor.
    // All other directions are cast only once, directly into WORLD vec3.
    result.wi=!reflection&&ni==nt?incident:vec3(normalize(frame*incoming));
    if(!dmfUnit(result.wi)){result.supported=false;return result;}
    dvec3 actual=normalize(transpose(frame)*normalize(dvec3(result.wi)));
    if(reflection?actual.z<=0.0lf:actual.z>=0.0lf){result.supported=false;return result;}
    double value,pdf,weight;
    if(delta){
        result.delta=true;pdf=probability;weight=!reflection&&radiance?(i/t)*(i/t):1.0lf;
        value=probability*weight/abs(actual.z);
    }else{
        DmfDoubleEval e=dmfEvalCore(outgoing,actual,double(r),i,t,radiance);
        if(!e.supported||e.pdf<=0.0lf){result.supported=false;return result;}
        value=e.f;pdf=e.pdf;weight=e.f*abs(actual.z)/e.pdf;
    }
    result.f=float(value);result.pdf=float(pdf);result.weight=float(weight);
    result.supported=dmfFinite(double(result.f))&&dmfFinite(double(result.pdf))&&dmfFinite(double(result.weight))&&
        (value==0.0lf||result.f>0.0)&&result.pdf>0.0;
    result.valid=result.supported;return result;
}

// Continuous PRECAST map for same-uniform ray differentials. This function
// does not trace, update media, choose random numbers, quantize wi, or evaluate
// the density of a final trace ray. The production dmfSampleWorld above remains
// unchanged. A valid latent sample need NOT have a representable FP32 trace.
struct DmfLatentSample {dvec3 wiWorld,mWorld;uint event;bool delta,valid,supported;};
DmfLatentSample dmfSampleWorldLatent(dmat3 frame,dvec3 wo,double r,double ni,double nt,dvec3 uniforms,bool radiance){
    DmfLatentSample result=DmfLatentSample(dvec3(0.0lf),dvec3(0.0lf),DMF_NULL,false,false,false);
    if(!dmfVector(wo)||abs(length(wo)-1.0lf)>1e-6lf||wo.z<0.0lf||
       !dmfVector(frame[0])||!dmfVector(frame[1])||!dmfVector(frame[2]))return result;
    if(abs(length(frame[0])-1.0lf)>1e-6lf||abs(length(frame[1])-1.0lf)>1e-6lf||abs(length(frame[2])-1.0lf)>1e-6lf||
       abs(dot(frame[0],frame[1]))>1e-6lf||abs(dot(frame[0],frame[2]))>1e-6lf||abs(dot(frame[1],frame[2]))>1e-6lf||
       dot(cross(frame[0],frame[1]),frame[2])<=0.0lf)return result;
    // Only frame/wo are continuously perturbed. Fixed optical parameters and
    // uniforms must be exact promotions of the native FP32 input, not rounded
    // silently by this helper. The original host N1 domain remains separate.
    if(!dmfFinite(r)||!dmfFinite(ni)||!dmfFinite(nt)||!dmfVector(uniforms)||
       double(float(r))!=r||double(float(ni))!=ni||double(float(nt))!=nt||
       any(notEqual(dvec3(vec3(uniforms)),uniforms))||
       !dmfParameters(float(r),float(ni),float(nt))||!dmfInput(vec3(uniforms))||
       any(lessThanEqual(uniforms,dvec3(0.0lf)))||any(greaterThanEqual(uniforms,dvec3(1.0lf))))return result;
    result.supported=true;if(wo.z==0.0lf)return result;
    dvec3 m=dvec3(0.0lf,0.0lf,1.0lf);result.delta=r==0.0lf||ni==nt;
    if(!result.delta&&!dmfVisibleNormal(wo,r*r,uniforms.xy,m)){result.supported=false;return result;}
    double om=clamp(dot(wo,m),0.0lf,1.0lf),ct,F=dmfFresnel(om,ni,nt,ct);dvec3 wi;
    bool reflected=uniforms.z<F;result.event=reflected?DMF_REFLECTION:DMF_TRANSMISSION;
    if(reflected)wi=normalize(2.0lf*om*m-wo);
    else wi=ni==nt?-wo:normalize(-(ni/nt)*wo+((ni/nt)*om-ct)*m);
    if(!dmfVector(wi)){result.supported=false;return result;}
    result.mWorld=normalize(frame*m);
    if(!dmfVector(result.mWorld)){result.supported=false;return result;}
    if(reflected?wi.z<=0.0lf:wi.z>=0.0lf){result.event=DMF_NULL;return result;}
    result.wiWorld=normalize(frame*wi);
    result.supported=dmfVector(result.wiWorld);result.valid=result.supported;
    // radiance deliberately does not affect the sampling map. Its eta-squared
    // weighting belongs to the final-ray f/pdf path, never a direction derivative.
    return result;
}
