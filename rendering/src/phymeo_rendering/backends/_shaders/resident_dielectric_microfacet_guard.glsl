// Private JVP guard-only factorization. Public dmfSampleWorldLatent remains
// untouched. Every primal map operation below is copied byte-for-byte from its
// original post-validation body. Fixed checks run lazily once at the first
// actual endpoint, while each endpoint retains its own wo checks.
bool dmfLatentGuardFixedInputs(dmat3 frame,double r,double ni,double nt,dvec3 uniforms){
    if(!dmfVector(frame[0])||!dmfVector(frame[1])||!dmfVector(frame[2]))return false;
    if(abs(length(frame[0])-1.0lf)>1e-6lf||abs(length(frame[1])-1.0lf)>1e-6lf||abs(length(frame[2])-1.0lf)>1e-6lf||
       abs(dot(frame[0],frame[1]))>1e-6lf||abs(dot(frame[0],frame[2]))>1e-6lf||abs(dot(frame[1],frame[2]))>1e-6lf||
       dot(cross(frame[0],frame[1]),frame[2])<=0.0lf)return false;
    if(!dmfFinite(r)||!dmfFinite(ni)||!dmfFinite(nt)||!dmfVector(uniforms)||
       double(float(r))!=r||double(float(ni))!=ni||double(float(nt))!=nt||
       any(notEqual(dvec3(vec3(uniforms)),uniforms))||
       !dmfParameters(float(r),float(ni),float(nt))||!dmfInput(vec3(uniforms))||
       any(lessThanEqual(uniforms,dvec3(0.0lf)))||any(greaterThanEqual(uniforms,dvec3(1.0lf))))return false;
    return true;
}

DmfLatentSample dmfLatentGuardSample(dmat3 frame,dvec3 wo,double r,double ni,double nt,dvec3 uniforms,bool radiance,bool fixedValid){
    DmfLatentSample result=DmfLatentSample(dvec3(0.0lf),dvec3(0.0lf),DMF_NULL,false,false,false);
    if(!dmfVector(wo)||abs(length(wo)-1.0lf)>1e-6lf||wo.z<0.0lf||!fixedValid)return result;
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
