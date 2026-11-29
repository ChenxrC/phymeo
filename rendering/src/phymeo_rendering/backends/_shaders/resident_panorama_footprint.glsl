// Original source-HDR spatial filtering. Material GGX convolution remains on
// its independent cube. The same original stratum kernel is recentered once.
layout(constant_id=91) const uint PR_FOOTPRINT_ABI=2u;
#define PR_EXPECTED_FOOTPRINT_ABI 2u
#ifdef PR_RESIDENT_GGX
layout(constant_id=92) const uint PR_ROUGH_DIFFERENTIAL_METHOD=2u;
#else
layout(constant_id=92) const uint PR_ROUGH_DIFFERENTIAL_METHOD=0u;
#endif
layout(set=0,binding=20) uniform sampler2D pixelEnvironmentPanorama;
layout(set=0,binding=21,std140) uniform PixelEnvironmentPanorama {
    uvec4 config; // original width,height,complete mip count,max anisotropy
    vec4 options; // original yaw radians,enabled,reserved0,reserved1
} pixelPanorama;
bool fpPixelEnvironmentEnabled(){return pixelPanorama.options.y!=0.0;}
vec2 fpPanoramaUV(vec3 D){
    float rho=length(D.xy);
    return vec2((atan(D.y,D.x)-pixelPanorama.options.x)*.15915494309189535+.5,
                atan(rho,D.z)*.3183098861837907);
}
bool fpPanoramaFootprint(vec3 D,vec3 dx,vec3 dy,out vec2 x,out vec2 y){
    // No differencing wrapped longitude: use the continuous local chart.
    // An original-cell XY box containing the pole is intentionally uncertain.
    // Preserve source bits before promotion. Unsupported subnormal/nonfinite
    // inputs cannot justify ruling out pole overlap; filter conservatively.
    if(!dcInput(D)||!dcInput(dx)||!dcInput(dy)||!dcInput(vec3(fpCameraJitter,0.0)))return false;
    // Under the already declared conditional binary64 arithmetic profile,
    // F32*F32 products are exact (48 significant bits, normal double range).
    // centre has two rounded sums and extent one. 32*eps64 times the input
    // absolute magnitude encloses those errors AND its own bound arithmetic;
    // this is a roundoff enclosure, not an angular/physical-cell epsilon.
    precise dvec2 bx=dvec2(dx.xy),by=dvec2(dy.xy),d=dvec2(D.xy);
    precise dvec2 px=bx*double(fpCameraJitter.x),py=by*double(fpCameraJitter.y);
    precise dvec2 centre=(d-px)-py;
    precise dvec2 extent=.5lf*(abs(bx)+abs(by));
    precise dvec2 magnitude=abs(d)+abs(px)+abs(py)+extent;
    precise dvec2 error=max(magnitude*7.1054273576010019e-15lf,dvec2(1.1830521861667747e-271lf));
    precise dvec2 upper=extent+error;
    if(all(lessThanEqual(abs(centre),upper)))return false;
    float scale=max(abs(D.x),max(abs(D.y),abs(D.z)));
    if(!(scale>0.0)||isnan(scale)||isinf(scale))return false;
    D/=scale;dx/=scale;dy/=scale;
    float rho2=dot(D.xy,D.xy),radius2=rho2+D.z*D.z;
    if(!(rho2>0.0)||!(radius2>0.0))return false;
    float rho=sqrt(rho2);
    x=vec2((D.x*dx.y-D.y*dx.x)*.15915494309189535/rho2,
           (D.z*dot(D.xy,dx.xy)/rho-rho*dx.z)*.3183098861837907/radius2)*vec2(pixelPanorama.config.xy);
    y=vec2((D.x*dy.y-D.y*dy.x)*.15915494309189535/rho2,
           (D.z*dot(D.xy,dy.xy)/rho-rho*dy.z)*.3183098861837907/radius2)*vec2(pixelPanorama.config.xy);
    return !any(isnan(x))&&!any(isinf(x))&&!any(isnan(y))&&!any(isinf(y));
}
bool fpEnvironmentNeedsNodes(vec3 D,vec3 N){
    if(!fpPixelEnvironmentEnabled())return false;
    if(!fpRay.valid)return true;
    vec2 x,y;if(!fpPanoramaFootprint(reflect(D,N),reflect(fpRay.dx,N),reflect(fpRay.dy,N),x,y))return true;
    float scale=max(max(abs(x.x),abs(x.y)),max(abs(y.x),abs(y.y)));
    if(isnan(scale)||isinf(scale)||scale>=1e19)return true;
    if(scale==0.0)return false;
    x/=scale;y/=scale;float a=dot(x,x),b=dot(x,y),c=dot(y,y);
    return scale*sqrt(max(0.0,.5*(a+c+length(vec2(a-c,2.0*b)))))>1.0;
}
vec3 fpPanoramaFallback(vec3 D){
    uint level=pixelPanorama.config.z-1u;
    dielectricCount(44u,1u);dielectricCount(45u,1u);
    atomicMax(dielectricStatus.words[46],floatBitsToUint(float(level)));
    // UV1x1 is a declared low-frequency approximation, not a spherical or
    // camera-pixel integral. In particular this is never a silent LOD0.
    return textureLod(pixelEnvironmentPanorama,vec2(.5),float(level)).rgb;
}
vec3 fpPixelEnvironment(vec3 D){
    if(!fpPixelEnvironmentEnabled())return textureLod(environmentCube,D.xzy,0.0).rgb;
    uint levels=pixelPanorama.config.z,limit=pixelPanorama.config.w;
    dielectricCount(43u,1u);
    if(!fpRay.valid)return fpPanoramaFallback(D);
    vec2 x,y;if(!fpPanoramaFootprint(D,fpRay.dx,fpRay.dy,x,y)){fpConservative();return fpPanoramaFallback(D);}
    float scale=max(max(abs(x.x),abs(x.y)),max(abs(y.x),abs(y.y)));
    if(isnan(scale)||isinf(scale)||scale>=1e19){fpConservative();return fpPanoramaFallback(D);}
    if(scale==0.0){dielectricCount(44u,1u);return textureLod(pixelEnvironmentPanorama,fpPanoramaUV(D),0.0).rgb;}
    x/=scale;y/=scale;float a=x.x*x.x+y.x*y.x,b=x.x*x.y+y.x*y.y,c=x.y*x.y+y.y*y.y;
    float lambda=max(0.0,.5*(a+c+length(vec2(a-c,2.0*b)))),root=sqrt(lambda);
    float major=root*scale,minor=abs(x.x*y.y-x.y*y.x)*scale/max(root,1e-30);
    if(major<=1.0){dielectricCount(44u,1u);return textureLod(pixelEnvironmentPanorama,fpPanoramaUV(D),0.0).rgb;}
    float footprint=max(1.0,max(minor,major/float(limit))),lod=clamp(log2(footprint),0.0,float(levels-1u));
    uint taps=uint(clamp(ceil(major/footprint),1.0,float(limit)));
    vec2 axis;if(b==0.0)axis=a>=c?vec2(1.0,0.0):vec2(0.0,1.0);
    else{vec2 q=vec2(lambda-c,b);q/=max(abs(q.x),abs(q.y));axis=normalize(q);}
    vec2 screenAxis=vec2(dot(x,axis),dot(y,axis))/max(root,1e-30);
    vec3 directionAxis=fpRay.dx*screenAxis.x+fpRay.dy*screenAxis.y;
    vec3 centre=D-fpRay.dx*fpCameraJitter.x-fpRay.dy*fpCameraJitter.y;
    vec3 result=vec3(0.0);
    [[dont_unroll]] for(uint i=0u;i<16u;++i){if(i>=taps)break;
        vec3 sampleD=centre+directionAxis*((float(i)+.5)/float(taps)-.5);
        result+=textureLod(pixelEnvironmentPanorama,fpPanoramaUV(sampleD),lod).rgb;
    }
    dielectricCount(44u,taps);atomicMax(dielectricStatus.words[46],floatBitsToUint(lod));
    return result/float(taps);
}
