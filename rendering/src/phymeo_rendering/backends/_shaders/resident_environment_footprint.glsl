#ifdef PR_RESIDENT_PANORAMA_ENV
#include "resident_panorama_footprint.glsl"
#else
// Spatial pixel footprint is independent of the material GGX roughness cube.
layout(constant_id=91) const uint PR_FOOTPRINT_ABI=1u;
#define PR_EXPECTED_FOOTPRINT_ABI 1u
#ifdef PR_RESIDENT_GGX
layout(constant_id=92) const uint PR_ROUGH_DIFFERENTIAL_METHOD=2u;
#else
layout(constant_id=92) const uint PR_ROUGH_DIFFERENTIAL_METHOD=0u;
#endif
layout(set=0,binding=20) uniform samplerCube pixelEnvironmentCube;
layout(set=0,binding=21,std140) uniform PixelEnvironment {uvec4 config;} pixelEnvironmentData;
bool fpPixelEnvironmentEnabled(){return pixelEnvironmentData.config.z!=0u;}
void fpCubeFootprint(vec3 D,vec3 dx,vec3 dy,out vec2 x,out vec2 y){
    vec3 w=D.xzy,a=dx.xzy,b=dy.xzy;uint axis=0u;
    if(abs(w.y)>abs(w.x))axis=1u;if(abs(w.z)>abs(w[axis]))axis=2u;
    float ma=abs(w[axis]),side=w[axis]>=0.0?1.0:-1.0;
    vec2 numerator,ax,ay;
    if(axis==0u){numerator=vec2(-side*w.z,-w.y);ax=vec2(-side*a.z,-a.y);ay=vec2(-side*b.z,-b.y);}
    else if(axis==1u){numerator=vec2(w.x,side*w.z);ax=vec2(a.x,side*a.z);ay=vec2(b.x,side*b.z);}
    else{numerator=vec2(side*w.x,-w.y);ax=vec2(side*a.x,-a.y);ay=vec2(side*b.x,-b.y);}
    float scale=.5*float(pixelEnvironmentData.config.x)/ma;
    x=(ax-numerator*(side*a[axis]/ma))*scale;y=(ay-numerator*(side*b[axis]/ma))*scale;
}
float fpCubeMajor(vec3 D,vec3 dx,vec3 dy){
    vec2 x,y;fpCubeFootprint(D,dx,dy,x,y);
    float scale=max(max(abs(x.x),abs(x.y)),max(abs(y.x),abs(y.y)));
    if(isnan(scale)||isinf(scale))return 1e20;if(scale==0.0)return 0.0;
    x/=scale;y/=scale;float a=dot(x,x),b=dot(x,y),c=dot(y,y);
    return scale*sqrt(max(0.0,.5*(a+c+length(vec2(a-c,2.0*b)))));
}
bool fpEnvironmentNeedsNodes(vec3 D,vec3 N){
    if(!fpPixelEnvironmentEnabled())return false;
    if(!fpRay.valid)return true;
    return fpCubeMajor(reflect(D,N),reflect(fpRay.dx,N),reflect(fpRay.dy,N))>1.0;
}
vec3 fpPixelEnvironment(vec3 D){
    if(!fpPixelEnvironmentEnabled())return textureLod(environmentCube,D.xzy,0.0).rgb;
    uint levels=pixelEnvironmentData.config.y,limit=pixelEnvironmentData.config.w;
    dielectricCount(43u,1u);
    if(!fpRay.valid){
        dielectricCount(44u,1u);dielectricCount(45u,1u);
        atomicMax(dielectricStatus.words[46],floatBitsToUint(float(levels-1u)));
        return textureLod(pixelEnvironmentCube,D.xzy,float(levels-1u)).rgb;
    }
    vec2 x,y;fpCubeFootprint(D,fpRay.dx,fpRay.dy,x,y);
    float scale=max(max(abs(x.x),abs(x.y)),max(abs(y.x),abs(y.y)));
    if(isnan(scale)||isinf(scale)||scale>=1e19){
        fpConservative();dielectricCount(44u,1u);dielectricCount(45u,1u);
        atomicMax(dielectricStatus.words[46],floatBitsToUint(float(levels-1u)));
        return textureLod(pixelEnvironmentCube,D.xzy,float(levels-1u)).rgb;
    }
    if(scale==0.0){dielectricCount(44u,1u);return textureLod(pixelEnvironmentCube,D.xzy,0.0).rgb;}
    x/=scale;y/=scale;float a=x.x*x.x+y.x*y.x,b=x.x*x.y+y.x*y.y,c=x.y*x.y+y.y*y.y;
    float lambda=max(0.0,.5*(a+c+length(vec2(a-c,2.0*b)))),root=sqrt(lambda);
    float major=root*scale,minor=abs(x.x*y.y-x.y*y.x)*scale/max(root,1e-30);
    if(major<=1.0){dielectricCount(44u,1u);return textureLod(pixelEnvironmentCube,D.xzy,0.0).rgb;}
    float footprint=max(1.0,max(minor,major/float(limit))),lod=clamp(log2(footprint),0.0,float(levels-1u));
    uint taps=uint(clamp(ceil(major/footprint),1.0,float(limit)));
    vec2 axis;if(b==0.0)axis=a>=c?vec2(1.0,0.0):vec2(0.0,1.0);
    else{vec2 q=vec2(lambda-c,b);q/=max(abs(q.x),abs(q.y));axis=normalize(q);}
    // Right singular vector in the original stratum domain, not a second box.
    vec2 screenAxis=vec2(dot(x,axis),dot(y,axis))/max(root,1e-30);
    vec3 directionAxis=fpRay.dx*screenAxis.x+fpRay.dy*screenAxis.y;
    vec3 centre=D-fpRay.dx*fpCameraJitter.x-fpRay.dy*fpCameraJitter.y;
    vec3 result=vec3(0.0);
    [[dont_unroll]] for(uint i=0u;i<16u;++i){if(i>=taps)break;
        vec3 sampleD=centre+directionAxis*((float(i)+.5)/float(taps)-.5);
        result+=textureLod(pixelEnvironmentCube,sampleD.xzy,lod).rgb;
    }
    dielectricCount(44u,taps);atomicMax(dielectricStatus.words[46],floatBitsToUint(lod));
    return result/float(taps);
}

#endif
