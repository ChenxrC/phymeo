// Explicit semantic mip-atlas ABI. Hardware mip0 only: logical levels own
// independent repeat guards and original NPOT sizes. FP32 linear channels.
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
#ifdef PR_RESIDENT_FIELD_STRATIFIED
layout(constant_id=89) const uint PR_TEXTURE_FOOTPRINT_ABI=3u;
#define PR_EXPECTED_TEXTURE_FOOTPRINT_ABI 3u
#else
layout(constant_id=89) const uint PR_TEXTURE_FOOTPRINT_ABI=2u;
#define PR_EXPECTED_TEXTURE_FOOTPRINT_ABI 2u
#endif
#include "resident_field_filtering.glsl"
#else
layout(constant_id=89) const uint PR_TEXTURE_FOOTPRINT_ABI=1u;
#define PR_EXPECTED_TEXTURE_FOOTPRINT_ABI 1u
#endif
float fpNormalVariance=0.0;
mat2 fpMappedFootprint;
#ifdef PR_RASTER_FOOTPRINT
void fpConservative() { } // No dielectric counter buffer in the raster pass.
#else
struct FpRay { vec3 ox,oy,dx,dy; bool valid; };
FpRay fpRay;
#ifdef PR_RESIDENT_FOOTPRINT_FULL
bool fpWholePeriod=false;
#endif
vec3 fpPx=vec3(0.0),fpPy=vec3(0.0);
bool fpSurfaceValid=false;
bool fpFinite(vec3 x){return !any(isnan(x))&&!any(isinf(x));}
void fpConservative(){dielectricCount(33u,1u);}
FpRay fpCamera(vec3 D){
#ifdef PR_RESIDENT_FOOTPRINT_FULL
    fpWholePeriod=false;
#endif
    float cell=inversesqrt(float(dielectric.control.w&255u));
    mat3 camera=transpose(mat3(u.view));
    float z=abs((mat3(u.view)*D).z);
    return FpRay(vec3(0.0),vec3(0.0),
        (camera[0]-D*dot(D,camera[0]))*(cell*z/u.intrinsics.x),
        -(camera[1]-D*dot(D,camera[1]))*(cell*z/u.intrinsics.y),true);
}
uvec3 fpVertices(DielectricIntersection hit){
    Mesh mesh=assets.meshes[scene.instances[hit.slot].binding.x];uint first=mesh.range.z+3u*hit.primitive;
    return mesh.range.x+uvec3(topology.indices[first],topology.indices[first+1u],topology.indices[first+2u]);
}
void fpAtHit(DielectricIntersection hit,vec3 D){
    fpSurfaceValid=fpRay.valid;
#ifdef PR_RESIDENT_FOOTPRINT_FULL
    if(!fpSurfaceValid){fpPx=vec3(0.0);fpPy=vec3(0.0);return;}
#endif
    float denominator=dot(D,hit.face);
    if(denominator==0.0){fpSurfaceValid=false;fpConservative();return;}
    vec3 x=fpRay.ox+hit.distance*fpRay.dx,y=fpRay.oy+hit.distance*fpRay.dy;
    fpPx=x-D*(dot(x,hit.face)/denominator);fpPy=y-D*(dot(y,hit.face)/denominator);
    if(!fpFinite(fpPx)||!fpFinite(fpPy)){fpSurfaceValid=false;fpConservative();}
}
vec2 fpBaryDerivative(DielectricIntersection hit,vec3 dp){
    uvec3 vi=fpVertices(hit);mat3 world=mat3(motion.transforms[hit.slot].world);
    vec3 p=geometry.vertices[vi.x].position.xyz;
    vec3 a=world*(geometry.vertices[vi.y].position.xyz-p),b=world*(geometry.vertices[vi.z].position.xyz-p);
    float scale=max(max(abs(a.x),max(abs(a.y),abs(a.z))),max(abs(b.x),max(abs(b.y),abs(b.z))));
    if(!(scale>0.0)){fpSurfaceValid=false;return vec2(0.0);}
    a/=scale;b/=scale;dp/=scale;
    float aa=dot(a,a),ab=dot(a,b),bb=dot(b,b),det=aa*bb-ab*ab;
    if(!(det>0.0)){fpSurfaceValid=false;return vec2(0.0);}
    float ap=dot(a,dp),bp=dot(b,dp);
    vec2 value=vec2(bb*ap-ab*bp,aa*bp-ab*ap)/det;
    if(any(isnan(value))||any(isinf(value))){fpSurfaceValid=false;return vec2(0.0);}
    return value;
}
#endif
uint fpWord(uint address,bool normals){
#ifdef PR_RESIDENT_NORMAL_MAPS
    if(normals)return normalData.words[address];
#endif
    return textureData.words[address];
}
vec2 fpUV(uint index,bool normals){uint address=fpWord(3u,normals)+2u*index;return uintBitsToFloat(uvec2(fpWord(address,normals),fpWord(address+1u,normals)));}
#ifndef PR_RASTER_FOOTPRINT
mat2 fpUVFootprint(DielectricIntersection hit,bool normals){
    uvec3 vi=fpVertices(hit);vec2 a=fpUV(vi.x,normals),e1=fpUV(vi.y,normals)-a,e2=fpUV(vi.z,normals)-a;
    vec2 x=fpBaryDerivative(hit,fpPx),y=fpBaryDerivative(hit,fpPy);
    if(!fpSurfaceValid)return mat2(vec2(1e20,0.0),vec2(0.0,1e20));
    return mat2(x.x*e1+x.y*e2,y.x*e1+y.y*e2);
}
#endif
vec4 fpLevel(uint slot,uint level,vec2 uv,bool normals){
    uint count=fpWord(0u,normals),instances=fpWord(1u,normals);
    uint descriptor=4u+instances+2u*count+2u*slot;
    uint first=fpWord(descriptor,normals),levels=fpWord(descriptor+1u,normals)&65535u;
    uint address=4u+instances+4u*count+4u*(first+min(level,levels-1u));
    vec2 position=vec2(fpWord(address,normals),fpWord(address+1u,normals));
    vec2 size=vec2(fpWord(address+2u,normals),fpWord(address+3u,normals));
#ifdef PR_RESIDENT_NORMAL_MAPS
    if(normals){vec2 coordinate=(fract(uv)*size+position)/vec2(textureSize(normalMaps,0).xy);return textureLod(normalMaps,vec3(coordinate,float(slot)),0.0);}
#endif
    vec2 coordinate=(fract(uv)*size+position)/vec2(textureSize(baseColorTextures,0).xy);
    return textureLod(baseColorTextures,vec3(coordinate,float(slot)),0.0);
}
vec4 fpSample(uint slot,vec2 uv,mat2 gradients,bool normals){
#ifdef PR_RASTER_FOOTPRINT
    if(PR_TEXTURE_FOOTPRINT_ABI!=PR_EXPECTED_TEXTURE_FOOTPRINT_ABI) return vec4(0.0);
#else
    if(PR_TEXTURE_FOOTPRINT_ABI!=PR_EXPECTED_TEXTURE_FOOTPRINT_ABI){dielectricFail(8u);return vec4(0.0);}
#endif
    uint count=fpWord(0u,normals),instances=fpWord(1u,normals);
    uint dimensions=4u+instances+2u*slot,descriptor=4u+instances+2u*count+2u*slot;
    uint levels=fpWord(descriptor+1u,normals)&65535u,limit=fpWord(fpWord(3u,normals)-2u,normals);
    vec2 size=vec2(fpWord(dimensions,normals),fpWord(dimensions+1u,normals));
    vec2 x=gradients[0]*size,y=gradients[1]*size;
    float scale=max(max(abs(x.x),abs(x.y)),max(abs(y.x),abs(y.y)));
    if(isnan(scale)||isinf(scale)||scale>=1e19){fpConservative();return fpLevel(slot,levels-1u,uv,normals);}
    if(scale==0.0)return fpLevel(slot,0u,uv,normals);
    x/=scale;y/=scale;float a=x.x*x.x+y.x*y.x,b=x.x*x.y+y.x*y.y,c=x.y*x.y+y.y*y.y;
    float trace=a+c,gap=length(vec2(a-c,2.0*b)),lambda=max(0.0,.5*(trace+gap));
    float major=sqrt(lambda)*scale,minor=abs(x.x*y.y-x.y*y.x)*scale/max(sqrt(lambda),1e-30);
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
    if(major<=1.0)return fpLevel(slot,0u,uv,normals);
    uv-=gradients*fpCameraJitter; // restore original cell centre, avoid double-box kernel
#endif
    float footprint=max(1.0,max(minor,major/float(limit))),lod=clamp(log2(footprint),0.0,float(levels-1u));
    uint taps=uint(clamp(ceil(major/footprint),1.0,float(limit)));
    vec2 axis;
    if(b==0.0)axis=a>=c?vec2(1.0,0.0):vec2(0.0,1.0);
    else{vec2 eigen=vec2(lambda-c,b);float component=max(abs(eigen.x),abs(eigen.y));
        vec2 scaled=eigen/component;axis=scaled*inversesqrt(dot(scaled,scaled));}
    vec2 axisUV=axis*major/size;uint low=uint(floor(lod)),high=min(low+1u,levels-1u);
    vec4 sum=vec4(0.0);
    for(uint i=0u;i<16u;++i){if(i>=taps)break;vec2 position=uv+axisUV*((float(i)+.5)/float(taps)-.5);
        sum+=mix(fpLevel(slot,low,position,normals),fpLevel(slot,high,position,normals),fract(lod));}
    return sum/float(taps);
}
vec4 fpSampleNormal(uint slot,vec2 uv,mat2 gradients){
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
    // Actual unit bilinear L0 field. Joint BRDF integration owns unresolved variation.
    fpNormalVariance=0.0;return fpLevel(slot,0u,uv,true);
#else
    vec4 value=fpSample(slot,uv,gradients,true);float length2=dot(value.xyz,value.xyz);
    fpNormalVariance=max(0.0,value.w-length2)/max(length2,1e-4);return value;
#endif
}
#ifndef PR_RASTER_FOOTPRINT
void fpContinue(DielectricIntersection hit,vec3 incoming,vec3 normal,vec3 outgoing,float ni,float nt,bool reflected,bool curvedNormal){
    vec3 nx=vec3(0.0),ny=vec3(0.0);
    if(curvedNormal&&fpSurfaceValid){
        uvec3 vi=fpVertices(hit);vec3 n0,n1,n2;
        if(!dielectricNormalUnit(geometry.vertices[vi.x].normal.xyz,n0)||!dielectricNormalUnit(geometry.vertices[vi.y].normal.xyz,n1)||!dielectricNormalUnit(geometry.vertices[vi.z].normal.xyz,n2)){fpSurfaceValid=false;}
        else{
            vec2 bx=fpBaryDerivative(hit,fpPx),by=fpBaryDerivative(hit,fpPy);mat3 m=transpose(mat3(motion.transforms[hit.slot].local));
            vec3 raw=m*((1.0-hit.bary.x-hit.bary.y)*n0+hit.bary.x*n1+hit.bary.y*n2);
            float component=max(abs(raw.x),max(abs(raw.y),abs(raw.z)));
            if(!(component>0.0)||!fpFinite(raw))fpSurfaceValid=false;
            else{
                vec3 scaled=raw/component;float size=length(scaled);vec3 N=scaled/size;
                float side=dot(N,normal)<0.0?-1.0:1.0;
                vec3 rx=(m*(bx.x*(n1-n0)+bx.y*(n2-n0)))/component;
                vec3 ry=(m*(by.x*(n1-n0)+by.y*(n2-n0)))/component;
                nx=side*(rx-N*dot(N,rx))/size;ny=side*(ry-N*dot(N,ry))/size;
                if(!fpFinite(nx)||!fpFinite(ny))fpSurfaceValid=false;
            }
        }
    }
    float ci=-dot(incoming,normal),eta=ni/nt,ct2=1.0-eta*eta*max(0.0,1.0-ci*ci);
    vec3 results[2];vec3 ds[2]=vec3[2](fpRay.dx,fpRay.dy);vec3 ns[2]=vec3[2](nx,ny);
    if(!reflected&&ct2<=0.0)fpSurfaceValid=false;
    for(uint i=0u;i<2u;++i){float dci=-dot(ds[i],normal)-dot(incoming,ns[i]);vec3 delta;
        if(reflected)delta=ds[i]+2.0*dci*normal+2.0*ci*ns[i];
        else{float ct=sqrt(max(ct2,1e-30));delta=eta*ds[i]+(eta-eta*eta*ci/ct)*dci*normal+(eta*ci-ct)*ns[i];}
        results[i]=delta-outgoing*dot(outgoing,delta);if(!fpFinite(results[i]))fpSurfaceValid=false;}
    fpRay=FpRay(fpPx,fpPy,results[0],results[1],fpSurfaceValid);
}
#endif
