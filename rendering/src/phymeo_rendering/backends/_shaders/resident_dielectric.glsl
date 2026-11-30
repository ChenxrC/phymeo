// Explicit smooth solid dielectric ABI. All distances are world metres.
// No display-space compositor: returns radiance to the native FP32 attachment.
#if defined(PR_RESIDENT_PANORAMA_ENV) && defined(PR_RESIDENT_GGX)
layout(constant_id=77) const uint PR_DIELECTRIC_ABI=10u;
#define PR_EXPECTED_DIELECTRIC_ABI 10u
#elif defined(PR_RESIDENT_PANORAMA_ENV)
layout(constant_id=77) const uint PR_DIELECTRIC_ABI=11u;
#define PR_EXPECTED_DIELECTRIC_ABI 11u
#elif defined(PR_RESIDENT_FOOTPRINT_FULL) && defined(PR_RESIDENT_GGX)
layout(constant_id=77) const uint PR_DIELECTRIC_ABI=8u;
#define PR_EXPECTED_DIELECTRIC_ABI 8u
#elif defined(PR_RESIDENT_FOOTPRINT_FULL)
layout(constant_id=77) const uint PR_DIELECTRIC_ABI=9u;
#define PR_EXPECTED_DIELECTRIC_ABI 9u
#elif defined(PR_RESIDENT_FOOTPRINT_FIELD)
layout(constant_id=77) const uint PR_DIELECTRIC_ABI=7u;
#define PR_EXPECTED_DIELECTRIC_ABI 7u
#elif defined(PR_RESIDENT_GGX)
layout(constant_id=77) const uint PR_DIELECTRIC_ABI=6u;
#define PR_EXPECTED_DIELECTRIC_ABI 6u
#elif defined(PR_RESIDENT_FOOTPRINT)
layout(constant_id=77) const uint PR_DIELECTRIC_ABI=5u;
#define PR_EXPECTED_DIELECTRIC_ABI 5u
#else
layout(constant_id=77) const uint PR_DIELECTRIC_ABI=4u;
#define PR_EXPECTED_DIELECTRIC_ABI 4u
#endif
layout(constant_id=78) const uint PR_DIELECTRIC_NORMAL_ABI=1u;
struct DielectricRecord { vec4 optical; vec4 attenuation; };
layout(set=0,binding=16,std430) readonly buffer Dielectrics {
    uvec4 limits; // ABI, slot count, maximum boundary events/path, paths/pixel
    uvec4 control; // camera depth, deterministic seed, shadow event bound, camera samples low8 / smooth bit8
    uvec4 initial[2]; // outer-to-inner instance slots; unused words UINT_MAX
    DielectricRecord records[];
} dielectric;
struct DielectricPrecisionHit { dvec2 interval; double value; uvec2 identity; };
layout(set=0,binding=17,std430) buffer DielectricStatus {
#ifdef PR_RESIDENT_FOOTPRINT_FULL
    uint words[48];
#else
    uint words[36];
#endif
 DielectricPrecisionHit shadowHits[1024]; } dielectricStatus;

// Private invocation-local word10 aggregation is explicitly scoped by the
// production entry point. Custom math/precision probe mains that do not begin
// this scope retain the original global counter behavior automatically.
uint dielectricLocalShadowQueries=0u;
bool dielectricLocalShadowQueriesActive=false;
void dielectricBeginShadowQueries() {
    dielectricLocalShadowQueries=0u;
    dielectricLocalShadowQueriesActive=true;
}
void dielectricCount(uint index,uint amount) {
    if(index==10u&&dielectricLocalShadowQueriesActive) {
        uint old=dielectricLocalShadowQueries;
        dielectricLocalShadowQueries+=amount;
        if(old>0xffffffffu-amount)atomicOr(dielectricStatus.words[0],32u);
        return;
    }
    // One bounded hardware atomic per event; no global CAS retry loop under
    // SIMT contention. Overflow CAN wrap the raw counter. Such attempted-draw
    // statistics are invalid: fatal32 makes the host reject publication and
    // poison the session before any Capture can expose the failed RGB result.
    uint old=atomicAdd(dielectricStatus.words[index],amount);
    if(old>0xffffffffu-amount)atomicOr(dielectricStatus.words[0],32u);
}
void dielectricFlushShadowQueries() {
    if(!dielectricLocalShadowQueriesActive)return;
    dielectricLocalShadowQueriesActive=false;
    uint amount=dielectricLocalShadowQueries;
    dielectricLocalShadowQueries=0u;
    if(amount==0u)return;
    uint old=atomicAdd(dielectricStatus.words[10],amount);
    if(old>0xffffffffu-amount)atomicOr(dielectricStatus.words[0],32u);
}
void dielectricFail(uint flag) { atomicOr(dielectricStatus.words[0],flag); }
bool dielectricEnabled(uint slot) { return dielectric.records[slot].optical.w==1.0; }
uint dielectricInitial(uint i) { return dielectric.initial[i/4u][i%4u]; }
vec3 dielectricAttenuation(uint slot,float distance) {
    vec4 a=dielectric.records[slot].attenuation;
    if(a.w==0.0 || distance<=0.0) return vec3(1.0);
    vec3 result;
    for(uint i=0u;i<3u;++i) result[i]=a[i]==0.0?0.0:a[i]==1.0?1.0:exp(log(a[i])*(distance/a.w));
    return result;
}
float dielectricIor(uint stack[8],uint depth) {
    return depth==0u?1.0:dielectric.records[stack[depth-1u]].optical.x;
}
bool dielectricSameIor(float a,float b) { return abs(a-b)<=1e-5*max(a,b); }
float dielectricFresnel(float ci,float ni,float nt,out float ct,out bool tir) {
    if(ni==nt){ct=ci;tir=false;return 0.0;}
    float eta=ni/nt,sinTransmitted=eta*sqrt(max(0.0,1.0-ci*ci));
    tir=sinTransmitted>=1.0;
    ct=sqrt(max(0.0,1.0-sinTransmitted*sinTransmitted));
    if(tir)return 1.0;
    float scale=max(ni,nt),i=ni/scale,t=nt/scale;
    float rs=(i*ci-t*ct)/(i*ci+t*ct);
    float rp=(t*ci-i*ct)/(t*ci+i*ct);
    return clamp(.5*(rs*rs+rp*rp),0.0,1.0);
}
// Speculative hardware traversal can omit a complete boundary while the
// next hit still passes slot-only nesting. This pure predicate is shared by
// recovery admission and the unchanged strict boundary error classification.
bool dielectricIorContinuous(bool entering,float ni,float nt,vec2 optical) {
    return entering?dielectricSameIor(ni,optical.y):
        (dielectricSameIor(ni,optical.x)&&dielectricSameIor(nt,optical.y));
}
bool dielectricBoundaryKnown(uint slot,vec3 face,bool entering,uint stack[8],uint depth,
                             out float ni,out float nt,out vec3 oriented) {
    oriented=entering?face:-face;
    ni=dielectricIor(stack,depth);
    DielectricRecord record=dielectric.records[slot];
    if(entering) {
        if(depth==8u){dielectricFail(2u);return false;}
        for(uint i=0u;i<depth;++i)if(stack[i]==slot){dielectricFail(1u);return false;}
        if(!dielectricIorContinuous(true,ni,record.optical.x,record.optical.xy)){dielectricFail(4u);return false;}
        nt=record.optical.x;
    } else {
        if(depth==0u||stack[depth-1u]!=slot){dielectricFail(1u);return false;}
        nt=depth==1u?1.0:dielectric.records[stack[depth-2u]].optical.x;
        if(!dielectricIorContinuous(false,ni,nt,record.optical.xy)) {
            dielectricFail(4u);return false;
        }
    }
    return true;
}
bool dielectricBoundary(uint slot,vec3 D,vec3 face,uint stack[8],uint depth,
                        out bool entering,out float ni,out float nt,out vec3 oriented){
    entering=dot(D,face)<0.0;
    return dielectricBoundaryKnown(slot,face,entering,stack,depth,ni,nt,oriented);
}
struct DielectricIntersection { uint slot,primitive; float distance; vec2 bary; vec3 P,face; };
// Q02: bounded shading-normal optics, not curved geometry or silhouette repair.
// The caller has already validated the Ng-defined boundary/medium transition.
bool dielectricNormalUnit(vec3 value,out vec3 result) {
    float scale=max(abs(value.x),max(abs(value.y),abs(value.z)));
    if(scale<=0.0||any(isnan(value))||any(isinf(value))) {result=vec3(0.0);return false;}
    result=normalize(value/scale);
    return !any(isnan(result))&&!any(isinf(result));
}
bool dielectricDirectionsForNormal(vec3 D,vec3 N,float ni,float nt,
                                  out vec3 R,out vec3 T,out float F,out bool tir) {
    float ci=clamp(-dot(D,N),0.0,1.0),ct;
    F=dielectricFresnel(ci,ni,nt,ct,tir);
    bool validR=dielectricNormalUnit(reflect(D,N),R),validT=true;
    T=vec3(0.0);
    if(!tir)validT=dielectricNormalUnit((ni/nt)*(D+ci*N)-ct*N,T);
    return validR&&validT&&!isnan(F)&&!isinf(F)&&F>=0.0&&F<=1.0;
}
bool dielectricInterpolatedNormal(DielectricIntersection hit,out vec3 Ns) {
    Instance instance=scene.instances[hit.slot];Mesh mesh=assets.meshes[instance.binding.x];
    uint first=mesh.range.z+3u*hit.primitive;
    uvec3 vi=mesh.range.x+uvec3(topology.indices[first],topology.indices[first+1u],topology.indices[first+2u]);
    vec3 n0,n1,n2;
    if(!dielectricNormalUnit(geometry.vertices[vi.x].normal.xyz,n0)||
       !dielectricNormalUnit(geometry.vertices[vi.y].normal.xyz,n1)||
       !dielectricNormalUnit(geometry.vertices[vi.z].normal.xyz,n2))return false;
    vec3 weights=vec3(1.0-hit.bary.x-hit.bary.y,hit.bary.x,hit.bary.y);
    if(any(isnan(weights))||any(isinf(weights))||any(lessThan(weights,vec3(-1e-5)))||
       any(greaterThan(weights,vec3(1.00001))))return false;
    mat3 normalMatrix=transpose(mat3(motion.transforms[hit.slot].local));
    vec3 world0,world1,world2;
    if(!dielectricNormalUnit(normalMatrix*n0,world0)||!dielectricNormalUnit(normalMatrix*n1,world1)||
       !dielectricNormalUnit(normalMatrix*n2,world2))return false;
    if(dot(world0,hit.face)<=0.0||dot(world1,hit.face)<=0.0||dot(world2,hit.face)<=0.0)return false;
    // Interpolate locally, then inverse-transpose once. Do not normalize each
    // transformed vertex before mixing under nonuniform scale.
    return dielectricNormalUnit(normalMatrix*(weights.x*n0+weights.y*n1+weights.z*n2),Ns);
}
bool dielectricOpticalDirectionsKnown(DielectricIntersection hit,vec3 incident,bool entering,float eta_i,float eta_t,
                                out vec3 oriented_Ns,out vec3 reflectedDir,out vec3 refractedDir,
                                out float fresnel,out bool tir) {
    vec3 Ng=entering?hit.face:-hit.face;
    oriented_Ns=Ng;
    if(!dielectricDirectionsForNormal(incident,Ng,eta_i,eta_t,reflectedDir,refractedDir,fresnel,tir)) {
        dielectricFail(8u);return false;
    }
    vec3 candidate;
    if(PR_DIELECTRIC_NORMAL_ABI!=1u||!dielectricInterpolatedNormal(hit,candidate)||
       dot(candidate,hit.face)<0.8660254)return false;
    candidate=entering?candidate:-candidate;
    if(-dot(incident,Ng)<=1e-4||-dot(incident,candidate)<=1e-4)return false;
    vec3 R,T;float F;bool totalInternal;
    if(!dielectricDirectionsForNormal(incident,candidate,eta_i,eta_t,R,T,F,totalInternal))return false;
    // Validate ALL possible outgoing branches before choosing one. A rejected
    // candidate retains Ng directions/Fresnel/TIR together, not a post-choice fix.
    if(dot(R,Ng)<=1e-5||(!totalInternal&&dot(T,Ng)>=-1e-5))return false;
    oriented_Ns=candidate;reflectedDir=R;refractedDir=T;fresnel=F;tir=totalInternal;
    return true;
}

bool dielectricOpticalDirections(DielectricIntersection hit,vec3 incident,float eta_i,float eta_t,
                                out vec3 oriented_Ns,out vec3 reflectedDir,out vec3 refractedDir,
                                out float fresnel,out bool tir){
    return dielectricOpticalDirectionsKnown(hit,incident,dot(incident,hit.face)<0.0,eta_i,eta_t,oriented_Ns,reflectedDir,refractedDir,fresnel,tir);
}

#include "resident_dielectric_candidates.glsl"
vec3 dspFace(uint slot,uint primitive);
#include "resident_dielectric_main_precision.glsl"
bool dielectricCandidateReject(uint slot,uint primitive,vec3 P,vec3 D){
    dielectricCount(16u,1u);
    Instance instance=scene.instances[slot];Mesh mesh=assets.meshes[instance.binding.x];
    uint first=mesh.range.z+3u*primitive;
    uvec3 vi=mesh.range.x+uvec3(topology.indices[first],topology.indices[first+1u],topology.indices[first+2u]);
    bool outside=dielectricCandidateOutside(P,D,motion.transforms[slot].world,geometry.vertices[vi.x].position.xyz,geometry.vertices[vi.y].position.xyz,geometry.vertices[vi.z].position.xyz);
    if(outside)dielectricCount(17u,1u);
    return outside;
}
bool dielectricClosestFiltered(vec3 P,vec3 D,float maximum,out DielectricIntersection hit,bool shadow,bool primary,uint previousSlot,uint previousPrimitive,vec3 previousP,vec3 previousFace,bool certify) {
    dielectricCount(shadow?10u:2u,1u);
    if(u.counts.w==0u)return false;
    rayQueryEXT query;
    rayQueryInitializeEXT(query,sceneAcceleration,gl_RayFlagsNoOpaqueEXT,0xffu,P,primary?u.options.y:0.0,D,maximum);
    while(rayQueryProceedEXT(query)) {
        if(rayQueryGetIntersectionTypeEXT(query,false)==gl_RayQueryCandidateIntersectionTriangleEXT) {
            float t=rayQueryGetIntersectionTEXT(query,false);
            if(t>(primary?u.options.y:0.0)&&t<maximum) {
                uint candidateSlot=uint(rayQueryGetIntersectionInstanceCustomIndexEXT(query,false));
                uint candidatePrimitive=uint(rayQueryGetIntersectionPrimitiveIndexEXT(query,false));
                if(certify&&dielectricCandidateReject(candidateSlot,candidatePrimitive,P,D))continue;
                // A straight ray spawned from a triangle cannot encounter that
                // same plane again. Ignore its numerical self-hit, including
                // the neighboring coplanar triangle of a triangulated face.
                if(!primary&&candidateSlot==previousSlot) {
                    if(candidatePrimitive==previousPrimitive)continue;
                    Instance selfInstance=scene.instances[candidateSlot];Mesh selfMesh=assets.meshes[selfInstance.binding.x];
                    uint si=selfMesh.range.z+3u*candidatePrimitive;
                    uvec3 svi=selfMesh.range.x+uvec3(topology.indices[si],topology.indices[si+1u],topology.indices[si+2u]);
                    mat4 transform=motion.transforms[candidateSlot].world;
                    vec3 q0=(transform*vec4(geometry.vertices[svi.x].position.xyz,1.0)).xyz;
                    vec3 qe1=mat3(transform)*(geometry.vertices[svi.y].position.xyz-geometry.vertices[svi.x].position.xyz);
                    vec3 qe2=mat3(transform)*(geometry.vertices[svi.z].position.xyz-geometry.vertices[svi.x].position.xyz);
                    vec3 qface=normalize(cross(qe1,qe2));
                    float eps=max(1e-7,4.7683716e-7*max(abs(previousP.x),max(abs(previousP.y),abs(previousP.z))));
                    if(dot(qface,previousFace)>0.999999&&abs(dot(q0-previousP,previousFace))<=4.0*eps)continue;
                }
                float nearDistance=u.clipping.z/max(-(mat3(u.view)*D).z,1e-20);
                if(primary&&t<nearDistance) {
                    uint slot=uint(rayQueryGetIntersectionInstanceCustomIndexEXT(query,false));
                    if(dielectricEnabled(slot))dielectricFail(64u);
                } else rayQueryConfirmIntersectionEXT(query);
            }
        }
    }
    if(rayQueryGetIntersectionTypeEXT(query,true)!=gl_RayQueryCommittedIntersectionTriangleEXT)return false;
    hit.slot=uint(rayQueryGetIntersectionInstanceCustomIndexEXT(query,true));
    hit.primitive=uint(rayQueryGetIntersectionPrimitiveIndexEXT(query,true));
    hit.distance=rayQueryGetIntersectionTEXT(query,true);
    hit.bary=rayQueryGetIntersectionBarycentricsEXT(query,true);
    Instance instance=scene.instances[hit.slot];Mesh mesh=assets.meshes[instance.binding.x];
    uint first=mesh.range.z+3u*hit.primitive;
    uvec3 vi=mesh.range.x+uvec3(topology.indices[first],topology.indices[first+1u],topology.indices[first+2u]);
    vec3 p0=geometry.vertices[vi.x].position.xyz;
    vec3 e1=mat3(motion.transforms[hit.slot].world)*(geometry.vertices[vi.y].position.xyz-p0);
    vec3 e2=mat3(motion.transforms[hit.slot].world)*(geometry.vertices[vi.z].position.xyz-p0);
    vec3 face=cross(e1,e2);float scale=max(abs(face.x),max(abs(face.y),abs(face.z)));
    if(scale<=0.0||any(isnan(face))||any(isinf(face))){dielectricFail(8u);return false;}
    hit.face=normalize(face/scale);
    vec3 weights=vec3(1.0-hit.bary.x-hit.bary.y,hit.bary.x,hit.bary.y);
    hit.P=(motion.transforms[hit.slot].world*vec4(p0+hit.bary.x*(geometry.vertices[vi.y].position.xyz-p0)+hit.bary.y*(geometry.vertices[vi.z].position.xyz-p0),1.0)).xyz;
    return true;
}

bool dielectricClosestFiltered(vec3 P,vec3 D,float maximum,out DielectricIntersection hit,bool shadow,bool primary,uint previousSlot,uint previousPrimitive,vec3 previousP,vec3 previousFace) {
    return dielectricClosestFiltered(P,D,maximum,hit,shadow,primary,previousSlot,previousPrimitive,previousP,previousFace,false);
}
bool dielectricMembership(uint slot,vec3 D,vec3 face,uint stack[8],uint depth){
    bool entering=dot(D,face)<0.0;
    if(entering){for(uint i=0u;i<depth;++i)if(stack[i]==slot)return false;}
    else if(depth==0u||stack[depth-1u]!=slot)return false;
    DielectricRecord record=dielectric.records[slot];
    float ni=dielectricIor(stack,depth);
    float nt=entering?record.optical.x:(depth==1u?1.0:dielectric.records[stack[depth-2u]].optical.x);
    return dielectricIorContinuous(entering,ni,nt,record.optical.xy);
}
bool dielectricClosest(vec3 P,vec3 D,float maximum,out DielectricIntersection hit,bool shadow,bool primary) {
    return dielectricClosestFiltered(P,D,maximum,hit,shadow,primary,0xffffffffu,0u,vec3(0.0),vec3(0.0));
}
bool dielectricClosest(vec3 P,vec3 D,float maximum,out DielectricIntersection hit,bool shadow) {
    return dielectricClosest(P,D,maximum,hit,shadow,false);
}
vec3 dielectricOffset(vec3 P,vec3 face,vec3 D) {
    float magnitude=max(abs(P.x),max(abs(P.y),abs(P.z)));
    float epsilon=max(1e-7,4.7683716e-7*magnitude);
    return P+face*(dot(D,face)>=0.0?epsilon:-epsilon);
}
// Terminal direct lighting calls this explicit straight-segment approximation.
// It accounts for Fresnel losses and volume absorption; it does not bend light,
// generate caustics or solve refracted emitter visibility.
uint dielectricShadowStack[8];uint dielectricShadowDepth=0u;
#include "resident_dielectric_shadow_precision.glsl"
vec3 residentDielectricShadow(vec3 P,vec3 D,float maximum) {
    const vec3 originalOrigin=P;const float originalMaximum=maximum;
    uint stack[8];uint depth=dielectricShadowDepth;
    for(uint i=0u;i<depth;++i)stack[i]=dielectricShadowStack[i];
    vec3 throughput=vec3(1.0);float remaining=maximum;
    uint previousSlot=0xffffffffu,previousPrimitive=0u;vec3 previousP=vec3(0.0),previousFace=vec3(0.0);
    for(uint event=0u;event<64u;++event) {
        DielectricIntersection hit;
        bool found=dielectricClosestFiltered(P,D,remaining,hit,true,false,previousSlot,previousPrimitive,previousP,previousFace);
        // Recompute the ENTIRE original call, replacing speculative prefix
        // throughput. Never resume from a rounded offset inside a short chord.
        if(found&&dielectricEnabled(hit.slot)&&!dielectricMembership(hit.slot,D,hit.face,stack,depth))
            return dielectricShadowPrecision(originalOrigin,D,originalMaximum,dielectricShadowStack,dielectricShadowDepth);
        if(!found) {
            if(depth!=0u)throughput*=dielectricAttenuation(stack[depth-1u],remaining);
            return throughput;
        }
        if(depth!=0u)throughput*=dielectricAttenuation(stack[depth-1u],hit.distance);
        if(!dielectricEnabled(hit.slot))return vec3(0.0);
        dielectricCount(14u,1u);
        bool entering;float ni,nt;vec3 normal;
        if(!dielectricBoundary(hit.slot,D,hit.face,stack,depth,entering,ni,nt,normal))return vec3(0.0);
        float ct;bool tir;
        float f=dielectricFresnel(clamp(-dot(D,normal),0.0,1.0),ni,nt,ct,tir);
        if(tir)return vec3(0.0);
        throughput*=vec3((1.0-f)*dielectric.records[hit.slot].optical.z);
        if(entering)stack[depth++]=hit.slot;else --depth;
        previousSlot=hit.slot;previousPrimitive=hit.primitive;previousP=hit.P;previousFace=hit.face;
        P=dielectricOffset(hit.P,hit.face,D);remaining-=hit.distance;
        if(remaining<=u.options.y||all(lessThanEqual(throughput,vec3(0.0))))return throughput;
    }
    dielectricCount(11u,1u);return vec3(0.0);
}
