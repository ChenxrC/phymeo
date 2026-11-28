#include "resident_dielectric_spawn.glsl"
#include "resident_dielectric_guides.glsl"
#include "resident_dielectric_adaptive.glsl"
layout(constant_id=80) const uint PR_DIELECTRIC_CAMERA_ABI=1u;
layout(constant_id=82) const uint PR_DIELECTRIC_ACCUMULATION_ABI=1u;
uint dielectricHash(uint x);
uint dielectricBatchSalt(){
    if(dielectricAdaptiveEnabled())return dielectricAdaptiveSalt();
    if((dielectric.control.w&1024u)==0u)return 0u;
    if(PR_DIELECTRIC_ACCUMULATION_ABI!=1u){dielectricFail(8u);return 0u;}
    uint batch=uint(u.options.w);
    return batch==0u?0u:dielectricHash(batch^0xa511e9b3u);
}

// Included after the existing opaque terminal-light helpers.
void dielectricSetShadow(uint stack[8],uint depth) {
    dielectricShadowDepth=depth;
    for(uint i=0u;i<depth;++i)dielectricShadowStack[i]=stack[i];
}
vec3 dielectricOpaque(DielectricIntersection hit,vec3 D,uint stack[8],uint depth) {
    Instance instance=scene.instances[hit.slot];Mesh mesh=assets.meshes[instance.binding.x];
    uint first=mesh.range.z+3u*hit.primitive;
    uvec3 vi=mesh.range.x+uvec3(topology.indices[first],topology.indices[first+1u],topology.indices[first+2u]);
    vec3 w=vec3(1.0-hit.bary.x-hit.bary.y,hit.bary.x,hit.bary.y);
    mat3 normalMatrix=transpose(mat3(motion.transforms[hit.slot].local));
    vec3 Ng=normalMatrix*(w.x*geometry.vertices[vi.x].normal.xyz+w.y*geometry.vertices[vi.y].normal.xyz+w.z*geometry.vertices[vi.z].normal.xyz);
    if(dot(Ng,Ng)<=1e-20)Ng=hit.face;else Ng=normalize(Ng);
    vec3 N=Ng,V=-D,face=dot(hit.face,V)<0.0?-hit.face:hit.face;
    vec3 albedo=instance.colorRoughness.rgb;float roughness=instance.colorRoughness.w;
    uint colorSlot=textureData.words[4u+hit.slot];
    if(colorSlot!=0xffffffffu) {
        vec2 uv=w.x*reflectionUV(vi.x,false)+w.y*reflectionUV(vi.y,false)+w.z*reflectionUV(vi.z,false);
        uint dimensions=4u+u.counts.w+2u*colorSlot;
        vec2 size=vec2(textureData.words[dimensions],textureData.words[dimensions+1u]);
        vec2 coordinate=(fract(uv)*size+vec2(1.0))/vec2(textureSize(baseColorTextures,0).xy);
        vec4 texel=textureLod(baseColorTextures,vec3(coordinate,float(colorSlot)),0.0);
        albedo*=texel.rgb;if(PR_SURFACE_MAPS_ABI==1u)roughness*=texel.a;
    }
#ifdef PR_RESIDENT_NORMAL_MAPS
    uint normalSlot=normalData.words[4u+hit.slot];
    if(normalSlot!=0xffffffffu) {
        vec2 t0=reflectionUV(vi.x,true),t1=reflectionUV(vi.y,true),t2=reflectionUV(vi.z,true);
        vec3 p0=geometry.vertices[vi.x].position.xyz;
        N=reflectionHitNormal(Ng,normalSlot,w.x*t0+w.y*t1+w.z*t2,
            mat3(motion.transforms[hit.slot].world)*(geometry.vertices[vi.y].position.xyz-p0),
            mat3(motion.transforms[hit.slot].world)*(geometry.vertices[vi.z].position.xyz-p0),t1-t0,t2-t0);
    }
#endif
    if(dot(Ng,V)<0.0){Ng=-Ng;N=-N;}
    dielectricGuidesSurface(albedo,N);
    if(dot(N,V)<=0.0)return vec3(0.0);
    dielectricSetShadow(stack,depth);
    vec3 color=reflectionDirect(hit.P,N,face,V,albedo,instance.material.x,roughness);
    if(studio.environment.w!=0.0||residentEnvironmentEnabled())
        color+=residentStudioRadianceSecondary(hit.P,N,face,V,albedo,instance.material.x,roughness);
    return color;
}
uint dielectricHash(uint x) { x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16)^0x9e3779b9u; }
float dielectricRandom(inout uint state) {state=dielectricHash(state);return (float(state>>8)+.5)/16777216.0;}
bool dielectricEmitter(vec3 P,vec3 D,float closest,out vec3 radiance,out float emitterDistance) {
    radiance=vec3(0.0);emitterDistance=0.0;bool found=false;
    for(uint j=0u;j<2u;++j) {
        StudioPanel panel=studio.panels[j];vec3 U=panel.halfU.xyz,W=panel.halfV.xyz;
        vec3 crossUW=cross(U,W);float size=length(crossUW);
        if(size<=0.0||all(lessThanEqual(panel.radiance.rgb,vec3(0.0))))continue;
        vec3 normal=crossUW/size;float emit=-dot(normal,D);
        if(emit<=0.0)continue;
        float distance=dot(P-panel.position.xyz,normal)/emit;
        if(distance<=u.options.y||distance>=closest)continue;
        vec3 offset=P+distance*D-panel.position.xyz;
        if(abs(dot(offset,U))>dot(U,U)||abs(dot(offset,W))>dot(W,W))continue;
        radiance=panel.radiance.rgb;closest=distance;emitterDistance=distance;found=true;
    }
    return found;
}
vec3 dielectricEnvironment(vec3 D) {
    return residentEnvironmentEnabled()?textureLod(environmentCube,D.xzy,0.0).rgb:
        (studio.environment.w!=0.0?studio.environment.rgb:vec3(0.0));
}
vec3 dielectricCameraRay(vec3 D,uint cameraIndex) {
    DielectricIntersection first;
    if(!dielectricClosest(u.camera.xyz,D,u.clipping.w/max(-(mat3(u.view)*D).z,1e-20),first,false,true)) {
        dielectricGuidesBeginPath(1.0/float(dielectric.control.w&255u));
        dielectricGuidesOutcome(0u);
        if(dielectric.control.x!=0u)dielectricFail(16u);
        return dielectricEnvironment(D);
    }
    uint initialStack[8];uint initialDepth=dielectric.control.x;
    for(uint i=0u;i<initialDepth;++i)initialStack[i]=dielectricInitial(i);
    atomicMax(dielectricStatus.words[12],initialDepth);
    if(!dielectricEnabled(first.slot)) {
        dielectricCount(1u,1u);dielectricCount(8u,1u);
        dielectricGuidesBeginPath(1.0/float(dielectric.control.w&255u));
        dielectricGuidesAdvance(first.distance);
        vec3 result=dielectricOpaque(first,D,initialStack,initialDepth);
        if(initialDepth!=0u)result*=dielectricAttenuation(initialStack[initialDepth-1u],first.distance);
        return result;
    }
    vec3 result=vec3(0.0);
    uint pixel=uint(gl_FragCoord.x)+uint(u.clipping.x)*uint(gl_FragCoord.y);
    uint base=dielectricHash(pixel^dielectric.control.y^(cameraIndex*0x632be59bu)^dielectricBatchSalt());
    for(uint sampleIndex=0u;sampleIndex<64u;++sampleIndex) {
        if(sampleIndex>=dielectric.limits.w)break;
        dielectricCount(1u,1u);
        dielectricGuidesBeginPath(1.0/(float(dielectric.control.w&255u)*float(dielectric.limits.w)));
        uint stack[8];uint depth=initialDepth;
        for(uint i=0u;i<depth;++i)stack[i]=initialStack[i];
        vec3 P=u.camera.xyz,dir=D,weight=vec3(1.0);
        DielectricIntersection hit=first;
        uint random=dielectricHash(base^(sampleIndex*0x9e3779b9u));
        uint events=0u;
        for(uint step=0u;step<33u;++step) {
            dielectricGuidesAdvance(hit.distance);
            if(depth!=0u)weight*=dielectricAttenuation(stack[depth-1u],hit.distance);
            if(all(lessThanEqual(weight,vec3(0.0)))){dielectricGuidesOutcome(3u);break;}
            if(!dielectricEnabled(hit.slot)) {
                dielectricCount(8u,1u);result+=weight*dielectricOpaque(hit,dir,stack,depth);break;
            }
            if(events>=dielectric.limits.z){dielectricCount(7u,1u);dielectricGuidesOutcome(2u);break;}
            bool entering;float ni,nt;vec3 normal;
            if(!dielectricBoundary(hit.slot,dir,hit.face,stack,depth,entering,ni,nt,normal))break;
            float ct;bool tir;float ci=clamp(-dot(dir,normal),0.0,1.0);
            float f=dielectricFresnel(ci,ni,nt,ct,tir);
            bool opticalNormals=(dielectric.control.w&256u)!=0u;
            vec3 opticalR=vec3(0.0),opticalT=vec3(0.0),opticalN=normal;
            if(opticalNormals) {
                bool safe=dielectricOpticalDirections(hit,dir,ni,nt,opticalN,opticalR,opticalT,f,tir);
                if(!safe)dielectricCount(15u,1u);
            }
            ++events;dielectricCount(3u,1u);atomicMax(dielectricStatus.words[13],events);
            float choice=events==1u?(float(sampleIndex)+dielectricRandom(random))/float(dielectric.limits.w):dielectricRandom(random);
            vec3 incoming=dir;
            // Float RNG endpoints must never transmit when the Fresnel limit is one.
            bool reflected=tir||f>=1.0||choice<f;
            if(reflected) {
                dir=opticalNormals?opticalR:normalize(reflect(dir,normal));dielectricCount(4u,1u);
                if(tir)dielectricCount(6u,1u);
            } else {
                float eta=ni/nt;
                dir=opticalNormals?opticalT:normalize(eta*(dir+ci*normal)-ct*normal);
                // Fresnel probabilities cancel the sampled reflection/transmission
                // coefficients. eta^2 is the radiance-mode refraction Jacobian.
                weight*=dielectric.records[hit.slot].optical.z*eta*eta;
                if(entering)stack[depth++]=hit.slot;else --depth;
                atomicMax(dielectricStatus.words[12],depth);dielectricCount(5u,1u);
            }
            if(any(isnan(weight))||any(isinf(weight))||any(isnan(dir))||any(isinf(dir))){dielectricFail(8u);break;}
            vec3 physicalOrigin=hit.P;
            if(reflected) {
                float eps=max(1e-7,4.7683716e-7*max(abs(hit.P.x),max(abs(hit.P.y),abs(hit.P.z))));
                float retreat=min(.25*hit.distance,eps/max(abs(dot(incoming,hit.face)),1e-3));
                float margin=dielectricReflectionMargin(hit,incoming,retreat);
                precise vec3 retreatP=fma(vec3(-retreat),incoming,hit.P);
                P=fma(vec3(margin),normal,retreatP);
            } else P=dielectricOffset(hit.P,hit.face,dir);
            uint previousSlot=hit.slot,previousPrimitive=hit.primitive;vec3 previousFace=hit.face;
            bool found=dielectricClosestFiltered(P,dir,3.402823466e38,hit,false,false,previousSlot,previousPrimitive,physicalOrigin,previousFace);
            vec3 emitter;float emitterDistance;
            // Panels are analytic emitters in the existing lighting contract.
            // A reflected/refracted ray can reach their actual rectangle.
            if(dielectricEmitter(P,dir,found?hit.distance:3.402823466e38,emitter,emitterDistance)) {
                if(depth!=0u)weight*=dielectricAttenuation(stack[depth-1u],emitterDistance);
                dielectricGuidesAdvance(length(P+dir*emitterDistance-physicalOrigin));
                dielectricGuidesOutcome(1u);result+=weight*emitter;break;
            }
            if(!found) {
                if(depth!=0u){dielectricFail(16u);break;}
                dielectricCount(9u,1u);dielectricGuidesOutcome(0u);result+=weight*dielectricEnvironment(dir);break;
            }
            // Absorption follows actual reconstructed surface-to-surface length,
            // not the numerical ray-origin offset distance.
            hit.distance=length(hit.P-physicalOrigin);
            if(any(isnan(weight))||any(isinf(weight))){dielectricFail(8u);break;}
        }
    }
    return result/float(dielectric.limits.w);
}

vec3 residentDielectricRadiance() {
    if(PR_DIELECTRIC_ABI!=1u||dielectric.limits.x!=1u){dielectricFail(8u);return vec3(0.0);}
    uint jitterState=dielectricHash(uint(gl_FragCoord.x)+uint(u.clipping.x)*uint(gl_FragCoord.y)^dielectric.control.y);
    // Fixed deterministic micro-jitter avoids measure-zero sharp triangle edges.
    // RGB ray stays within +/-0.025 pixel; sensors retain the pixel-center ray.
    vec2 jitter=(vec2(dielectricRandom(jitterState),dielectricRandom(jitterState))-.5)*.05;
    vec2 sensor=(gl_FragCoord.xy+jitter-u.intrinsics.zw)/u.intrinsics.xy;
    vec3 D=transpose(mat3(u.view))*normalize(vec3(sensor.x,-sensor.y,-1.0));
    return dielectricCameraRay(D,0u);
}

// Uniform box-filter pixel integral: distinct primary intersections in square
// strata. Camera paths and Fresnel branches have independent dimensions/seeds.
vec3 residentDielectricCameraRadiance() {
    bool samplePixel=dielectricAdaptiveBeginPixel();
    dielectricGuidesBeginPixel(!dielectricAdaptivePilot());
    if(!samplePixel){dielectricGuidesSkipPixel();return vec3(0.0);}
    if(PR_DIELECTRIC_CAMERA_ABI!=1u){dielectricFail(8u);return vec3(0.0);}
    uint count=dielectric.control.w&255u;
    uint columns=uint(sqrt(float(count)));
    uint base=dielectricHash((uint(gl_FragCoord.x)^dielectricHash(uint(gl_FragCoord.y)))^dielectric.control.y^dielectricBatchSalt());
    vec3 mean=vec3(0.0);
    for(uint i=0u;i<64u;++i) {
        if(i>=count)break;
        uint state=dielectricHash(base^(i*0x9e3779b9u));
        state=dielectricHash(state);float x=(float(state>>9)+.5)/8388608.0;
        state=dielectricHash(state);float y=(float(state>>9)+.5)/8388608.0;
        vec2 offset=(vec2(i%columns,i/columns)+vec2(x,y))/float(columns)-.5;
        offset=clamp(offset,vec2(-.49999997),vec2(.49999997));
        vec2 sensor=(gl_FragCoord.xy+offset-u.intrinsics.zw)/u.intrinsics.xy;
        vec3 D=transpose(mat3(u.view))*normalize(vec3(sensor.x,-sensor.y,-1.0));
        vec3 radiance=dielectricCameraRay(D,i);
        mean+=(radiance-mean)/float(i+1u);
    }
    dielectricGuidesCommitPixel(1.0,dielectricAdaptiveHistoryWeight());
    return mean;
}
