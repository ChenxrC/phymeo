uint dielectricHash(uint x);
#ifdef PR_RESIDENT_GGX
#include "resident_dielectric_microfacet.glsl"
#ifdef PR_RESIDENT_FOOTPRINT_FULL
#include "resident_rough_footprint.glsl"
#endif
// Separate open-interval RNG dimensions; r0 does not call this function.
float dielectricRoughRandom(inout uint state){state=dielectricHash(state);return (float(state>>9)+.5)/8388608.0;}

#endif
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
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
float fpFieldMajor(uint slot,mat2 gradient,bool normals){
    uint count=fpWord(0u,normals),instances=fpWord(1u,normals),at=4u+instances+2u*slot;
    vec2 size=vec2(fpWord(at,normals),fpWord(at+1u,normals));
    vec2 x=gradient[0]*size,y=gradient[1]*size;
    float scale=max(max(abs(x.x),abs(x.y)),max(abs(y.x),abs(y.y)));
    if(isnan(scale)||isinf(scale)){dielectricFail(8u);return 0.0;}
    if(scale==0.0)return 0.0;
    x/=scale;y/=scale;float a=dot(x,x),b=dot(x,y),c=dot(y,y);
    return scale*sqrt(max(0.0,.5*(a+c+length(vec2(a-c,2.0*b)))));
}
void fpBuildField(DielectricIntersection hit,vec3 Ng,vec3 pointNormal,vec3 V){
    fpFieldCount=0u;
    Instance instance=scene.instances[hit.slot];uvec3 vi=fpVertices(hit);
    vec3 w=vec3(1.0-hit.bary.x-hit.bary.y,hit.bary.x,hit.bary.y);
    uint colorSlot=textureData.words[4u+hit.slot];
    vec2 cuv=vec2(0.0);mat2 cg=mat2(0.0);bool unresolved=false;uint count=16u;
#ifdef PR_RESIDENT_FOOTPRINT_FULL
    count=(dielectric.control.w>>16u)&255u;
#endif
    if(colorSlot!=0xffffffffu){
        cuv=w.x*fpUV(vi.x,false)+w.y*fpUV(vi.y,false)+w.z*fpUV(vi.z,false);cg=fpUVFootprint(hit,false);
        uint descriptor=4u+textureData.words[1]+2u*textureData.words[0]+2u*colorSlot;
        unresolved=(textureData.words[descriptor+1u]&65536u)!=0u&&fpFieldMajor(colorSlot,cg,false)>1.0;
        count=textureData.words[textureData.words[3]-1u];
    }
    uint normalSlot=0xffffffffu;vec2 nuv=vec2(0.0),t0=vec2(0.0),t1=vec2(0.0),t2=vec2(0.0);mat2 ng=mat2(0.0);
#ifdef PR_RESIDENT_NORMAL_MAPS
    normalSlot=normalData.words[4u+hit.slot];
    if(normalSlot!=0xffffffffu){
        t0=fpUV(vi.x,true);t1=fpUV(vi.y,true);t2=fpUV(vi.z,true);
        nuv=w.x*t0+w.y*t1+w.z*t2;ng=fpUVFootprint(hit,true);
        unresolved=unresolved||fpFieldMajor(normalSlot,ng,true)>1.0;
        count=normalData.words[normalData.words[3]-1u];
    }
#endif
#ifdef PR_RESIDENT_FOOTPRINT_FULL
    bool whole=fpWholePeriod||!fpSurfaceValid;
    unresolved=unresolved||whole||fpEnvironmentNeedsNodes(-V,pointNormal);
    if(whole){count=64u;
#ifdef PR_RESIDENT_NORMAL_MAPS
        if(colorSlot!=0xffffffffu&&normalSlot!=0xffffffffu){
            if(any(notEqual(fpUV(vi.x,false),fpUV(vi.x,true)))||any(notEqual(fpUV(vi.y,false),fpUV(vi.y,true)))||any(notEqual(fpUV(vi.z,false),fpUV(vi.z,true)))){dielectricFail(8u);return;}}
#endif
    }
#else
    if(!fpSurfaceValid){dielectricFail(8u);return;} // no silent L0 on unknown footprint
#endif
    if(!unresolved)return;
    if(count!=4u&&count!=16u&&count!=64u){dielectricFail(8u);return;}
    fpFieldCount=count;
#ifdef PR_RESIDENT_FOOTPRINT_FULL
    dielectricCount(count==4u?39u:(count==16u?40u:41u),1u);if(whole)dielectricCount(42u,1u);
#endif
    uint pixel=uint(gl_FragCoord.x)+uint(u.clipping.x)*uint(gl_FragCoord.y);
    fpFieldKey=fpFieldHash(pixel^dielectric.control.y^(fpFieldCameraIndex*0x632be59bu)^
        (fpFieldPathIndex*0x9e3779b9u)^(hit.slot*0x85ebca6bu)^dielectricBatchSalt()^0x4f1bbcdcu);
    mat3 world=mat3(motion.transforms[hit.slot].world);vec3 p0=geometry.vertices[vi.x].position.xyz;
    vec3 e1=world*(geometry.vertices[vi.y].position.xyz-p0),e2=world*(geometry.vertices[vi.z].position.xyz-p0);
    vec3 meanColor=vec3(0.0),meanNormal=vec3(0.0);
    [[dont_unroll]] for(uint k=0u;k<64u;++k){if(k>=count)break;vec3 node=fpFieldNode(k,count);
        vec2 cell=node.xy-fpCameraJitter;vec3 color=instance.colorRoughness.rgb,N=Ng;float roughness=instance.colorRoughness.w;
        #ifdef PR_RESIDENT_FOOTPRINT_FULL
        vec2 colorUV=whole?node.xy+.5:cuv+cg*cell,normalUV=whole?node.xy+.5:nuv+ng*cell;
        fpFieldViews[k]=whole?V:-normalize(-V+fpRay.dx*cell.x+fpRay.dy*cell.y);
#else
        vec2 colorUV=cuv+cg*cell,normalUV=nuv+ng*cell;
#endif
        if(colorSlot!=0xffffffffu){vec4 texel=fpLevel(colorSlot,0u,colorUV,false);color*=texel.rgb;roughness*=texel.a;}
#ifdef PR_RESIDENT_NORMAL_MAPS
        if(normalSlot!=0xffffffffu)N=reflectionHitNormal(Ng,normalSlot,normalUV,e1,e2,t1-t0,t2-t0);
#endif
        if(dot(Ng,V)<0.0)N=-N;
        fpFieldNormals[k]=vec4(N,roughness);fpFieldColors[k]=vec4(color,node.z);
    }
}
#endif
// A whole opaque-instance box disjoint from an active medium's original
// closed-mesh root box proves that no opaque terminal can be in that medium.
// Overlap/touch/unsupported arithmetic stays UNKNOWN (possible), never guessed.
// This shares the existing conditional-binary64 dc affine interval arithmetic.
bool dielectricInstanceWorldBounds(uint slot,out DcInterval bounds[3]) {
    Mesh mesh=assets.meshes[scene.instances[slot].binding.x];
    if(mesh.bvh.y==0u)return false;
    Node root=tree.nodes[mesh.bvh.x];mat4 world=motion.transforms[slot].world;
    if(!dcInput(root.minimum.xyz)||!dcInput(root.maximum.xyz)||
       any(greaterThan(root.minimum.xyz,root.maximum.xyz)))return false;
    for(uint k=0u;k<4u;++k)if(!dcInput(world[k].xyz))return false;
    for(uint k=0u;k<3u;++k){
        bounds[k]=dcPoint(double(world[3][k]));
        for(uint j=0u;j<3u;++j)
            bounds[k]=dcAdd(bounds[k],dcMul(dcPoint(double(world[j][k])),
                DcInterval(double(root.minimum[j]),double(root.maximum[j]))));
        if(!dcFinite(bounds[k]))return false;
    }
    return true;
}
bool dielectricOpaqueStackPossible(uint opaqueSlot,uint stack[8],uint depth) {
    if(depth==0u)return true;
    DcInterval opaqueBounds[3];
    if(!dielectricInstanceWorldBounds(opaqueSlot,opaqueBounds))return true;
    for(uint i=0u;i<depth;++i){
        DcInterval mediumBounds[3];
        if(!dielectricInstanceWorldBounds(stack[i],mediumBounds))continue;
        for(uint k=0u;k<3u;++k)
            if(opaqueBounds[k].high<mediumBounds[k].low||
               mediumBounds[k].high<opaqueBounds[k].low)return false;
    }
    return true;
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
#ifdef PR_RESIDENT_FOOTPRINT
        vec4 texel=fpSample(colorSlot,uv,fpUVFootprint(hit,false),false);
#else
        uint dimensions=4u+u.counts.w+2u*colorSlot;
        vec2 size=vec2(textureData.words[dimensions],textureData.words[dimensions+1u]);
        vec2 coordinate=(fract(uv)*size+vec2(1.0))/vec2(textureSize(baseColorTextures,0).xy);
        vec4 texel=textureLod(baseColorTextures,vec3(coordinate,float(colorSlot)),0.0);
#endif
        albedo*=texel.rgb;
#ifdef PR_RESIDENT_FOOTPRINT
        #ifdef PR_RESIDENT_FOOTPRINT_FIELD
        roughness*=fpLevel(colorSlot,0u,uv,false).a;
#else
        roughness*=pow(max(texel.a,0.0),.25);
#endif
#else
        if(PR_SURFACE_MAPS_ABI==1u)roughness*=texel.a;
#endif
    }
#ifdef PR_RESIDENT_NORMAL_MAPS
#ifdef PR_RESIDENT_FOOTPRINT
    fpNormalVariance=0.0;
#endif
    uint normalSlot=normalData.words[4u+hit.slot];
    if(normalSlot!=0xffffffffu) {
        vec2 t0=reflectionUV(vi.x,true),t1=reflectionUV(vi.y,true),t2=reflectionUV(vi.z,true);
        vec3 p0=geometry.vertices[vi.x].position.xyz;
#ifdef PR_RESIDENT_FOOTPRINT
        fpMappedFootprint=fpUVFootprint(hit,true);
#endif
        N=reflectionHitNormal(Ng,normalSlot,w.x*t0+w.y*t1+w.z*t2,
            mat3(motion.transforms[hit.slot].world)*(geometry.vertices[vi.y].position.xyz-p0),
            mat3(motion.transforms[hit.slot].world)*(geometry.vertices[vi.z].position.xyz-p0),t1-t0,t2-t0);
    }
#endif
#if defined(PR_RESIDENT_FOOTPRINT) && !defined(PR_RESIDENT_FOOTPRINT_FIELD)
    // Unresolved tangent-normal variance augments the alpha-squared parameter
    // moment once. This distribution approximation is not an exact GGX moment.
    roughness=pow(clamp(pow(roughness,4.0)+fpNormalVariance,0.0,1.0),.25);
#endif
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
    fpBuildField(hit,Ng,N,V);
#endif
    if(dot(Ng,V)<0.0){Ng=-Ng;N=-N;}
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
    if(fpFieldCount>1u){vec3 meanColor=vec3(0.0),meanNormal=vec3(0.0);
        [[dont_unroll]] for(uint k=0u;k<64u;++k){if(k>=fpFieldCount)break;meanColor+=fpFieldColors[k].rgb*fpFieldColors[k].w;meanNormal+=fpFieldNormals[k].xyz*fpFieldColors[k].w;}
        dielectricGuidesSurfaceField(meanColor,meanNormal);
    }else
#endif
    dielectricGuidesSurface(albedo,N);
    if(dot(N,V)<=0.0
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
        &&fpFieldCount<=1u
#endif
    )return vec3(0.0);
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
    if(fpFieldCount>1u&&dot(N,V)<=0.0)N=Ng; // valid common proposal, not a radiance normal replacement
#endif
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
    return residentEnvironmentEnabled()?
#ifdef PR_RESIDENT_FOOTPRINT_FULL
        fpPixelEnvironment(D):
#else
        textureLod(environmentCube,D.xzy,0.0).rgb:
#endif
        (studio.environment.w!=0.0?studio.environment.rgb:vec3(0.0));
}
vec3 dielectricCameraRay(vec3 D,uint cameraIndex,bool forcePrecision) {
#ifdef PR_RESIDENT_FOOTPRINT
    fpRay=fpCamera(D);
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
    fpFieldCameraIndex=cameraIndex;fpFieldPathIndex=0u;
#endif
#endif
    uint initialStack[8];uint initialDepth=dielectric.control.x;
    for(uint i=0u;i<initialDepth;++i)initialStack[i]=dielectricInitial(i);
    float primaryMaximum=u.clipping.w/max(-(mat3(u.view)*D).z,1e-20);
    DielectricIntersection first;bool firstFound=dielectricClosest(u.camera.xyz,D,primaryMaximum,first,false,true);
    bool firstOpaquePossible=true;
    if(firstFound&&!dielectricEnabled(first.slot))firstOpaquePossible=dielectricOpaqueStackPossible(first.slot,initialStack,initialDepth);
    bool firstPrecise=false;DmpRay initialRay=dmpRay(vec3(0.0),vec3(0.0),0.0lf,0.0lf);DmpHit preciseFirst=DmpHit(dvec2(0.0lf),0.0lf,0u,0u,vec2(0.0),false);
    // Recover before any medium update, absorption, RNG choice or guide path.
    // A true inside-camera/wrong stack still fails the original strict checks.
    if(forcePrecision||!firstOpaquePossible||(firstFound&&dielectricEnabled(first.slot)&&!dielectricMembership(first.slot,D,first.face,initialStack,initialDepth))||(!firstFound&&initialDepth!=0u)){
        if(!dmpBegin(u.camera.xyz,D))return vec3(0.0);
        initialRay=dmpRay(u.camera.xyz,D,double(u.options.y),double(primaryMaximum));
        uint state=dmpNearest(initialRay,preciseFirst);if(state==2u)return vec3(0.0);
        firstFound=state==1u;firstPrecise=true;
        if(firstFound){
            first=dmpLegacyHit(initialRay,preciseFirst);
            firstOpaquePossible=dielectricEnabled(first.slot)||dielectricOpaqueStackPossible(first.slot,initialStack,initialDepth);
            float nearDistance=u.clipping.z/max(-(mat3(u.view)*D).z,1e-20);
            if(preciseFirst.interval.x<double(nearDistance)&&dielectricEnabled(first.slot)){dielectricFail(64u);return vec3(0.0);}
        }
    }
    if(!firstFound){
        dielectricGuidesBeginPath(1.0/float(dielectric.control.w&255u));dielectricGuidesOutcome(0u);
        if(initialDepth!=0u)dielectricFail(16u);else if(firstPrecise)dielectricCount(31u,1u);return dielectricEnvironment(D);
    }
    atomicMax(dielectricStatus.words[12],initialDepth);
    if(!dielectricEnabled(first.slot)) {
        if(!firstOpaquePossible){dielectricFail(1u);return vec3(0.0); }
        dielectricCount(1u,1u);dielectricCount(8u,1u);
        dielectricGuidesBeginPath(1.0/float(dielectric.control.w&255u));dielectricGuidesAdvance(first.distance);
#ifdef PR_RESIDENT_FOOTPRINT
        fpAtHit(first,D);
#endif
        vec3 result=dielectricOpaque(first,D,initialStack,initialDepth);
        if(initialDepth!=0u)result*=dielectricAttenuation(initialStack[initialDepth-1u],first.distance);
        if(firstPrecise)dielectricCount(31u,1u);return result;
    }
    vec3 result=vec3(0.0);
    uint pixel=uint(gl_FragCoord.x)+uint(u.clipping.x)*uint(gl_FragCoord.y);
    uint base=dielectricHash(pixel^dielectric.control.y^(cameraIndex*0x632be59bu)^dielectricBatchSalt());
    for(uint sampleIndex=0u;sampleIndex<64u;++sampleIndex) {
        if(sampleIndex>=dielectric.limits.w)break;
        dielectricCount(1u,1u);dielectricGuidesBeginPath(1.0/(float(dielectric.control.w&255u)*float(dielectric.limits.w)));
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
        fpFieldPathIndex=sampleIndex;
#endif
        bool recoveredPath=firstPrecise;
        // Secondary membership failure discards only the uncommitted sample.
        // Its retry starts from the original camera ray/stack and RNG state,
        // rather than inheriting a rounded prefix point or Beer throughput.
        for(uint attempt=0u;attempt<2u;++attempt){
        DmpRay preciseRay=initialRay;DmpHit preciseHit=preciseFirst;
        DielectricIntersection startHit=first;
        if(attempt==1u){
            if(!dmpBegin(u.camera.xyz,D))break;
            preciseRay=dmpRay(u.camera.xyz,D,double(u.options.y),double(primaryMaximum));
            uint initialState=dmpNearest(preciseRay,preciseHit);if(initialState==2u)break;
            if(initialState==0u){if(initialDepth!=0u)dielectricFail(16u);else{dielectricGuidesOutcome(0u);result+=dielectricEnvironment(D);dielectricCount(31u,1u);}break;}
            startHit=dmpLegacyHit(preciseRay,preciseHit);
            float nearDistance=u.clipping.z/max(-(mat3(u.view)*D).z,1e-20);
            if(preciseHit.interval.x<double(nearDistance)&&dielectricEnabled(startHit.slot)){dielectricFail(64u);break;}
        }
        uint stack[8];uint depth=initialDepth;
        for(uint i=0u;i<depth;++i)stack[i]=initialStack[i];
        vec3 P=u.camera.xyz,dir=D,weight=vec3(1.0);DielectricIntersection hit=startHit;float pathDistance=0.0;bool restart=false;
        // Only a precise retry can replace the original first dielectric hit
        // with an opaque hit. Validate it before Beer, guides or RNG work.
        if(!dielectricEnabled(startHit.slot)&&!dielectricOpaqueStackPossible(startHit.slot,stack,depth)){dielectricFail(1u);break;}
        uint random=dielectricHash(base^(sampleIndex*0x9e3779b9u)),events=0u;
#ifdef PR_RESIDENT_FOOTPRINT
        fpRay=fpCamera(D);
#endif
        for(uint step=0u;step<33u;++step) {
#ifdef PR_RESIDENT_FOOTPRINT
            fpAtHit(hit,dir);
#endif
            pathDistance+=hit.distance;
            if(isnan(pathDistance)||isinf(pathDistance)){dielectricFail(8u);break;}
            if(depth!=0u)weight*=dielectricAttenuation(stack[depth-1u],hit.distance);
            if(all(lessThanEqual(weight,vec3(0.0)))){dielectricGuidesAdvance(pathDistance);dielectricGuidesOutcome(3u);break;}
            if(!dielectricEnabled(hit.slot)){dielectricCount(8u,1u);dielectricGuidesAdvance(pathDistance);result+=weight*dielectricOpaque(hit,dir,stack,depth);break;}
            if(events>=dielectric.limits.z){dielectricCount(7u,1u);dielectricGuidesAdvance(pathDistance);dielectricGuidesOutcome(2u);break;}
            bool entering;float ni,nt;vec3 normal;
            if(recoveredPath){
                entering=preciseHit.entering;
                if((dot(dir,hit.face)<0.0)!=entering){dielectricCount(30u,1u);dielectricFail(1024u);break;}
                if(!dielectricBoundaryKnown(hit.slot,hit.face,entering,stack,depth,ni,nt,normal))break;
            }else if(!dielectricBoundary(hit.slot,dir,hit.face,stack,depth,entering,ni,nt,normal))break;
            float ct;bool tir;float ci=clamp(-dot(dir,normal),0.0,1.0),f=dielectricFresnel(ci,ni,nt,ct,tir);
            bool opticalNormals=(dielectric.control.w&256u)!=0u;
#ifdef PR_RESIDENT_GGX
            // One global flag may coexist with mixed r0/rough objects. Only
            // the exact-delta branch opts into the original safe optical Ns.
            opticalNormals=opticalNormals&&scene.instances[hit.slot].colorRoughness.w==0.0;
#endif
            vec3 opticalR=vec3(0.0),opticalT=vec3(0.0),opticalN=normal;
            bool opticalSafe=false;
            if(opticalNormals){bool safe=recoveredPath?dielectricOpticalDirectionsKnown(hit,dir,entering,ni,nt,opticalN,opticalR,opticalT,f,tir):dielectricOpticalDirections(hit,dir,ni,nt,opticalN,opticalR,opticalT,f,tir);if(!safe)dielectricCount(15u,1u);opticalSafe=safe;}
            ++events;dielectricCount(3u,1u);atomicMax(dielectricStatus.words[13],events);
            vec3 incoming=dir;bool reflected;
#if defined(PR_RESIDENT_GGX) && defined(PR_RESIDENT_FOOTPRINT_FULL)
            vec3 roughUniforms=vec3(0.0);
#endif
#ifdef PR_RESIDENT_GGX
            float interfaceRoughness=scene.instances[hit.slot].colorRoughness.w;
            if(interfaceRoughness>0.0){
                if(PR_DIELECTRIC_MICROFACET_ABI!=2u){dielectricFail(2048u);break;}
                dielectricCount(35u,1u);
                float ux=dielectricRoughRandom(random);float uy=dielectricRoughRandom(random);float uz=dielectricRoughRandom(random);
                #ifdef PR_RESIDENT_FOOTPRINT_FULL
                roughUniforms=vec3(ux,uy,uz);
#endif
                DmfSample sampled=dmfSampleWorld(dir,normal,interfaceRoughness,ni,nt,vec3(ux,uy,uz),true);
                if(!sampled.supported){dielectricFail(2048u);break;}
                if(!sampled.valid){dielectricCount(34u,1u);dielectricGuidesAdvance(pathDistance);dielectricGuidesNull();break;}
                reflected=sampled.event==DMF_REFLECTION;
                dir=sampled.wi; // already final world FP32 ray; NO second transform/normalize
                float geometricSide=dot(dir,normal);
                if(isnan(geometricSide)||isinf(geometricSide)||(reflected?geometricSide<=0.0:geometricSide>=0.0)){
                    dielectricFail(2048u);break;
                }
                weight*=sampled.weight;
                if(reflected)dielectricCount(4u,1u);
                else{if(entering)stack[depth++]=hit.slot;else --depth;atomicMax(dielectricStatus.words[12],depth);dielectricCount(5u,1u);}
            }else
#endif
            {
                // Exact legacy r0 path, including its first-event stratification
                // and RNG consumption. Rough samples use three OPEN dimensions.
                float choice=events==1u?(float(sampleIndex)+dielectricRandom(random))/float(dielectric.limits.w):dielectricRandom(random);
                reflected=tir||f>=1.0||choice<f;
                if(reflected){dir=opticalNormals?opticalR:normalize(reflect(dir,normal));dielectricCount(4u,1u);if(tir)dielectricCount(6u,1u);}
                else{
                    float eta=ni/nt;
                    dir=recoveredPath&&ni==nt?incoming:(opticalNormals?opticalT:normalize(eta*(dir+ci*normal)-ct*normal));
                    weight*=dielectric.records[hit.slot].optical.z*eta*eta;
                    if(entering)stack[depth++]=hit.slot;else --depth;
                    atomicMax(dielectricStatus.words[12],depth);dielectricCount(5u,1u);
                }
            }
#ifdef PR_RESIDENT_FOOTPRINT
#if defined(PR_RESIDENT_GGX) && defined(PR_RESIDENT_FOOTPRINT_FULL)
            if(interfaceRoughness>0.0)fpContinueRough(incoming,normal,dir,interfaceRoughness,ni,nt,roughUniforms,reflected);
            else
#endif
            fpContinue(hit,incoming,opticalNormals?opticalN:normal,dir,ni,nt,reflected,opticalNormals&&opticalSafe);
#endif
            if(any(isnan(weight))||any(isinf(weight))||any(isnan(dir))||any(isinf(dir))){dielectricFail(8u);break;}
            DielectricIntersection previous=hit;vec3 physicalOrigin=hit.P;bool found;uint preciseState=0u;
            if(recoveredPath){
                dmpAdvance(preciseRay,preciseHit,dir,!reflected&&ni==nt);preciseState=dmpNearest(preciseRay,preciseHit);
                if(preciseState==2u)break;found=preciseState==1u;if(found)hit=dmpLegacyHit(preciseRay,preciseHit);
            }else{
                if(reflected){
                    float eps=max(1e-7,4.7683716e-7*max(abs(hit.P.x),max(abs(hit.P.y),abs(hit.P.z))));
                    float retreat=min(.25*hit.distance,eps/max(abs(dot(incoming,hit.face)),1e-3));
                    float margin=dielectricReflectionMargin(hit,incoming,retreat);
                    precise vec3 retreatP=fma(vec3(-retreat),incoming,hit.P);P=fma(vec3(margin),normal,retreatP);
                }else P=dielectricOffset(hit.P,hit.face,dir);
                found=dielectricClosestFiltered(P,dir,3.402823466e38,hit,false,false,previous.slot,previous.primitive,physicalOrigin,previous.face);
                if((found&&dielectricEnabled(hit.slot)&&!dielectricMembership(hit.slot,dir,hit.face,stack,depth))||(!found&&depth!=0u)){
                    restart=true;break;
                }
            }
            // Prove the opaque terminal stack once per new nearest candidate,
            // before emitter selection and before any terminal guide/lighting.
            // This remains before the next step's Beer update as well.
            if(found&&!dielectricEnabled(hit.slot)&&!dielectricOpaqueStackPossible(hit.slot,stack,depth)){
                if(recoveredPath)dielectricFail(1u);else restart=true;
                break;
            }
            vec3 emitter;float emitterDistance;bool emitterFound;
            if(recoveredPath){uint emitterState=dmpEmitter(preciseRay,found,preciseHit,emitter,emitterDistance);if(emitterState==2u)break;emitterFound=emitterState==1u;}
            else emitterFound=dielectricEmitter(P,dir,found?hit.distance:3.402823466e38,emitter,emitterDistance);
            if(emitterFound){
                if(depth!=0u)weight*=dielectricAttenuation(stack[depth-1u],emitterDistance);
                dielectricGuidesAdvance(pathDistance+(recoveredPath?emitterDistance:length(P+dir*emitterDistance-physicalOrigin)));
                dielectricGuidesOutcome(1u);result+=weight*emitter;break;
            }
            if(!found){
                if(depth!=0u){dielectricFail(16u);break;}
                dielectricCount(9u,1u);dielectricGuidesAdvance(pathDistance);dielectricGuidesOutcome(0u);result+=weight*dielectricEnvironment(dir);break;
            }
            if(!recoveredPath)hit.distance=length(hit.P-physicalOrigin);
            if(any(isnan(weight))||any(isinf(weight))){dielectricFail(8u);break;}
        }
        if(restart&&!recoveredPath){recoveredPath=true;continue;}
        if(recoveredPath)dielectricCount(31u,1u);break;
        }
    }
    return result/float(dielectric.limits.w);
}

vec3 dielectricCameraRay(vec3 D,uint cameraIndex){return dielectricCameraRay(D,cameraIndex,false);}

vec3 residentDielectricRadiance() {
    if(PR_DIELECTRIC_ABI!=PR_EXPECTED_DIELECTRIC_ABI||dielectric.limits.x!=1u){dielectricFail(8u);return vec3(0.0);}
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
#ifdef PR_CAMERA_SAMPLE_SLICES
#if !defined(PR_RESIDENT_GGX) || !defined(PR_DIELECTRIC_CAMERA_PASS)
#error PR_CAMERA_SAMPLE_SLICES requires the GGX fullscreen camera module
#endif
layout(constant_id=110) const uint PR_CAMERA_SAMPLE_SLICES_ABI=1u;
layout(push_constant) uniform CameraSampleSlice {
    layout(offset=0) uint begin;
    layout(offset=4) uint end;
} cameraSampleSlice;
vec3 residentDielectricCameraRadiance() {
    uint count=dielectric.control.w&255u;
    uint begin=cameraSampleSlice.begin,end=cameraSampleSlice.end;
    // New modules only: host admits contiguous ranges and publishes only the
    // final segment. Adaptive scheduling and GUIDE48 are intentionally absent.
    if(PR_CAMERA_SAMPLE_SLICES_ABI!=1u||PR_DIELECTRIC_GUIDES_ABI!=2u||
       (dielectric.control.w&2048u)==0u||(dielectric.control.w&4096u)!=0u||
       (dielectric.control.w&512u)==0u||
       (count!=1u&&count!=4u&&count!=16u&&count!=64u)||begin>=end||end>count){
        dielectricFail(8u);dielectricAdaptiveInvocationActive=false;return vec3(0.0);
    }
    bool samplePixel=dielectricAdaptiveBeginPixel();
    dielectricGuidesBeginPixel(!dielectricAdaptivePilot());
    if(!samplePixel){dielectricGuidesSkipPixel();return vec3(0.0);}
    if(PR_DIELECTRIC_CAMERA_ABI!=1u){dielectricFail(8u);return vec3(0.0);}
    uint columns=uint(sqrt(float(count)));
    uint base=dielectricHash((uint(gl_FragCoord.x)^dielectricHash(uint(gl_FragCoord.y)))^dielectric.control.y^dielectricBatchSalt());
    vec3 mean=vec3(0.0);
    if(begin!=0u){
        uint pixel=uint(gl_FragCoord.x)+uint(u.clipping.x)*uint(gl_FragCoord.y);
        dielectricGuideCurrent=dielectricGuides.records[2u*pixel];
        mean=dielectricGuideCurrent.rough_events.yzw;
        dielectricGuideCurrent.rough_events.yzw=vec3(0.0);
        if(any(isnan(mean))||any(isinf(mean))||any(lessThan(mean,vec3(0.0)))){
            dielectricFail(8u);dielectricAdaptiveInvocationActive=false;return vec3(0.0);
        }
    }
    for(uint i=begin;i<64u;++i) {
        if(i>=end)break;
        uint state=dielectricHash(base^(i*0x9e3779b9u));
        state=dielectricHash(state);float x=(float(state>>9)+.5)/8388608.0;
        state=dielectricHash(state);float y=(float(state>>9)+.5)/8388608.0;
        vec2 offset=(vec2(i%columns,i/columns)+vec2(x,y))/float(columns)-.5;
        offset=clamp(offset,vec2(-.49999997),vec2(.49999997));
        vec2 sensor=(gl_FragCoord.xy+offset-u.intrinsics.zw)/u.intrinsics.xy;
        vec3 D=transpose(mat3(u.view))*normalize(vec3(sensor.x,-sensor.y,-1.0));
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
        fpCameraJitter=vec2(x,y)-.5;
#endif
        vec3 radiance=dielectricCameraRay(D,i);
        mean+=(radiance-mean)/float(i+1u);
    }
    if(end<count){
        if(dielectricGuidePathOpen||any(isnan(mean))||any(isinf(mean))||
           any(lessThan(mean,vec3(0.0)))){
            dielectricFail(8u);dielectricAdaptiveInvocationActive=false;return vec3(0.0);
        }
        // Raw-only scratch. Preserve rough_events.x and every guide sum.
        // The accumulated record remains untouched until the final segment.
        uint pixel=uint(gl_FragCoord.x)+uint(u.clipping.x)*uint(gl_FragCoord.y);
        dielectricGuideCurrent.rough_events.yzw=mean;
        dielectricGuides.records[2u*pixel]=dielectricGuideCurrent;
        dielectricAdaptiveInvocationActive=false;
        return vec3(0.0);
    }
    dielectricGuidesCommitPixel(1.0,dielectricAdaptiveHistoryWeight());
    return mean;
}
#else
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
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
        fpCameraJitter=vec2(x,y)-.5;
#endif
        vec3 radiance=dielectricCameraRay(D,i);
        mean+=(radiance-mean)/float(i+1u);
    }
    dielectricGuidesCommitPixel(1.0,dielectricAdaptiveHistoryWeight());
    return mean;
}
#endif // PR_CAMERA_SAMPLE_SLICES
