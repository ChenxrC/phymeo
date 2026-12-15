// One closest triangle, then terminal direct/environment shading; no recursion.
// Query semantics: KhronosGroup/GLSL extensions/ext/GLSL_EXT_ray_query.txt.
#ifdef PR_RESIDENT_REFLECTION
layout(constant_id=64) const uint PR_REFLECTION_ABI=1u;
layout(constant_id=115) const uint PR_ROUGH_REFLECTION_ABI=1u;
#endif

vec2 reflectionUV(uint index,bool normals) {
    uint address;
#ifdef PR_RESIDENT_NORMAL_MAPS
    if(normals) {
        address=normalData.words[3]+2u*index;
        return uintBitsToFloat(uvec2(normalData.words[address],normalData.words[address+1u]));
    }
#endif
    address=textureData.words[3]+2u*index;
    return uintBitsToFloat(uvec2(textureData.words[address],textureData.words[address+1u]));
}
#ifdef PR_RESIDENT_NORMAL_MAPS
vec3 reflectionHitNormal(vec3 N,uint slot,vec2 uv,vec3 e1,vec3 e2,vec2 t1,vec2 t2) {
    float determinant=t1.x*t2.y-t1.y*t2.x;
    float scale=abs(t1.x*t2.y)+abs(t1.y*t2.x);
    if(abs(determinant)<=max(1e-30,3.814697265625e-6*scale)) return N;
    vec3 tangent=(e1*t2.y-e2*t1.y)*sign(determinant);
    vec3 bitangent=(-e1*t2.x+e2*t1.x)*sign(determinant);
    if(!normalFinite(tangent)||!normalFinite(bitangent)) return N;
    float maximum=max(abs(tangent.x),max(abs(tangent.y),abs(tangent.z)));
    float bmaximum=max(abs(bitangent.x),max(abs(bitangent.y),abs(bitangent.z)));
    if(maximum<=1e-30||bmaximum<=1e-30) return N;
    tangent/=maximum;bitangent/=bmaximum;tangent-=N*dot(N,tangent);
    float length2=dot(tangent,tangent);if(length2<=1e-20) return N;
    tangent*=inversesqrt(length2);
    float handedness=dot(cross(N,tangent),bitangent);if(abs(handedness)<=1e-20) return N;
    bitangent=sign(handedness)*cross(N,tangent);
    uint dimensions=4u+u.counts.w+2u*slot;
    vec2 size=vec2(normalData.words[dimensions],normalData.words[dimensions+1u]);
    vec2 coordinate=(fract(uv)*size+vec2(1.0))/vec2(textureSize(normalMaps,0).xy);
#if defined(PR_RESIDENT_FOOTPRINT) || defined(PR_RASTER_FOOTPRINT)
    vec3 sampled=fpSampleNormal(slot,uv,fpMappedFootprint).xyz;
#else
    vec3 sampled=2.0*textureLod(normalMaps,vec3(coordinate,float(slot)),0.0).rgb-vec3(1.0);
#endif
    float sampled2=dot(sampled,sampled);if(sampled2<=1e-20) return N;
    sampled*=inversesqrt(sampled2);
    vec3 result=tangent*sampled.x+bitangent*sampled.y+N*sampled.z;
    float result2=dot(result,result);
    return normalFinite(result)&&result2>1e-20?result*inversesqrt(result2):N;
}
#endif
// The forward and compact pipelines keep the original fused query so a
// packed intermediate never extends register lifetimes in their hot loops.
#ifdef PR_LIGHTING_WAVE
#ifdef PR_LIGHTING_CACHE
bool varianceBudget();
float cacheHitDistance;
#endif
// Packed triangle identity and the original binary32 barycentrics can
// cross a compute dispatch without a second traversal or material fetch.
bool residentIntersection(vec3 P,vec3 Ng,vec3 direction,out uvec4 record) {
#else
#if defined(PR_RESIDENT_PROGRESSIVE) || defined(PR_RESIDENT_TRANSPORT)
bool residentTraceSurface(vec3 P,vec3 Ng,vec3 direction,bool shade,out vec3 radiance,out BounceSurface hit
#ifdef PR_LIGHTING_MRT
    ,int grid
#endif
) {
    hit.valid=false;
#else
bool residentTraceTerminal(vec3 P,vec3 Ng,vec3 direction,out vec3 radiance) {
#endif
    radiance=vec3(0.0);
#endif
    if(u.counts.w==0u) return false;
    rayQueryEXT query;
#ifdef PR_LIGHTING_CACHE
    // Split wavefront transport only uses opaque triangle instances.
    // Let traversal select the closest hit without returning every
    // candidate to the shader. At the lower endpoint of the open ray
    // interval, repeat the original strict test to find the next hit.
    bool inspectCandidates=!splitDiffuse();
    if(!inspectCandidates) {
        rayQueryInitializeEXT(query,sceneAcceleration,gl_RayFlagsOpaqueEXT,0xffu,
            P+Ng*u.options.y,u.options.y,direction,3.402823466e38);
        while(rayQueryProceedEXT(query)) {}
        if(rayQueryGetIntersectionTypeEXT(query,true)!=gl_RayQueryCommittedIntersectionTriangleEXT)return false;
        inspectCandidates=!(rayQueryGetIntersectionTEXT(query,true)>u.options.y);
    }
    if(inspectCandidates)
#endif
    {
        rayQueryInitializeEXT(query,sceneAcceleration,gl_RayFlagsNoOpaqueEXT,0xffu,
            P+Ng*u.options.y,u.options.y,direction,3.402823466e38);
        while(rayQueryProceedEXT(query)) {
            if(rayQueryGetIntersectionTypeEXT(query,false)==gl_RayQueryCandidateIntersectionTriangleEXT &&
                rayQueryGetIntersectionTEXT(query,false)>u.options.y) rayQueryConfirmIntersectionEXT(query);
        }
    }
    if(rayQueryGetIntersectionTypeEXT(query,true)!=gl_RayQueryCommittedIntersectionTriangleEXT) return false;
    uint slot=uint(rayQueryGetIntersectionInstanceCustomIndexEXT(query,true));
    uint primitive=uint(rayQueryGetIntersectionPrimitiveIndexEXT(query,true));
#ifdef PR_LIGHTING_WAVE
    record=uvec4(slot,primitive,floatBitsToUint(rayQueryGetIntersectionBarycentricsEXT(query,true)));
#ifdef PR_LIGHTING_CACHE
    cacheHitDistance=rayQueryGetIntersectionTEXT(query,true);
#endif
    return true;
}
bool residentShadeIntersection(vec3 P,vec3 direction,uvec4 record,bool shade,
                               out vec3 radiance,out BounceSurface hit,int grid) {
    hit.valid=false;
    radiance=vec3(0.0);
    uint slot=record.x,primitive=record.y;
#endif
    Instance instance=scene.instances[slot]; Mesh mesh=assets.meshes[instance.binding.x];
    // The BLAS consumes exactly this same reordered index buffer, one geometry
    // per mesh. PrimitiveIndex therefore indexes mesh.range.z, not source order.
    uint first=mesh.range.z+3u*primitive;
    uvec3 vi=mesh.range.x+uvec3(topology.indices[first],topology.indices[first+1u],topology.indices[first+2u]);
#ifdef PR_LIGHTING_WAVE
    vec2 b=uintBitsToFloat(record.zw);
#else
    vec2 b=rayQueryGetIntersectionBarycentricsEXT(query,true);
#endif
    vec3 weights=vec3(1.0-b.x-b.y,b.x,b.y);
    vec3 p0=geometry.vertices[vi.x].position.xyz,p1=geometry.vertices[vi.y].position.xyz,p2=geometry.vertices[vi.z].position.xyz;
    mat4 world=motion.transforms[slot].world;
    vec3 hitP=(world*vec4(weights.x*p0+weights.y*p1+weights.z*p2,1.0)).xyz;
    mat3 normalMatrix=transpose(mat3(motion.transforms[slot].local));
    vec3 n0=geometry.vertices[vi.x].normal.xyz,n1=geometry.vertices[vi.y].normal.xyz,n2=geometry.vertices[vi.z].normal.xyz;
    vec3 hitNg=normalMatrix*(weights.x*n0+weights.y*n1+weights.z*n2);
    float rawLength2=dot(hitNg,hitNg);
    if(rawLength2<=1e-20) hitNg=mat3(world)*cross(p1-p0,p2-p0);
    vec3 faceN=cross(mat3(world)*(p1-p0),mat3(world)*(p2-p0));
    float faceScale=max(abs(faceN.x),max(abs(faceN.y),abs(faceN.z)));
    if(any(isnan(faceN))||any(isinf(faceN))||faceScale<=0.0) return true;
    faceN=normalize(faceN/faceScale);
    hitNg=normalize(hitNg);vec3 hitN=hitNg,hitV=-direction;
    if(dot(faceN,hitV)<0.0) faceN=-faceN;
    vec3 albedo=instance.colorRoughness.rgb;
    float roughness=instance.colorRoughness.w,metal=instance.material.x;
#ifdef PR_RASTER_FOOTPRINT
    fpNormalVariance=0.0;
    mat2 baryFootprint=reflectedBaryFootprint(P,hitP,direction,faceN,mat3(world)*(p1-p0),mat3(world)*(p2-p0));
#endif
    uint colorSlot=textureData.words[4u+slot];
    if(colorSlot!=0xffffffffu) {
#ifdef PR_RASTER_FOOTPRINT
        vec2 t0=reflectionUV(vi.x,false),t1=reflectionUV(vi.y,false),t2=reflectionUV(vi.z,false);
        vec2 uv=weights.x*t0+weights.y*t1+weights.z*t2;
        vec4 texel=fpSample(colorSlot,uv,mat2(t1-t0,t2-t0)*baryFootprint,false);
        albedo*=texel.rgb;
        if(PR_SURFACE_MAPS_ABI==1u) roughness*=sqrt(sqrt(max(0.0,texel.a)));
#else
        vec2 uv=weights.x*reflectionUV(vi.x,false)+weights.y*reflectionUV(vi.y,false)+weights.z*reflectionUV(vi.z,false);
        uint dimensions=4u+u.counts.w+2u*colorSlot;
        vec2 size=vec2(textureData.words[dimensions],textureData.words[dimensions+1u]);
        vec2 coordinate=(fract(uv)*size+vec2(1.0))/vec2(textureSize(baseColorTextures,0).xy);
        vec4 texel=textureLod(baseColorTextures,vec3(coordinate,float(colorSlot)),0.0);
        albedo*=texel.rgb;if(PR_SURFACE_MAPS_ABI==1u)roughness*=texel.a;
#endif
    }
#ifdef PR_RESIDENT_NORMAL_MAPS
    uint normalSlot=normalData.words[4u+slot];
    if(normalSlot!=0xffffffffu) {
        vec2 t0=reflectionUV(vi.x,true),t1=reflectionUV(vi.y,true),t2=reflectionUV(vi.z,true);
#ifdef PR_RASTER_FOOTPRINT
        fpMappedFootprint=mat2(t1-t0,t2-t0)*baryFootprint;
#endif
        hitN=reflectionHitNormal(hitNg,normalSlot,weights.x*t0+weights.y*t1+weights.z*t2,
            mat3(world)*(p1-p0),mat3(world)*(p2-p0),t1-t0,t2-t0);
    }
#endif
#ifdef PR_RASTER_FOOTPRINT
#ifdef PR_LIGHTING_CACHE
    if(varianceBudget())
        fpNormalVariance+=reflectedGeometricVariance(baryFootprint,normalMatrix,n1-n0,n2-n0,
                                                     rawLength2,hitNg,faceN,hitV);
#endif
    roughness=filteredRoughness(roughness);
#endif
    if(dot(hitNg,hitV)<0.0){hitNg=-hitNg;hitN=-hitN;}
    hitN=visibleDetailNormal(hitN,hitNg,hitV);
#if defined(PR_RESIDENT_PROGRESSIVE) || defined(PR_RESIDENT_TRANSPORT)
    hit.P=hitP;hit.N=hitN;hit.Ng=faceN;hit.V=hitV;hit.albedo=albedo;
    hit.metal=metal;hit.roughness=roughness;hit.valid=dot(hitN,hitV)>0.0;
#ifdef PR_RESIDENT_TRANSPORT
    hit.coat=vec2(instance.material.y,filteredRoughness(instance.material.z));
#ifdef PR_LIGHTING_MRT
    if(PR_LIGHTING_HAS_COAT==0u)hit.coat.x=0.0;
#endif
    if(shade && hit.valid) {
        vec3 sky=metal<1.0 ? terminalSky(hitP,hitN,faceN
#ifdef PR_LIGHTING_CACHE
            ,grid
#endif
        ) : vec3(0.0);
        radiance=transportLighting(hit,sky
#ifdef PR_LIGHTING_MRT
            ,grid
#endif
        );
    }
    return true;
#else
    if(shade && hit.valid) {
#endif
#else
    if(dot(hitN,hitV)>0.0) {
#endif
#ifndef PR_RESIDENT_TRANSPORT
        radiance=reflectionDirect(hitP,hitN,faceN,hitV,albedo,metal,roughness);
        if(studio.environment.w!=0.0 || residentEnvironmentEnabled())
            radiance+=residentStudioRadianceSecondary(hitP,hitN,faceN,hitV,albedo,metal,roughness);
        if(instance.material.y>0.0 && PR_CLEARCOAT_ABI==1u) {
            float coatRoughness=instance.material.z;
#ifdef PR_RASTER_FOOTPRINT
            coatRoughness=filteredRoughness(coatRoughness);
#endif
            vec3 top=reflectionDirect(hitP,hitN,faceN,hitV,vec3(.04),1.0,coatRoughness);
            top+=residentStudioRadianceSecondary(hitP,hitN,faceN,hitV,vec3(.04),1.0,coatRoughness);
            radiance=layeredClearcoat(radiance,top,dot(hitN,hitV),instance.material.y);
        }
    }
#endif
    return true;
}

#ifdef PR_LIGHTING_WAVE
bool residentTraceSurface(vec3 P,vec3 Ng,vec3 direction,bool shade,out vec3 radiance,out BounceSurface hit,int grid) {
    uvec4 record;
    if(!residentIntersection(P,Ng,direction,record)){
        radiance=vec3(0.);
        hit.valid=false;
        return false;
    }
    return residentShadeIntersection(P,direction,record,shade,radiance,hit,grid);
}
#endif

#if defined(PR_RESIDENT_PROGRESSIVE) || defined(PR_RESIDENT_TRANSPORT)
bool residentTraceTerminal(vec3 P,vec3 Ng,vec3 direction,out vec3 radiance) {
    BounceSurface hit;
    return residentTraceSurface(P,Ng,direction,true,radiance,hit
#ifdef PR_LIGHTING_WAVE
        ,(PR_LIGHTING_BUDGET&1u)!=0u && waveStage==1u ? 2 : lightingGlossyGrid
#elif defined(PR_LIGHTING_MRT)
        ,lightingGlossyGrid
#endif
    );
}
#endif
#ifdef PR_LIGHTING_CACHE
#include "resident_reflection_cache.glsl"
#endif
#ifdef PR_RESIDENT_REFLECTION
bool residentNearReflection(vec3 P,vec3 N,vec3 Ng,vec3 V,out vec3 radiance) {
    vec3 direction=normalize(reflect(-V,N));radiance=vec3(0.0);
    if(dot(direction,Ng)<=0.0||PR_REFLECTION_ABI!=1u)return false;
    return residentTraceTerminal(P,Ng,direction,radiance);
}

// Collect scene radiance over the same visible-GGX distribution as the studio
// Fresnel integration. On partial coverage the remaining solid angle retains
// the original prefiltered environment. An all-miss lobe stays bit-identical.
bool residentRoughReflection(vec3 P,vec3 N,vec3 Ng,vec3 V,float roughness,
                             int count,out vec3 radiance) {
    radiance=vec3(0.0);
#ifdef PR_LIGHTING_CACHE
    if(waveStage>=7u)return resolveReflection(N,V,roughness,count,radiance);
#endif
    if(PR_ROUGH_REFLECTION_ABI!=1u) return false;
    float alpha=max(roughness*roughness,.045*.045);
    // Orthonormal basis (Duff et al.). It avoids choosing a different tangent
    // axis at an arbitrary slope on a large, smoothly varying surface.
    float side=N.z>=0.0 ? 1.0 : -1.0;
    float a=-1.0/(side+N.z), b=N.x*N.y*a;
    mat3 basis=mat3(vec3(1.0+side*N.x*N.x*a,side*b,-side*N.x),
                    vec3(b,side+N.y*N.y*a,-N.y),N);
    vec3 eye=transpose(basis)*V;
    float weightSum=0.0,hitWeight=0.0;
#ifdef PR_RESIDENT_TRANSPORT
    // Randomize the tangent-plane azimuth per pixel, staying in the VNDF
    // sampling disk. A fixed sequence otherwise creates repeated bands.
#ifdef PR_LIGHTING_TRACE
    uvec2 pixel=uvec2(traceCenter);
#else
    uvec2 pixel=uvec2(gl_FragCoord.xy);
#endif
    uint scramble=pixel.x*0x9e3779b9u+pixel.y*0x85ebca6bu+u.counts.y;
    scramble=(scramble^(scramble>>16u))*0x7feb352du;
    float rotation=float(scramble^(scramble>>15u))*2.3283064365386963e-10;
    int first=0,sequence=count;
#ifdef PR_LIGHTING_CACHE
    // Prefixes of the same eight strata: each two-ray job samples both
    // radial halves, four rays visit every quarter. Paired lenses toggle
    // the unused low bits without duplicating the first lens's packet.
    bool pair=(reuse.frame.w&0x40000000u)!=0u;
    bool second=pair && (reuse.frame.w&0x80000000u)!=0u;
    uint radial=0u;
    bool moving=varianceBudget() && waveStage==1u && reuse.frame.z==1u;
    bool nested=moving && roughness>=.20 &&
        (traceCoverage==15u || (pair && pairedTransport()));
    if(nested) {
        sequence=8;
        radial=(scramble>>6u)&7u;
        if(lobeStart!=0u){radial^=3u;rotation+=.381966;}
        if(second){radial^=3u;rotation+=.0625;}
    } else if(varianceBudget() && pair && waveStage==1u && traceCoverage==15u) {
        // Retain the tighter radial distribution on polished receivers.
        if(count==2) {
            first=second!=((scramble&1u)!=0u)?2:0;
            sequence=4;
        } else if(second)rotation+=.5/float(count);
    }
#endif
#endif
    for(int i=0;i<count;++i) {
#ifdef PR_RESIDENT_TRANSPORT
        int index=first+i;
        float azimuth=rotation;
#ifdef PR_LIGHTING_CACHE
        if(nested) {
            uint k=(bitfieldReverse(uint(i))>>29u)^radial;
            index=int(k);
            azimuth+=.125*(float((3u*k)&7u)-float(bitfieldReverse(k)>>29u));
        }
#endif
        vec3 H=basis*studioVisibleNormalRotated(eye,alpha,index,sequence,azimuth);
#else
        vec3 H=basis*studioVisibleNormalSample(eye,alpha,i,count);
#endif
        vec3 L=reflect(-V,H);
        float nl=dot(N,L);
#ifdef PR_LIGHTING_CACHE
        enqueueReflection(P,Ng,L,i,nl>0.0?studioG1(nl,alpha*alpha):0.);
#else
        if(nl<=0.0) continue;
        float weight=studioG1(nl,alpha*alpha);
        weightSum+=weight;
        vec3 incoming;
#ifdef PR_RESIDENT_TRANSPORT
        // A direction below the triangle cannot see the sky. Keep its
        // weight in the denominator, with zero returning radiance.
        if(dot(Ng,L)<=0.0) {hitWeight+=weight;continue;}
#endif
        if(dot(Ng,L)>0.0 && residentTraceTerminal(P,Ng,L,incoming)) {
            radiance+=weight*incoming;
            hitWeight+=weight;
        }
#endif
    }
    if(hitWeight==0.0) return false;
    vec3 environment=studio.environment.rgb;
#ifdef PR_RESIDENT_DIRECTIONAL_ENVIRONMENT
    if(residentEnvironmentEnabled()) environment=residentEnvironmentSpecular(reflect(-V,N),roughness);
#endif
    radiance=(radiance+environment*(weightSum-hitWeight))/weightSum;
    return true;
}
#endif
