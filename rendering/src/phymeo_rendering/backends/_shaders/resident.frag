#version 450
#extension GL_GOOGLE_include_directive : require
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
#extension GL_EXT_control_flow_attributes : require
#endif
#ifdef PR_RESIDENT_DIELECTRIC
#extension GL_ARB_gpu_shader_fp64 : require
#endif
#ifdef PR_RESIDENT_RAY_QUERY
#extension GL_EXT_ray_query : require
#endif
// Opaque shader: no discard, depth replacement or storage side effects.
#ifndef PR_LIGHTING_TRACE
layout(early_fragment_tests) in;
#endif
struct Vertex { vec4 position; vec4 normal; };
struct Transform { mat4 world; mat4 local; };
struct Instance { uvec4 binding; vec4 colorRoughness; vec4 material; };
struct Node { vec4 minimum; vec4 maximum; uvec4 data; };
struct Mesh { uvec4 range; uvec4 bvh; };
layout(set=0,binding=0,std430) readonly buffer SceneVertices { Vertex vertices[]; } geometry;
layout(set=0,binding=2,std430) readonly buffer Transforms { Transform transforms[]; } motion;
layout(set=0,binding=3,std430) readonly buffer Instances { Instance instances[]; } scene;
layout(set=0,binding=4,std430) readonly buffer Nodes { Node nodes[]; } tree;
layout(set=0,binding=5,std430) readonly buffer Indices { uint indices[]; } topology;
layout(set=0,binding=6,std430) readonly buffer Meshes { Mesh meshes[]; } assets;
struct StudioPanel { vec4 position; vec4 halfU; vec4 halfV; vec4 radiance; };
layout(set=0,binding=7,std140) uniform Studio { vec4 environment; StudioPanel panels[8]; } studio;
layout(constant_id=118) const uint PR_AREA_EMITTERS_ABI=1u;
int studioPanelCount() {
    int countCode=int(studio.panels[0].halfU.w);
    return countCode==0 ? 2 : (PR_AREA_EMITTERS_ABI==1u ? countCode-1 : 0);
}
float studioPanelAreaFactor(StudioPanel p) { return p.position.w==1.0 ? 3.141592653589793 : 4.0; }
vec2 studioShapeSample(StudioPanel p,vec2 s) {
    if(p.position.w==0.0 || all(equal(s,vec2(0)))) return s;
    // Equal-area concentric square-to-disk mapping; preserves stratification.
    bool horiz=abs(s.x)>abs(s.y);
    float radius=horiz?s.x:s.y;
    float angle=horiz ? 0.7853981633974483*(s.y/s.x) : 1.5707963267948966-0.7853981633974483*(s.x/s.y);
    return radius*vec2(cos(angle),sin(angle));
}
bool studioPanelContains(StudioPanel p,vec3 off,vec3 U,vec3 W) {
    vec2 coord=vec2(dot(off,U),dot(off,W)), halfSquared=vec2(dot(U,U),dot(W,W));
    if(p.position.w==0.0) return all(lessThanEqual(abs(coord),halfSquared));
    vec2 normalized=coord/halfSquared;
    return dot(normalized,normalized)<=1.0;
}
layout(set=0,binding=8,std430) readonly buffer InstanceTree { Node nodes[]; } topTree;
layout(set=0,binding=1,std140) uniform Parameters {
    mat4 view;
    vec4 intrinsics;
    vec4 clipping;
    vec4 camera;
    vec4 lightDirections[4];
    vec4 lightColors[4];
    uvec4 counts;
    vec4 options;
} u;
#if !defined(PR_DIELECTRIC_CAMERA_PASS) && !defined(PR_LIGHTING_TRACE)
#ifdef PR_RASTER_FOOTPRINT
// At partially covered MSAA pixels interpolate on the triangle, including
// narrow bevels whose pixel centre lies outside the primitive.
layout(location=0) centroid in vec3 worldPosition;
layout(location=1) centroid in vec3 worldNormal;
layout(location=5) centroid in vec2 meshUV;
#else
layout(location=0) in vec3 worldPosition;
layout(location=1) in vec3 worldNormal;
layout(location=5) in vec2 meshUV;
#endif
layout(location=2) in vec3 baseColor;
layout(location=3) in vec2 metalRough;
layout(location=4) flat in uvec2 ids;
layout(location=6) flat in uint textureSlot;
#else
vec3 worldPosition,worldNormal,baseColor;vec2 metalRough,meshUV;uvec2 ids;uint textureSlot;
#endif
layout(set=0,binding=9) uniform sampler2DArray baseColorTextures;
layout(set=0,binding=10,std430) readonly buffer TextureMetadata { uint words[]; } textureData;
#ifdef PR_LIGHTING_TRACE
vec4 rgb,diffuseRoughness,reflectionSlot,normalCoverage;
#include "resident_lighting_trace.glsl"
#else
layout(location=0) out vec4 rgb;
#ifdef PR_LIGHTING_VISIBILITY
layout(constant_id=131) const uint PR_LIGHTING_VISIBILITY_ABI=1u;
layout(location=4) out vec4 surfaceMaterial;
#endif
#ifdef PR_LIGHTING_MRT
#if !defined(PR_RESIDENT_TRANSPORT) || !defined(PR_RESIDENT_REFLECTION) || !defined(PR_RESIDENT_INDIRECT) || !defined(PR_RASTER_FOOTPRINT) || !defined(PR_RESIDENT_RAY_QUERY) || defined(PR_RESIDENT_DIELECTRIC)
#error Lighting MRT requires opaque raster ray-query transport with both bounce lobes
#endif
layout(constant_id=122) const uint PR_LIGHTING_MRT_ABI=1u;
layout(location=1) out vec4 diffuseRoughness;
layout(location=2) out vec4 reflectionSlot;
layout(location=3) out vec4 normalCoverage;
#else
layout(location=1) out float forwardDepth;
layout(location=2) out uint instanceId;
layout(location=3) out uint valid;
#endif
#endif
const float PI = 3.141592653589793;
// Declared opaque surface-map ABI; C++ verifies this named uint/default before
// admitting alpha data. No pipeline supplies a specialization override.
layout(constant_id=57) const uint PR_SURFACE_MAPS_ABI=1u;

#ifndef PR_RESIDENT_RAY_QUERY
layout(constant_id=74) const uint PR_SHARED_BLAS_ABI=1u;
// Static per-mesh threaded BVHs, rigid instance transforms per frame.
// Every escape index increases. Traversal is bounded by the actual node count,
// never by an arbitrary work cutoff that could silently discard an occluder.
bool hitsBox(vec3 origin, vec3 direction, vec3 low, vec3 high, float tMax) {
    float first = u.options.y;
    float last = tMax;
    for (int axis=0; axis<3; ++axis) {
        if (abs(direction[axis]) < 1e-30) {
            if (origin[axis] < low[axis] || origin[axis] > high[axis]) return false;
        } else {
            float a = (low[axis]-origin[axis])/direction[axis];
            float b = (high[axis]-origin[axis])/direction[axis];
            first = max(first,min(a,b));
            last = min(last,max(a,b));
            if (last < first) return false;
        }
    }
    return true;
}
bool hitsTriangle(uint first, uint vertexBase, vec3 origin, vec3 direction, float tMax) {
    vec3 a = geometry.vertices[vertexBase+topology.indices[first]].position.xyz;
    vec3 e1 = geometry.vertices[vertexBase+topology.indices[first+1u]].position.xyz-a;
    vec3 e2 = geometry.vertices[vertexBase+topology.indices[first+2u]].position.xyz-a;
    vec3 p = cross(direction,e2);
    float determinant = dot(e1,p);
    // Relative parallel rejection does not discard small authored triangles.
    if (abs(determinant) <= 1e-7*length(e1)*length(e2)) return false;
    float inverse = 1.0/determinant;
    vec3 displacement = origin-a;
    float b1 = dot(displacement,p)*inverse;
    if (b1 < 0.0 || b1 > 1.0) return false;
    vec3 q = cross(displacement,e1);
    float b2 = dot(direction,q)*inverse;
    if (b2 < 0.0 || b1+b2 > 1.0) return false;
    float distance = dot(e2,q)*inverse;
    return distance > u.options.y && distance < tMax;
}
bool hitsInstance(uint slot, vec3 worldOrigin, vec3 worldDirection, float tMax) {
    Instance instance = scene.instances[slot];
    Mesh mesh = assets.meshes[instance.binding.x];
    vec3 origin = (motion.transforms[slot].local*vec4(worldOrigin,1.0)).xyz;
    // Do not normalize: affine inversion preserves the world ray parameter t.
    vec3 direction = (motion.transforms[slot].local*vec4(worldDirection,0.0)).xyz;
    uint node = mesh.bvh.x;
    uint end = node+mesh.bvh.y;
    for (uint visited=0u; visited<mesh.bvh.y && node<end; ++visited) {
        Node box = tree.nodes[node];
        if (!hitsBox(origin,direction,box.minimum.xyz,box.maximum.xyz,tMax)) {
            node = box.data.z;
        } else if (box.data.y != 0u) {
            for (uint t=0u; t<box.data.y; ++t)
                if (hitsTriangle(3u*(box.data.x+t),mesh.range.x,origin,direction,tMax))
                    return true;
            node = box.data.z;
        } else ++node;
    }
    return false;
}
bool occluded(vec3 worldOrigin, vec3 worldDirection, float tMax) {
    if (u.counts.w == 0u || tMax <= u.options.y) return false;
    // Shared poses are current on the device. The host-built instance tree
    // has no bounds for this pose, so visit each mesh's resident BVH directly.
    if (PR_SHARED_BLAS_ABI == 1u && u.options.w < 0.0) {
        for (uint slot=0u; slot<u.counts.w; ++slot)
            if (hitsInstance(slot,worldOrigin,worldDirection,tMax)) return true;
        return false;
    }
    uint count = 2u*u.counts.w-1u;
    uint node = 0u;
    for (uint visited=0u; visited<count && node<count; ++visited) {
        Node box = topTree.nodes[node];
        // Conservative culling margin only. The original local triangle test
        // still decides the hit; this cannot create geometry or a shadow.
        vec3 margin = 3.814697265625e-6 *
            (abs(worldOrigin)+max(abs(box.minimum.xyz),abs(box.maximum.xyz))+vec3(1e-30));
        if (!hitsBox(worldOrigin,worldDirection,box.minimum.xyz-margin,box.maximum.xyz+margin,tMax)) {
            node = box.data.z;
        } else if (box.data.y != 0u) {
            if (hitsInstance(box.data.x,worldOrigin,worldDirection,tMax)) return true;
            node = box.data.z;
        } else ++node;
    }
    return false;
}

#else
#include "resident_rayquery.glsl"
#endif

#ifdef PR_RESIDENT_DIELECTRIC
#include "resident_dielectric.glsl"
#endif
#if defined(PR_RESIDENT_FOOTPRINT) || defined(PR_RASTER_FOOTPRINT)
vec4 fpSampleNormal(uint slot,vec2 uv,mat2 gradients);
#endif
#ifdef PR_RESIDENT_NORMAL_MAPS
#include "resident_normal.glsl"
#endif
#if defined(PR_RESIDENT_FOOTPRINT) || defined(PR_RASTER_FOOTPRINT)
#include "resident_texture_filtering.glsl"
#endif
#ifdef PR_RASTER_FOOTPRINT
#include "resident_raster_footprint.glsl"
#endif
#include "resident_environment.glsl"
#ifdef PR_RESIDENT_FOOTPRINT_FULL
#include "resident_environment_footprint.glsl"
#endif
#define PR_RESIDENT_DIRECTIONAL_ENVIRONMENT
#include "resident_studio.glsl"
#ifdef PR_RESIDENT_LINEAR
layout(constant_id=76) const uint PR_LINEAR_OUTPUT_ABI=1u;
#endif
vec3 reflectionDirect(vec3 P,vec3 N,vec3 Ng,vec3 V,vec3 albedo,float metallic,float roughness) {
    vec3 color=vec3(0.0);
    float nv=max(dot(N,V),1e-5);
    float alpha=max(roughness*roughness,0.045*0.045),a2=alpha*alpha;
    vec3 f0=mix(vec3(.04),albedo,metallic);
    for(uint i=0u;i<u.counts.x;++i) {
        vec3 L=normalize(-u.lightDirections[i].xyz);
        float nl=max(dot(N,L),0.0);
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
        if(fpFieldCount>1u){vec3 diffuseCos,specularCos;fpFieldResponse(V,L,metallic,diffuseCos,specularCos);
            vec3 response=diffuseCos+specularCos;if(all(lessThanEqual(response,vec3(0.0))))continue;
            if(occluded(P+Ng*u.options.y,L,3.402823466e38))continue;
            color+=response*u.lightColors[i].rgb*residentDielectricShadow(P+Ng*u.options.y,L,3.402823466e38);continue;}
#endif
        if(nl<=0.0 || occluded(P+Ng*u.options.y,L,3.402823466e38)) continue;
        vec3 H=normalize(V+L);
        float nh=max(dot(N,H),0.0),vh=max(dot(V,H),0.0);
        float denominator=nh*nh*(a2-1.0)+1.0;
        float D=a2/(PI*denominator*denominator);
#ifdef PR_LIGHTING_CACHE
        if(waveStage==0u && (PR_LIGHTING_BUDGET&32u)!=0u && traceRate>0u)
            D=subpixelDensity(L,traceRoughness);
#endif
        float Gv=2.0*nv/(nv+sqrt(a2+(1.0-a2)*nv*nv));
        float Gl=2.0*nl/(nl+sqrt(a2+(1.0-a2)*nl*nl));
        vec3 F=f0+(1.0-f0)*pow(1.0-vh,5.0);
        vec3 specular=D*Gv*Gl*F/max(4.0*nv*nl,1e-8);
        vec3 diffuse=(1.0-F)*(1.0-metallic)*albedo/PI;
#ifdef PR_RESIDENT_DIELECTRIC
        color+=(diffuse+specular)*u.lightColors[i].rgb*nl*residentDielectricShadow(P+Ng*u.options.y,L,3.402823466e38);
#else
        color+=(diffuse+specular)*u.lightColors[i].rgb*nl;
#endif
    }
    return color;
}
// An opaque dielectric clearcoat transmits through the top interface in both
// directions. Schlick's hemispherical diffuse average is F0+(1-F0)/21.
layout(constant_id=116) const uint PR_CLEARCOAT_ABI=1u;
vec3 layeredClearcoat(vec3 base,vec3 top,float nv,float weight) {
    const float f0=0.04;
    float viewF=f0+(1.0-f0)*pow(1.0-clamp(nv,0.0,1.0),5.0);
    float transmittance=(1.0-viewF)*(1.0-(f0+(1.0-f0)/21.0));
    return mix(base,transmittance*base+top,weight);
}

// Keep an authored visible surface illuminated when a detail normal turns
// behind the eye. Blend toward the facing geometric normal only as needed.
vec3 visibleDetailNormal(vec3 N,vec3 Ng,vec3 V) {
    float geometric=max(0.0,dot(Ng,V));
    float limit=min(0.12,0.25*geometric);
    float nv=dot(N,V);
    if(nv>=limit) return N;
    float weight=(limit-nv)/max(geometric-nv,1e-8);
    vec3 corrected=mix(N,Ng,clamp(weight,0.0,1.0));
    return dot(corrected,corrected)>1e-12?normalize(corrected):Ng;
}

#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_INDIRECT) || defined(PR_RESIDENT_DIELECTRIC)
#ifdef PR_RESIDENT_PROGRESSIVE
layout(constant_id=66) const uint PR_PROGRESSIVE_ABI=1u;
#endif
#if defined(PR_RESIDENT_PROGRESSIVE) || defined(PR_RESIDENT_TRANSPORT)
struct BounceSurface {
    vec3 P,N,Ng,V,albedo; float metal,roughness; bool valid;
#ifdef PR_RESIDENT_TRANSPORT
    vec2 coat;
#endif
};
#endif
#if defined(PR_RESIDENT_TRANSPORT) || defined(PR_RESIDENT_CONTACT)
#include "resident_transport.glsl"
#endif
#include "resident_reflection.glsl"
#endif
#ifdef PR_RESIDENT_INDIRECT
#include "resident_indirect.glsl"
#endif

#ifdef PR_RESIDENT_DIELECTRIC
#include "resident_dielectric_transport.glsl"
#endif
#include "resident_display.glsl"
#include "resident_msaa.glsl"
#ifdef PR_RESIDENT_REUSE
#include "resident_lighting_reuse.glsl"
#endif

vec3 encodeSRGB(vec3 linearColor) {
    if (PR_MSAA_COLOR_ABI==1u && PR_MSAA_LINEAR_OUTPUT==1u) return clamp(linearColor,0.0,1.0);
    vec3 x = clamp(linearColor, 0.0, 1.0);
    return mix(12.92*x, 1.055*pow(x, vec3(1.0/2.4))-0.055,
               greaterThan(x, vec3(0.0031308)));
}
#ifdef PR_LIGHTING_WAVE
#include "resident_wavefront.glsl"
#else
#ifdef PR_DIELECTRIC_CAMERA_PASS
void main(){
#ifdef PR_CAMERA_SAMPLE_SLICES
    if(gl_HelperInvocation){
        rgb=vec4(0.0);forwardDepth=0.0;instanceId=0u;valid=0u;return;
    }
#endif
#ifdef PR_RESIDENT_FOOTPRINT_FULL
if(PR_FOOTPRINT_ABI!=PR_EXPECTED_FOOTPRINT_ABI||PR_ROUGH_DIFFERENTIAL_METHOD>2u)dielectricFail(8u);
#endif
if(PR_DIELECTRIC_ABI!=PR_EXPECTED_DIELECTRIC_ABI||dielectric.limits.x!=1u)dielectricFail(8u);dielectricBeginShadowQueries();vec3 color=residentDielectricCameraRadiance();dielectricFlushShadowQueries();rgb=vec4(color,dielectricAdaptiveInvocationActive?1.0:0.0);forwardDepth=0.0;instanceId=0u;valid=0u;}
#else
void main() {
#ifdef PR_LIGHTING_MRT
    LightingDeltas deltas=LightingDeltas(vec3(0.0),vec3(0.0));
#else
    forwardDepth = -(u.view*vec4(worldPosition, 1.0)).z;
    instanceId = ids.x;
    valid = 1u;
#endif
#ifdef PR_RESIDENT_DIELECTRIC
#ifdef PR_RESIDENT_FOOTPRINT_FULL
    if(PR_FOOTPRINT_ABI!=PR_EXPECTED_FOOTPRINT_ABI||PR_ROUGH_DIFFERENTIAL_METHOD>2u)dielectricFail(8u);
#endif
#ifdef PR_RESIDENT_FOOTPRINT
    if(PR_TEXTURE_FOOTPRINT_ABI!=PR_EXPECTED_TEXTURE_FOOTPRINT_ABI)dielectricFail(8u);
#endif
    if(PR_DIELECTRIC_CANDIDATE_ABI!=1u){dielectricFail(8u);}
    if(PR_DIELECTRIC_CAMERA_ABI!=1u)dielectricFail(8u);
    if(PR_DIELECTRIC_GUIDES_ABI!=PR_EXPECTED_GUIDES_ABI)dielectricFail(8u);
    if(PR_DIELECTRIC_ADAPTIVE_ABI!=1u)dielectricFail(8u);
    dielectricBeginShadowQueries();
    rgb=vec4(u.counts.z!=0u&&(dielectric.control.w&255u)<=1u&&(dielectric.control.w&512u)==0u?residentDielectricRadiance():vec3(0.0),1.0);
    dielectricFlushShadowQueries();
    return;
#endif
    vec3 color = vec3(0.0);
#ifdef PR_LIGHTING_TRACE
    uint job;
    vec3 N,Ng,reflectionFace,albedo;
    float surfaceRoughness;
    vec2 coat;
    if(!loadSurface(job,N,Ng,reflectionFace,albedo,surfaceRoughness,coat))return;
    bool reflectionFaceValid=any(notEqual(reflectionFace,vec3(0.)));
    vec3 V=normalize(u.camera.xyz-worldPosition);
    bool shadingFacesView=true;
    PanelVisibility panelVisibility;
    clearPanelVisibility(panelVisibility);
#else
    vec3 albedo=baseColor;
    float surfaceRoughness=metalRough.y;
#ifdef PR_RASTER_FOOTPRINT
    mat2 uvFootprint=mat2(dFdx(meshUV),dFdy(meshUV));
#endif
    if (u.counts.z!=0u && textureSlot!=0xffffffffu) {
#ifdef PR_RASTER_FOOTPRINT
        vec4 texel=fpSample(textureSlot,meshUV,uvFootprint,false);
        albedo*=texel.rgb;
        if(PR_SURFACE_MAPS_ABI==1u) surfaceRoughness*=sqrt(sqrt(max(0.0,texel.a)));
#else
        uint dimensions=4u+u.counts.w+2u*textureSlot;
        vec2 sourceSize=vec2(textureData.words[dimensions],textureData.words[dimensions+1u]);
        vec2 arraySize=vec2(textureSize(baseColorTextures,0).xy);
        // Each original image has one wrapped guard texel on every side.
        // frac supports negative UV; layer isolation prevents material bleed.
        // R8G8B8A8_SRGB decodes texels BEFORE hardware bilinear filtering.
        vec2 coordinate=(fract(meshUV)*sourceSize+vec2(1.0))/arraySize;
        vec4 texel=textureLod(baseColorTextures,vec3(coordinate,float(textureSlot)),0.0);
        albedo*=texel.rgb; // sRGB texels and factor meet in the linear domain
        // Alpha in an sRGB Vulkan format is LINEAR UNORM. It is a material
        // multiplier only: no blending, discard, depth or validity change.
        if (PR_SURFACE_MAPS_ABI==1u) surfaceRoughness*=texel.a;
#endif
    }
    vec3 Ng = normalize(worldNormal);
    vec3 V = normalize(u.camera.xyz-worldPosition);
#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_INDIRECT)
    // Evaluate derivatives uniformly, before material/view/receiver branches.
    // This is the rasterized triangle face, independent of smooth vertex Ns.
#ifdef PR_LIGHTING_VISIBILITY
    // Same primitive, before two-sided facing and detail normal mapping.
    vec3 nx=dFdx(Ng),ny=dFdy(Ng);
    mat2x3 normalGradients=mat2x3(dFdx(worldNormal),dFdy(worldNormal));
#endif
    vec3 px=dFdx(worldPosition),py=dFdy(worldPosition);
    vec3 reflectionFace=cross(px,py);
    float faceScale=max(abs(reflectionFace.x),max(abs(reflectionFace.y),abs(reflectionFace.z)));
    bool reflectionFaceValid=!any(isnan(reflectionFace))&&!any(isinf(reflectionFace))&&faceScale>0.0;
    if(reflectionFaceValid) {
        reflectionFace=normalize(reflectionFace/faceScale);
        if(dot(reflectionFace,V)<0.0) reflectionFace=-reflectionFace;
    }
#endif
#ifdef PR_RESIDENT_NORMAL_MAPS
    vec3 N = residentShadingNormal(Ng);
    // Build the tangent frame with authored N, then flip the complete normal
    // on the original two-sided face sign (glTF double-sided normal semantics).
    if (dot(Ng,V) < 0.0) { Ng = -Ng; N = -N; }
    bool mappedNormal = PR_NORMAL_MAPS_ABI==1u && normalData.words[4u+ids.y]!=0xffffffffu;
    if(mappedNormal) N=visibleDetailNormal(N,Ng,V);
    bool shadingFacesView = true;
#else
    if (dot(Ng,V) < 0.0) Ng = -Ng;
    vec3 N = Ng;
    bool shadingFacesView = true;
#endif
#ifdef PR_LIGHTING_MRT
    // All texture, face and tangent-frame derivatives are now complete.
    // Helper invocations contribute no samples to these opaque targets.
    if(gl_HelperInvocation)return;
    PanelVisibility panelVisibility;
    clearPanelVisibility(panelVisibility);
#endif
    vec2 coat=scene.instances[ids.y].material.yz;
#ifdef PR_LIGHTING_MRT
    if(PR_LIGHTING_HAS_COAT==0u)coat.x=0.0;
#endif
#ifdef PR_RASTER_FOOTPRINT
#ifdef PR_LIGHTING_VISIBILITY
    vec3 geometricData=Ng;
    uint maskAndRate=uint(gl_SampleMaskIn[0]&15);
    if((PR_LIGHTING_BUDGET&8u)!=0u && reflectionFaceValid) {
        // In the fixed 4x lighting pass a narrow fragment covers less than
        // one pixel. Scale the box variance by its estimated area fraction.
        int mask=gl_SampleMaskIn[0]&15;
        float coverage=.25*float(bitCount(mask));
        float variance=coverage*geometricVariance(nx,ny,Ng,reflectionFace,V);
        fpNormalVariance+=variance;
        if(PR_STANDARD_SAMPLE_LOCATIONS==1u && mask!=0 && mask!=15 && variance>4.76837158e-7
#ifdef PR_RESIDENT_NORMAL_MAPS
           && !mappedNormal
#endif
        ) N=coverageNormal(mask,N,V,mat2x3(px,py),normalGradients);
        if((PR_LIGHTING_BUDGET&32u)!=0u && PR_SUBPIXEL_ABI==1u &&
           PR_STANDARD_SAMPLE_LOCATIONS==1u && textureSlot==0xffffffffu &&
           (mask==15 || u.counts.x>0u) && variance>4.76837158e-7
#ifdef PR_RESIDENT_NORMAL_MAPS
           && !mappedNormal
#endif
        ) {
            vec3 slopes;
            float r=coat.x>0. ? min(surfaceRoughness,coat.y) : surfaceRoughness;
            uint rate=subpixelFootprint(N,V,reflectionFace,mat2x3(px,py),normalGradients,r,slopes);
            if(rate!=0u) {
                geometricData=slopes;
                // An odd number of covered slots retains one visibility
                // evaluation and integrates each covered quadrant below.
                if(mask!=15)rate=bitCount(mask)==2 ? 2u : 1u;
                maskAndRate|=rate<<4u;
            }
        }
    }
#endif
    surfaceRoughness=filteredRoughness(surfaceRoughness);
    coat.y=filteredRoughness(coat.y);
#endif
#endif
#ifdef PR_LIGHTING_VISIBILITY
    // Only derivatives and material filtering must stay in raster. A zero
    // slot identifies sky and the all-zero face denotes a degenerate hit.
    rgb=vec4(worldPosition,float(ids.y+1u));
    diffuseRoughness=vec4(N,surfaceRoughness);
    reflectionSlot=vec4(geometricData,coat.y);
    normalCoverage=vec4(reflectionFaceValid ? reflectionFace : vec3(0.),float(maskAndRate));
    surfaceMaterial=vec4(albedo,PR_LIGHTING_VISIBILITY_ABI==1u ? coat.x : 0.);
#else
#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_INDIRECT)
#ifdef PR_RESIDENT_REUSE
    // Evaluate direct light exactly once. Keep its GGX response for the
    // signed replacement if the current visibility invalidates the cache.
    vec3 response,coatResponse=vec3(0.);
    color=lightingReference(worldPosition,N,Ng,V,albedo,metalRough.x,surfaceRoughness,
                            panelVisibility,false,response);
    if(coat.x>0. && PR_CLEARCOAT_ABI==1u) {
        vec3 top=lightingReference(worldPosition,N,Ng,V,vec3(.04),1.,coat.y,
                                   panelVisibility,true,coatResponse);
        color=layeredClearcoat(color,top,dot(N,V),coat.x);
    }
    bool hasDiffuse=metalRough.x<1. && any(greaterThan(albedo,vec3(0.)));
    bool useCache=reflectionFaceValid && lookupLighting(N,surfaceRoughness,color,hasDiffuse,deltas);
    bool traceReflection=!useCache || reuse.frame.z!=2u;
#else
    if(u.counts.z!=0u && shadingFacesView)
        color+=reflectionDirect(worldPosition,N,Ng,V,albedo,metalRough.x,surfaceRoughness);
#endif
    bool reflected=false;vec3 reflectedRadiance=vec3(0.0);
    Instance receiver=scene.instances[ids.y];
#ifdef PR_RESIDENT_REFLECTION
    bool coatReflected=false;vec3 coatReflectedRadiance=vec3(0.0);
    if(u.counts.z!=0u && shadingFacesView && reflectionFaceValid
#ifdef PR_RESIDENT_REUSE
       && traceReflection
#endif
    ) {
        int lobeSamples=int(u.camera.w)-32;
        if(lobeSamples>=1 && lobeSamples<=16) {
            reflected=residentRoughReflection(worldPosition,N,reflectionFace,V,surfaceRoughness,lobeSamples,reflectedRadiance);
#ifdef PR_LIGHTING_MRT
            if(coat.x>0.0) {
#else
            if(receiver.material.y>0.0) {
#endif
                if(coat.y==surfaceRoughness) {
                    coatReflected=reflected;coatReflectedRadiance=reflectedRadiance;
                } else {
                    coatReflected=residentRoughReflection(worldPosition,N,reflectionFace,V,coat.y,lobeSamples,coatReflectedRadiance);
                }
            }
        } else if(receiver.material.x>=.99 && receiver.colorRoughness.w<=.10) {
            reflected=residentNearReflection(worldPosition,N,reflectionFace,V,reflectedRadiance);
        }
    }
#endif
    bool indirectActive=false;vec3 diffuseIncoming=vec3(0.0);
#ifdef PR_RESIDENT_INDIRECT
    indirectActive=u.counts.z!=0u && shadingFacesView;
    vec3 f0=mix(vec3(.04),albedo,receiver.material.x);
    vec3 rho=max(vec3(0.0),(1.0-receiver.material.x)*albedo*(1.0-f0));
    if(indirectActive && reflectionFaceValid && any(greaterThan(rho,vec3(0.)))
#ifdef PR_RESIDENT_REUSE
       && !useCache
#endif
    ) diffuseIncoming=residentDiffuseIncoming(worldPosition,N,reflectionFace);
#endif
#ifdef PR_RESIDENT_REUSE
    // Cached values are signed, post-coat deltas. Apply transmission only
    // to the newly traced lobe. A reflected object may move independently.
    bool coated=coat.x>0. && PR_CLEARCOAT_ABI==1u;
    if(!useCache) {
        vec3 environment=residentEnvironmentEnabled() ? residentEnvironmentDiffuse(N) : studio.environment.rgb;
        deltas.diffuse=(diffuseIncoming-environment)*((1.-receiver.material.x)*albedo)*(1.-f0);
        if(coated)deltas.diffuse=layeredClearcoat(deltas.diffuse,vec3(0.),dot(N,V),coat.x);
    }
    if(traceReflection) {
        if(reflected)deltas.reflection=reflectionDelta(response,reflectedRadiance,N,V,surfaceRoughness);
        if(coated) {
            vec3 top=coatReflected ? reflectionDelta(coatResponse,coatReflectedRadiance,N,V,coat.y) : vec3(0.);
            deltas.reflection=layeredClearcoat(deltas.reflection,top,dot(N,V),coat.x);
        }
    }
#else
    if(u.counts.z!=0u && shadingFacesView && (reflected||indirectActive||studio.environment.w!=0.0||residentEnvironmentEnabled()))
        color+=residentStudioRadiance(worldPosition,N,Ng,V,albedo,metalRough.x,surfaceRoughness
#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_TRANSPORT)
            ,reflected,reflectedRadiance
#endif
#ifdef PR_RESIDENT_INDIRECT
            ,indirectActive,diffuseIncoming
#endif
#ifdef PR_LIGHTING_MRT
            ,deltas,panelVisibility,false
#endif
        );
#endif
#else
    if (u.counts.z != 0u && shadingFacesView) {
        float nv = max(dot(N,V), 1e-5);
        float metallic = metalRough.x;
        // Explicit finite GGX lobe: perceptual roughness minimum 0.045.
        float alpha = max(surfaceRoughness*surfaceRoughness, 0.045*0.045);
        float a2 = alpha*alpha;
        vec3 f0 = mix(vec3(0.04), albedo, metallic);
        for (uint i=0u; i<u.counts.x; ++i) {
            vec3 L = normalize(-u.lightDirections[i].xyz);
            float nl = max(dot(N,L), 0.0);
            if (nl <= 0.0 || occluded(worldPosition+Ng*u.options.y, L, 3.402823466e38)) continue;
            vec3 H = normalize(V+L);
            float nh = max(dot(N,H), 0.0);
            float vh = max(dot(V,H), 0.0);
            float denominator = nh*nh*(a2-1.0)+1.0;
            float D = a2/(PI*denominator*denominator);
            float Gv = 2.0*nv/(nv+sqrt(a2+(1.0-a2)*nv*nv));
            float Gl = 2.0*nl/(nl+sqrt(a2+(1.0-a2)*nl*nl));
            vec3 F = f0+(1.0-f0)*pow(1.0-vh,5.0);
            vec3 specular = D*Gv*Gl*F/max(4.0*nv*nl,1e-8);
            vec3 diffuse = (1.0-F)*(1.0-metallic)*albedo/PI;
            color += (diffuse+specular)*u.lightColors[i].rgb*nl;
        }
    }
    if (u.counts.z != 0u && shadingFacesView && (studio.environment.w != 0.0 || residentEnvironmentEnabled())) {
        color += residentStudioRadiance(worldPosition,N,Ng,V,albedo,metalRough.x,surfaceRoughness);
    }
#endif
#ifndef PR_RESIDENT_REUSE
    if(u.counts.z!=0u && coat.x>0.0 && PR_CLEARCOAT_ABI==1u) {
        // metallic=1 with neutral F0=.04 evaluates only the IOR 1.5 lobe.
        vec3 top=reflectionDirect(worldPosition,N,Ng,V,vec3(.04),1.0,coat.y);
#ifdef PR_LIGHTING_MRT
        LightingDeltas coatDeltas;
#endif
        top+=residentStudioRadiance(worldPosition,N,Ng,V,vec3(.04),1.0,coat.y
#ifdef PR_RESIDENT_REFLECTION
            ,coatReflected,coatReflectedRadiance
#elif defined(PR_RESIDENT_TRANSPORT)
            ,false,vec3(0.0)
#endif
#ifdef PR_RESIDENT_INDIRECT
            ,false,vec3(0.0)
#endif
#ifdef PR_LIGHTING_MRT
            ,coatDeltas,panelVisibility,true
#endif
        );
#ifdef PR_LIGHTING_MRT
        // The same linear layer transfer applies to each signed replacement.
        deltas.diffuse=layeredClearcoat(deltas.diffuse,coatDeltas.diffuse,dot(N,V),coat.x);
        deltas.reflection=layeredClearcoat(deltas.reflection,coatDeltas.reflection,dot(N,V),coat.x);
#endif
        color=layeredClearcoat(color,top,dot(N,V),coat.x);
    }
#endif
#ifdef PR_LIGHTING_MRT
    // Unexposed scene-linear reference + two signed deltas reconstruct beauty.
    // A zero slot denotes sky. Use the dense slot, never a rounded user id.
    rgb=vec4(color,-(u.view*vec4(worldPosition,1.0)).z);
    diffuseRoughness=vec4(deltas.diffuse,surfaceRoughness);
    reflectionSlot=vec4(deltas.reflection,float(ids.y+1u));
#ifdef PR_LIGHTING_TRACE
    normalCoverage=vec4(N,1.);
#else
    normalCoverage=vec4(N,PR_LIGHTING_MRT_ABI==1u ? 1.0 : 0.0);
#endif
#ifdef PR_RESIDENT_REUSE
    if(useCache)normalCoverage.w=2.;
#endif
#ifdef PR_LIGHTING_TRACE
    storeSurface(job,TraceHit(rgb,diffuseRoughness,reflectionSlot,normalCoverage));
#endif
#elif defined(PR_RESIDENT_LINEAR)
    rgb=vec4(PR_LINEAR_OUTPUT_ABI==1u?color:vec3(0.0),1.0);
#elif defined(PR_RESIDENT_PROGRESSIVE)
    rgb=vec4(PR_PROGRESSIVE_ABI==1u?color:vec3(0.0),1.0);
#else
    rgb = vec4(encodeSRGB(residentDisplayLinear(color*u.options.x,u.options.z)), 1.0);
#endif
#endif
}

#endif
#endif // PR_LIGHTING_WAVE
