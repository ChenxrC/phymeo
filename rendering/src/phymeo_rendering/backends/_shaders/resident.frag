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
layout(early_fragment_tests) in;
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
layout(set=0,binding=7,std140) uniform Studio { vec4 environment; StudioPanel panels[2]; } studio;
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
#ifndef PR_DIELECTRIC_CAMERA_PASS
layout(location=0) in vec3 worldPosition;
layout(location=1) in vec3 worldNormal;
layout(location=2) in vec3 baseColor;
layout(location=3) in vec2 metalRough;
layout(location=4) flat in uvec2 ids;
layout(location=5) in vec2 meshUV;
layout(location=6) flat in uint textureSlot;
#else
vec3 worldPosition,worldNormal,baseColor;vec2 metalRough,meshUV;uvec2 ids;uint textureSlot;
#endif
layout(set=0,binding=9) uniform sampler2DArray baseColorTextures;
layout(set=0,binding=10,std430) readonly buffer TextureMetadata { uint words[]; } textureData;
layout(location=0) out vec4 rgb;
layout(location=1) out float forwardDepth;
layout(location=2) out uint instanceId;
layout(location=3) out uint valid;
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
#ifdef PR_RESIDENT_FOOTPRINT
vec4 fpSampleNormal(uint slot,vec2 uv,mat2 gradients);
#endif
#ifdef PR_RESIDENT_NORMAL_MAPS
#include "resident_normal.glsl"
#endif
#ifdef PR_RESIDENT_FOOTPRINT
#include "resident_texture_filtering.glsl"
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
#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_INDIRECT) || defined(PR_RESIDENT_DIELECTRIC)
#ifdef PR_RESIDENT_PROGRESSIVE
layout(constant_id=66) const uint PR_PROGRESSIVE_ABI=1u;
struct BounceSurface { vec3 P,N,Ng,V,albedo; float metal,roughness; bool valid; };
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

vec3 encodeSRGB(vec3 linearColor) {
    if (PR_MSAA_COLOR_ABI==1u && PR_MSAA_LINEAR_OUTPUT==1u) return clamp(linearColor,0.0,1.0);
    vec3 x = clamp(linearColor, 0.0, 1.0);
    return mix(12.92*x, 1.055*pow(x, vec3(1.0/2.4))-0.055,
               greaterThan(x, vec3(0.0031308)));
}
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
    forwardDepth = -(u.view*vec4(worldPosition, 1.0)).z;
    instanceId = ids.x;
    valid = 1u;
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
    vec3 albedo=baseColor;
    float surfaceRoughness=metalRough.y;
    if (u.counts.z!=0u && textureSlot!=0xffffffffu) {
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
    }
    vec3 Ng = normalize(worldNormal);
    vec3 V = normalize(u.camera.xyz-worldPosition);
#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_INDIRECT)
    // Evaluate derivatives uniformly, before material/view/receiver branches.
    // This is the rasterized triangle face, independent of smooth vertex Ns.
    vec3 reflectionFace=cross(dFdx(worldPosition),dFdy(worldPosition));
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
    bool shadingFacesView = !mappedNormal || dot(N,V)>0.0;
#else
    if (dot(Ng,V) < 0.0) Ng = -Ng;
    vec3 N = Ng;
    bool shadingFacesView = true;
#endif
#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_INDIRECT)
    if(u.counts.z!=0u && shadingFacesView)
        color+=reflectionDirect(worldPosition,N,Ng,V,albedo,metalRough.x,surfaceRoughness);
    bool reflected=false;vec3 reflectedRadiance=vec3(0.0);
    Instance receiver=scene.instances[ids.y];
#ifdef PR_RESIDENT_REFLECTION
    if(u.counts.z!=0u && shadingFacesView && reflectionFaceValid &&
       receiver.material.x>=.99 && receiver.colorRoughness.w<=.10)
        reflected=residentNearReflection(worldPosition,N,reflectionFace,V,reflectedRadiance);
#endif
    bool indirectActive=false;vec3 diffuseIncoming=vec3(0.0);
#ifdef PR_RESIDENT_INDIRECT
    indirectActive=u.counts.z!=0u && shadingFacesView;
    vec3 f0=mix(vec3(.04),albedo,receiver.material.x);
    vec3 rho=max(vec3(0.0),(1.0-receiver.material.x)*albedo*(1.0-f0));
    if(indirectActive&&reflectionFaceValid&&any(greaterThan(rho,vec3(0.0))))
        diffuseIncoming=residentDiffuseIncoming(worldPosition,N,reflectionFace);
#endif
    if(u.counts.z!=0u && shadingFacesView && (reflected||indirectActive||studio.environment.w!=0.0||residentEnvironmentEnabled()))
        color+=residentStudioRadiance(worldPosition,N,Ng,V,albedo,metalRough.x,surfaceRoughness
#ifdef PR_RESIDENT_REFLECTION
            ,reflected,reflectedRadiance
#endif
#ifdef PR_RESIDENT_INDIRECT
            ,indirectActive,diffuseIncoming
#endif
        );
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
#ifdef PR_RESIDENT_LINEAR
    rgb=vec4(PR_LINEAR_OUTPUT_ABI==1u?color:vec3(0.0),1.0);
#elif defined(PR_RESIDENT_PROGRESSIVE)
    rgb=vec4(PR_PROGRESSIVE_ABI==1u?color:vec3(0.0),1.0);
#else
    rgb = vec4(encodeSRGB(residentDisplayLinear(color*u.options.x,u.options.z)), 1.0);
#endif
}

#endif
