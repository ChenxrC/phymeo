#version 450
#extension GL_GOOGLE_include_directive : require
layout(set=0,binding=1,std140) uniform Parameters {
    mat4 view; vec4 intrinsics; vec4 clipping; vec4 camera;
    vec4 lightDirections[4]; vec4 lightColors[4]; uvec4 counts; vec4 options;
} u;
#include "resident_environment.glsl"
layout(location=0) out vec4 rgb;
#ifdef PR_LIGHTING_MRT
layout(constant_id=126) const uint PR_LIGHTING_SKY_ABI=1u;
layout(location=1) out vec4 diffuseRoughness;
layout(location=2) out vec4 reflectionSlot;
layout(location=3) out vec4 normalCoverage;
#ifdef PR_LIGHTING_VISIBILITY
layout(constant_id=135) const uint PR_LIGHTING_VISIBILITY_SKY_ABI=1u;
layout(location=4) out vec4 surfaceMaterial;
#endif
#endif
#include "resident_display.glsl"
#include "resident_msaa.glsl"
vec3 encodeSky(vec3 linearColor) {
    if (PR_MSAA_COLOR_ABI==1u && PR_MSAA_LINEAR_OUTPUT==1u) return clamp(linearColor,0.0,1.0);
    vec3 x=clamp(linearColor,0.0,1.0);
    return mix(12.92*x,1.055*pow(x,vec3(1.0/2.4))-0.055,greaterThan(x,vec3(0.0031308)));
}
#ifdef PR_RESIDENT_LINEAR
layout(constant_id=76) const uint PR_LINEAR_OUTPUT_ABI=1u;
#endif
#ifdef PR_RESIDENT_PROGRESSIVE
layout(constant_id=66) const uint PR_PROGRESSIVE_ABI=1u;
#endif
void main() {
    // Pixel centers and off-axis principal point use the same camera convention
    // as resident.vert: camera forward -Z, up +Y, image rows downwards.
    vec2 sensor=(gl_FragCoord.xy-u.intrinsics.zw)/u.intrinsics.xy;
    vec3 ray=transpose(mat3(u.view))*normalize(vec3(sensor.x,-sensor.y,-1.0));
    vec3 radiance=textureLod(environmentCube,ray.xzy,0.0).rgb;
    // Reading enabled makes a mismatched sky UBO visible to interface checks.
#ifdef PR_LIGHTING_MRT
    rgb=vec4(PR_LIGHTING_SKY_ABI==1u&&residentEnvironmentEnabled()?radiance:vec3(0.0),0.0);
    diffuseRoughness=vec4(0.0); reflectionSlot=vec4(0.0); normalCoverage=vec4(0.0);
#ifdef PR_LIGHTING_VISIBILITY
    surfaceMaterial=vec4(PR_LIGHTING_VISIBILITY_SKY_ABI==1u ? 0. : 1.);
#endif
#elif defined(PR_RESIDENT_LINEAR)
    rgb=vec4(PR_LINEAR_OUTPUT_ABI==1u&&residentEnvironmentEnabled()?radiance:vec3(0.0),1.0);
#elif defined(PR_RESIDENT_PROGRESSIVE)
    rgb=vec4(PR_PROGRESSIVE_ABI==1u&&residentEnvironmentEnabled()?radiance:vec3(0.0),1.0);
#else
    rgb=vec4(encodeSky(residentDisplayLinear((residentEnvironmentEnabled()?radiance:vec3(0.0))*u.options.x,u.options.z)),1.0);
#endif
}
