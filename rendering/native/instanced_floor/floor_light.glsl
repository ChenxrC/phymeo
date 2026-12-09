// The shadow writer and the lighting pass use the same world-space footprint.
// Project along the rays onto z=0; larger world z is closer to this light.
#ifdef FLOOR_SHADOW_REGION
layout(push_constant) uniform DirectionalShadow {
    layout(offset=64) vec4 region; // centre XY and half extents in metres
} shadowView;
#endif
const vec3 lightVector = vec3(-0.56, -0.40, 1.0);
vec4 lightClip(vec3 p)
{
    vec2 footprint = p.xy - lightVector.xy * p.z;
#ifdef FLOOR_SHADOW_REGION
    vec2 xy = (footprint - shadowView.region.xy) / shadowView.region.zw;
#else
    vec2 xy = footprint / vec2(17.0, 12.0);
#endif
    return vec4(xy, (5.0 - p.z) / 8.0, 1.0);
}
