// Fragment-stage reuse of the previous lens-resolved, pre-filter transport.
// The current spatial scratch still holds that image until rasterization ends.
layout(constant_id=129) const uint PR_LIGHTING_REUSE_ABI=1u;
#ifndef PR_LIGHTING_CACHE
struct CachedLighting { vec4 base; vec4 diffuse; vec4 specular; vec4 guide; };
layout(set=1,binding=22,std430) readonly buffer PriorLighting { CachedLighting raw[]; } prior;
layout(set=1,binding=23,std430) readonly buffer RigidMotion { mat4 toPrevious[]; } rigid;
#endif
#ifndef PR_LIGHTING_TRACE
layout(push_constant) uniform Reuse {
    uvec4 frame; // extent, path mask (0 off, 1 diffuse, 2 both), refresh phase
    vec4 jitter;
    mat4 anchorView;
    vec4 anchorIntrinsics;
} reuse;
#endif

vec3 lightingReference(vec3 P,vec3 N,vec3 Ng,vec3 V,vec3 albedo,float metal,float roughness,
                       inout PanelVisibility panels,bool coat,out vec3 response) {
    LightingDeltas weights;
    vec3 direct=reflectionDirect(P,N,Ng,V,albedo,metal,roughness);
    direct+=residentStudioRadiance(P,N,Ng,V,albedo,metal,roughness,
        false,vec3(0.),false,vec3(0.),weights,panels,coat);
    response=weights.reflection;
    return direct;
}

vec3 reflectionDelta(vec3 response,vec3 incoming,vec3 N,vec3 V,float roughness) {
    vec3 env=residentEnvironmentEnabled() ? residentEnvironmentSpecular(reflect(-V,N),roughness)
                                          : studio.environment.rgb;
    return response*(incoming-env);
}

#ifdef PR_LIGHTING_CACHE
// After the first lens has resolved, its raw transport is readable until the
// second lens resolves each tile. Never read a neighboring tile here.
layout(set=1,binding=33,std430) readonly buffer ApertureLighting { CachedLighting raw[]; } aperture;
bool lookupAperture(vec3 normal,float roughness,vec3 base,out vec3 delta) {
    if((PR_DIFFUSE_MODE&2u)==0u || (reuse.frame.w&0x80000000u)==0u ||
       traceCoverage!=15u)return false;
    vec3 a=(reuse.anchorView*vec4(worldPosition,1.)).xyz;
    if(!(a.z<0.))return false;
    vec2 tap=a.xy*vec2(1.,-1.)/(-a.z)*reuse.anchorIntrinsics.xy+reuse.anchorIntrinsics.zw;
    if(any(isnan(tap)) || any(isinf(tap)))return false;
    vec2 offset=abs(tap-traceCenter);
    // Prefer the matching stratified seed. A wider baseline can select a
    // different seed only on a nearby, reprojected surface in this tile.
    uvec2 p=uvec2(traceCenter);
    if(any(greaterThan(offset,vec2(.75)))) {
        if((PR_DIFFUSE_MODE&4u)==0u || any(greaterThan(offset,vec2(3.5))) ||
           any(lessThan(tap,vec2(reuse.tile.xy))) ||
           any(greaterThanEqual(tap,vec2(reuse.tile.xy+reuse.tile.zw))))return false;
        // Never carry a neighbor's illumination across a disocclusion.
        CachedLighting center=aperture.raw[p.y*reuse.frame.x+p.x];
        if(center.guide.w!=1. || center.specular.w!=float(ids.y+1u) ||
           dot(center.guide.xyz,normal)<.98)return false;
        p=uvec2(tap);
    }
    CachedLighting old=aperture.raw[p.y*reuse.frame.x+p.x];
    if(!(old.guide.w==1. && old.specular.w==float(ids.y+1u) &&
         abs(old.base.w+a.z)<.004*(-a.z) && dot(old.guide.xyz,normal)>.995 &&
         abs(old.diffuse.w-roughness)<.025))return false;
    vec3 scale=max(max(abs(base),abs(old.base.rgb)),vec3(1.e-7));
    if(any(greaterThan(abs(base-old.base.rgb),.12*scale)))return false;
    delta=old.diffuse.rgb;
    return true;
}
#endif

bool lookupLighting(vec3 normal,float roughness,vec3 base,bool hasDiffuse,inout LightingDeltas deltas) {
    if(PR_LIGHTING_REUSE_ABI!=1u || reuse.frame.z==0u ||
       (reuse.frame.z!=2u && !hasDiffuse)) return false;
    // Alternate coherent groups instead of diverging every other lane.
#ifdef PR_LIGHTING_TRACE
    vec2 center=traceCenter;
    uint coverage=traceCoverage;
#else
    vec2 center=gl_FragCoord.xy;
    uint coverage=uint(gl_SampleMaskIn[0])&15u;
#endif
    uvec2 pixel=uvec2(center);
    if((((pixel.x>>4u)^(pixel.y>>4u)^reuse.frame.w)&1u)==0u)return false;
#ifdef PR_LIGHTING_CACHE
    // Identical camera arrays, geometry and lights. The prior is a resolved
    // lens average. Reuse it at the same pixel for every lens or none of them.
    // Projecting just the first lens can otherwise change aperture weights.
    if((PR_DIFFUSE_MODE&2u)!=0u && reuse.frame.z>=2u) {
        CachedLighting resolved=prior.raw[pixel.x+pixel.y*reuse.frame.x];
        if(resolved.guide.w!=1. || resolved.specular.w!=float(ids.y+1u))return false;
        deltas.diffuse=resolved.diffuse.rgb;
        if(reuse.frame.z==2u)deltas.reflection=resolved.specular.rgb;
        return true;
    }
#endif
    if(coverage!=15u)return false;
    // Every aperture view uses the first lens's coordinates for motion.
    vec3 view=(reuse.anchorView*vec4(worldPosition,1.)).xyz;
    vec2 uv=view.xy*vec2(1.,-1.)*reuse.anchorIntrinsics.xy-view.z*reuse.anchorIntrinsics.zw;
    vec4 h=rigid.toPrevious[ids.y]*vec4(uv,-view.z,1.);
    if(!(h.z>0.) || !(view.z<0.) || any(isinf(h.xyz)) || any(isnan(h.xyz))) return false;
    vec2 projected=h.xy/h.z;
    // Keep pixel-seeded directions aligned under subpixel AA jitter. Bound
    // both nominal motion and the distance to the actual jittered sample.
    vec2 nominal=projected+reuse.jitter.xy-reuse.jitter.zw;
    if(any(greaterThan(abs(nominal-center),vec2(2.))) ||
       any(lessThan(nominal,vec2(0.))) || any(greaterThanEqual(nominal,vec2(reuse.frame.xy)))) return false;
    uvec2 tap=uvec2(nominal);
    float radius=.75;
#ifdef PR_LIGHTING_CACHE
    // Jitter can move a sample by a whole pixel even on a stationary surface.
    // Relax this gate only for subpixel nominal motion on the same pixel.
    if((PR_DIFFUSE_MODE&4u)!=0u && reuse.frame.z==1u &&
       all(lessThan(abs(nominal-center),vec2(.25))))radius=1.05;
#endif
    if(any(greaterThan(abs(projected-vec2(tap)-.5),vec2(radius)))) return false;
    CachedLighting old=prior.raw[tap.x+tap.y*reuse.frame.x];
    // Reject mixed guides (0) and any previously reused lens (2). An
    // explicit age check survives motion across refresh-group boundaries.
    if(!(old.guide.w==1. && old.specular.w==float(ids.y+1u) &&
         abs(old.base.w-h.z)<=.005*h.z && dot(normal,old.guide.xyz)>.995 &&
         abs(old.diffuse.w-roughness)<=.025)) return false;
    // Re-evaluate moving shadows even on a stationary receiver.
    vec3 scale=max(max(abs(base),abs(old.base.rgb)),vec3(1.e-7));
    if(any(greaterThan(abs(base-old.base.rgb),.10*scale)))return false;
    deltas.diffuse=old.diffuse.rgb;
    if(reuse.frame.z==2u)deltas.reflection=old.specular.rgb;
    return true;
}
