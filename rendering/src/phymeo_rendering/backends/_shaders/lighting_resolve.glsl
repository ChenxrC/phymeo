// Resolve radiance, never IDs, and accumulate the entire lens on device.
// The queued and fragment paths use exactly the same sample order and guides.
layout(local_size_x=8,local_size_y=8) in;
struct Pixel { vec4 base; vec4 diffuse; vec4 specular; vec4 guide; };
layout(std430,binding=4) buffer Current { Pixel current[]; };
layout(push_constant) uniform Options {
    uvec4 frame; vec4 strengths; vec4 jitter; uvec4 tile;
} pc;

#ifdef PR_QUEUED_SAMPLES
layout(std430,binding=12) readonly buffer Samples { Pixel hits[]; };
Pixel loadSample(uvec2 local,int i) {
    return hits[4u*(local.y*pc.tile.z+local.x)+uint(i)];
}
#else
layout(binding=0) uniform sampler2DMS referenceDepth;
layout(binding=1) uniform sampler2DMS diffuseRoughness;
layout(binding=2) uniform sampler2DMS reflectionSlot;
layout(binding=3) uniform sampler2DMS normalCoverage;
Pixel loadSample(uvec2 local,int i) {
    ivec2 xy=ivec2(local+pc.tile.xy);
    return Pixel(texelFetch(referenceDepth,xy,i),texelFetch(diffuseRoughness,xy,i),
                 texelFetch(reflectionSlot,xy,i),texelFetch(normalCoverage,xy,i));
}
#endif

void main() {
#ifdef PR_QUEUED_SAMPLES
    if(PR_LIGHTING_QUEUE_RESOLVE_ABI!=1u)return;
#else
    if(PR_LIGHTING_ACCUMULATE_ABI!=1u)return;
#endif
    uvec2 local=gl_GlobalInvocationID.xy;
    if(any(greaterThanEqual(local,pc.tile.zw)))return;
    uvec2 xy=local+pc.tile.xy;
    uint index=xy.y*pc.frame.x+xy.x;
    Pixel p=loadSample(local,0);
    for(int i=1;i<4;++i) {
        Pixel tap=loadSample(local,i);
        if(tap.specular.w!=p.specular.w || tap.guide.w==0. ||
           abs(tap.base.w-p.base.w)>max(0.0001,p.base.w*0.015)) p.guide.w=0.;
        // A bevel can cover multiple normals at one depth on the same
        // rigid surface. Resolve the footprint direction, not an arbitrary
        // sample normal. Opposing normals and mixed instances stay invalid.
#if defined(PR_RESIDENT_REUSE) || defined(PR_QUEUED_SAMPLES)
        if(p.guide.w>0.)p.guide.w=max(p.guide.w,tap.guide.w);
#endif
        p.guide.xyz+=tap.guide.xyz;
        p.base.xyz+=tap.base.xyz;
        p.diffuse.xyz+=tap.diffuse.xyz;
        p.specular.xyz+=tap.specular.xyz;
    }
    float length2=dot(p.guide.xyz,p.guide.xyz);
    if(length2>4.) p.guide.xyz*=inversesqrt(length2);
    else p.guide.w=0.;
    p.base.xyz*=0.25; p.diffuse.xyz*=0.25; p.specular.xyz*=0.25;
#if defined(PR_RESIDENT_REUSE) && !defined(PR_QUEUED_SAMPLES)
    if(PR_LIGHTING_RESOLVE_REUSE_ABI!=1u)p.guide.w=0.;
#endif
    // Keep the first lens's guide space for reprojection. Mark boundaries
    // exposed by aperture motion unreliable instead of smearing across them.
    if(pc.strengths.w>0.) {
        Pixel prev=current[index];
        float a=1./(1.+pc.strengths.w);
        prev.base.xyz=mix(prev.base.xyz,p.base.xyz,a);
        prev.diffuse.xyz=mix(prev.diffuse.xyz,p.diffuse.xyz,a);
        prev.specular.xyz=mix(prev.specular.xyz,p.specular.xyz,a);
        if(prev.specular.w!=p.specular.w || p.guide.w==0.) prev.guide.w=0.;
#if defined(PR_RESIDENT_REUSE) || defined(PR_QUEUED_SAMPLES)
        // A half-stratum set (3) cannot be read by the next lens or frame.
        // Only a matching complementary pair may publish fresh history (1).
        if(prev.guide.w==3. && p.guide.w==3.)prev.guide.w=1.;
        else if(prev.guide.w>0.)prev.guide.w=max(prev.guide.w,p.guide.w);
#endif
        p=prev;
    }
    current[index]=p;
}
