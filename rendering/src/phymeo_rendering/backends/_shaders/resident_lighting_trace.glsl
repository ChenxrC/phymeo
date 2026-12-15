// Consume visible surface jobs. Each job owns a disjoint set of MSAA slots
// and carries the original pixel coordinate for every seeded ray sequence.
layout(local_size_x=64) in;
layout(constant_id=134) const uint PR_LIGHTING_TRACE_ABI=1u;
layout(set=1,binding=24) uniform sampler2DMS surfacePosition;
layout(set=1,binding=25) uniform sampler2DMS surfaceNormal;
layout(set=1,binding=26) uniform sampler2DMS surfaceGeometry;
layout(set=1,binding=27) uniform sampler2DMS surfaceFace;
layout(set=1,binding=28) uniform sampler2DMS surfaceMaterial;
layout(set=1,binding=29,std430) readonly buffer Work { uvec4 bins[4]; uint jobs[]; } work;
struct TraceHit { vec4 base; vec4 diffuse; vec4 specular; vec4 guide; };
layout(set=1,binding=30,std430)
#ifndef PR_LIGHTING_WAVE
writeonly
#endif
buffer Traced { TraceHit hits[]; };
layout(push_constant) uniform TraceOptions {
    uvec4 frame; // z: 0 cold, 1 moving, 2 static, 3 static with glossy refresh
                 // w: phase bit 0, bin 1..2, mode 3..4, lens 5..6, fixed 7, generation 8..29, pair 30, second lens 31
    vec4 jitter;
    mat4 anchorView;
    vec4 anchorIntrinsics;
    uvec4 tile;
} reuse;
vec2 traceCenter;
uint traceCoverage;
#ifdef PR_LIGHTING_CACHE
uint traceRate;
mat2x3 traceSlopes;
vec3 traceEnvN,traceEnvR;
vec2 traceEnvRough;
vec2 traceCell,traceExtent,traceCentroid;
float traceRoughness;
#endif

bool loadSurface(out uint job,out vec3 N,out vec3 Ng,out vec3 face,
                 out vec3 albedo,out float roughness,out vec2 coat) {
    uint bin=(reuse.frame.w>>1u)&3u, ordinal=gl_GlobalInvocationID.x;
    if(PR_LIGHTING_TRACE_ABI!=1u || ordinal>=work.bins[bin].w)return false;
    job=work.jobs[bin*4u*reuse.tile.z*reuse.tile.w+ordinal];
    uint pixel=job>>4u;
#ifdef PR_LIGHTING_WAVE
    pixel&=0x07ffffffu;
#endif
    ivec2 p=ivec2(reuse.tile.xy+uvec2(pixel%reuse.tile.z,pixel/reuse.tile.z));
    traceCenter=vec2(p)+.5;
    int k=findLSB(job&15u);
    vec4 pos=texelFetch(surfacePosition,p,k);
    vec4 normal=texelFetch(surfaceNormal,p,k);
    vec4 geometryNormal=texelFetch(surfaceGeometry,p,k);
    vec4 geometricFace=texelFetch(surfaceFace,p,k);
    vec4 material=texelFetch(surfaceMaterial,p,k);
    worldPosition=pos.xyz;
    ids.y=uint(pos.w)-1u;
    N=normal.xyz; Ng=geometryNormal.xyz; face=geometricFace.xyz;
    traceCoverage=uint(geometricFace.w);
#ifdef PR_LIGHTING_CACHE
    traceRate=traceCoverage>>4u;
    if(traceRate>0u) {
        traceCoverage&=15u;
        vec3 y=floor(Ng/4096.);
        traceSlopes=mat2x3(Ng-y*4096.-2048.,y-2048.)*(1./8192.);
        Ng=N;
        // An occluder may own some slots after the fragment was emitted.
        if((job&15u)!=traceCoverage)traceRate=0u;
    }
#endif
    albedo=material.rgb;
    roughness=normal.w;
    metalRough=vec2(scene.instances[ids.y].material.x,roughness);
    coat=vec2(material.w,geometryNormal.w);
    return true;
}

void storeSurface(uint job,TraceHit hit) {
    uint base=4u*(job>>4u);
    for(uint mask=job&15u;mask!=0u;mask&=mask-1u)
        hits[base+findLSB(mask)]=hit;
}
