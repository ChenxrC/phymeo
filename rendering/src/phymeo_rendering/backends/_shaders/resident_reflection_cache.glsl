// Full-coverage jobs own disjoint (lens,pixel) records. A generation may
// be consumed once. Partial or stale packets never extend their own lifetime.
layout(constant_id=140) const uint PR_REFLECTION_CACHE_ABI=1u;
layout(constant_id=143) const uint PR_GLOSSY_VARIANCE_ABI=1u;
layout(constant_id=148) const uint PR_REFLECTION_MOTION_ABI=1u;
bool varianceBudget(){return (PR_LIGHTING_BUDGET&8u)!=0u && PR_GLOSSY_VARIANCE_ABI==1u;}
struct CachedLighting { vec4 base; vec4 diffuse; vec4 specular; vec4 guide; };
layout(set=1,binding=22,std430) readonly buffer PriorLighting { CachedLighting raw[]; } prior;
layout(set=1,binding=23,std430) readonly buffer RigidMotion { mat4 toPrevious[]; } rigid;
layout(set=1,binding=32,std430) buffer ReflectionHistory {
    uvec4 counts; // checked packets, reused packets, checked hits, reused hits
    uvec4 totals; // rays, saved traversals, triangle hits, saved shades
    uvec4 data[];
} reflectionHistory;
uint reflectionOptions(){return (reuse.frame.w>>3u)&3u;}
uint cacheLens(){return (reuse.frame.w>>5u)&3u;}
uint cacheTag(){return (reuse.frame.w&0x3fffffffu)>>8u;}
uint cacheWidth(){return uint(u.camera.w)-32u;}
uint cacheIndex(uvec2 p){
    uint pixel=((cacheLens()-1u)*reuse.frame.y+p.y)*reuse.frame.x+p.x;
    return pixel*(1u+2u*cacheWidth());
}
uint packDirection(vec3 v){
    vec2 p=v.xy/(abs(v.x)+abs(v.y)+abs(v.z));
    if(v.z<0.)p=(1.-abs(p.yx))*mix(vec2(-1.),vec2(1.),greaterThanEqual(p,vec2(0.)));
    return packSnorm2x16(p);
}
vec3 unpackDirection(uint bits){
    vec2 p=unpackSnorm2x16(bits);
    vec3 v=vec3(p,1.-abs(p.x)-abs(p.y));
    v.xy+=mix(vec2(1.),vec2(-1.),greaterThanEqual(v.xy,vec2(0.)))*max(0.,-v.z);
    return normalize(v);
}
bool canReadReflection(uvec2 p,uint slot,uint flags,vec3 N,vec3 V,float rough,vec3 base,float depth){
    if(cacheTag()<=1u || reuse.frame.z!=1u)return false;
    uvec4 key=reflectionHistory.data[cacheIndex(p)];
    if(key.x+1u!=cacheTag() || key.y!=(slot|flags))return false;
    vec3 oldN=unpackDirection(key.z);
    if((N.z<0.)!=(oldN.z<0.) || dot(oldN,N)<.9995 || dot(unpackDirection(key.w),V)<.9998)return false;
    CachedLighting old=prior.raw[p.x+p.y*reuse.frame.x];
    if(old.guide.w<1. || old.specular.w!=float(slot+1u) ||
       abs(old.base.w-depth)>.008*depth || abs(old.diffuse.w-rough)>.025)return false;
    return all(lessThanEqual(abs(old.base.rgb-base),.25*max(vec3(1.e-7),max(abs(old.base.rgb),abs(base)))));
}

// At distance fraction t from the hit, a panel spans t times its extent.
// Clip the interval of t against each of the six slab inequalities. Inflating
// the entire swept box by the full panel size would reject nearby receivers.
bool shadowOverlap(vec3 p,vec3 d,vec3 extent,vec3 lo,vec3 hi,float limit) {
    vec3 a=d+extent,b=d-extent;
    vec3 x=(lo-p)/mix(a,vec3(1e-25),lessThan(abs(a),vec3(1e-25)));
    vec3 y=(hi-p)/mix(b,vec3(1e-25),lessThan(abs(b),vec3(1e-25)));
    vec3 t0=max(mix(vec3(0.),x,greaterThanEqual(a,vec3(0.))),mix(vec3(0.),y,lessThan(b,vec3(0.))));
    vec3 t1=min(mix(vec3(limit),x,lessThan(a,vec3(0.))),mix(vec3(limit),y,greaterThanEqual(b,vec3(0.))));
    return max(t0.x,max(t0.y,t0.z))<=min(t1.x,min(t1.y,t1.z));
}
bool stableHit(uint slot,vec3 point) {
    if(rigid.toPrevious[slot][3].w==0.)return false;
    int n=int(rigid.toPrevious[u.counts.w][0].w);
    for(int k=0;k<n;++k) {
        mat4 box=rigid.toPrevious[u.counts.w+uint(k)];
        vec3 lo=box[0].xyz-u.options.y,hi=box[1].xyz+u.options.y;
        vec3 gap=point-clamp(point,lo,hi);
        // Reject nearby movers even when the sky is the only light.
        if(length(gap)<=box[1].w*4.)return false;
        for(uint j=0u;j<u.counts.x;++j)
            if(shadowOverlap(point,-u.lightDirections[j].xyz,vec3(0.),lo,hi,3.4e38))return false;
        for(int j=0;j<studioPanelCount();++j) {
            StudioPanel light=studio.panels[j];
            if(all(lessThanEqual(light.radiance.rgb,vec3(0.))))continue;
            // Broad panels move a soft penumbra. Permit a one-frame estimate
            // only for small projected motion (< 3% of the narrower radius).
            // Directional lights, nearby blockers and fast movers stay strict.
            float radius=min(length(light.halfU.xyz),length(light.halfV.xyz));
            if(box[1].w*distance(point,light.position.xyz)<.03*radius*length(gap))continue;
            vec3 extent=abs(light.halfU.xyz)+abs(light.halfV.xyz);
            if(shadowOverlap(point,light.position.xyz-point,extent,lo,hi,1.))return false;
        }
    }
    return true;
}

// The diffuse scratch is idle until glossy resolve. Its 16 vec4 records
// per job fit eight (direction,weight) and eight (triangle or RGB) records.
uint capacity();
uint waveBase();
void writeRecord(uint offset,uvec4 value);
uvec4 readRecord(uint offset);
uint glossyRecord(uint ray){
    // With MSAA-addressed jobs, place the same direction from adjacent
    // pixels together. The 32 planes exactly fill 8*capacity() slots.
    if(varianceBudget())ray=(ray&31u)*(capacity()>>2u)+(ray>>5u);
    return waveBase()+21u*capacity()+8u*ray;
}
uint rayBase, lobeStart, historyBase, pendingMask, matchedMask, skyMask, savedQueries, numRays;
// In queue-only mode the header still holds ordinary transport counters.
// No per-ray cache is active. The first aperture owns the motion guides,
// matching the lens that supplies depth, primary ID and camera reprojection.
bool tracksReflection() {
    return PR_REFLECTION_MOTION_ABI==1u && (PR_LIGHTING_BUDGET&192u)!=0u &&
           (reuse.frame.w&0x20000000u)==0u;
}
uint motionIndex(uint phase) {
    uvec2 p=uvec2(traceCenter);
    return 2u*((phase*reuse.frame.y+p.y)*reuse.frame.x+p.x);
}
vec3 previousCameraPoint(vec3 p,uint slot,vec4 oldK,float point) {
    vec3 v=mat3(u.view)*p+point*u.view[3].xyz;
    vec2 uv=v.xy*vec2(1,-1)*u.intrinsics.xy-v.z*u.intrinsics.zw;
    vec3 q=(rigid.toPrevious[slot]*vec4(uv,-v.z,point)).xyz;
    return vec3((q.xy-oldK.zw*q.z)*vec2(1,-1)/oldK.xy,-q.z);
}
vec2 imagePoint(vec3 p,vec4 k) {
    return p.xy*vec2(-1,1)*k.xy/p.z+k.zw;
}
// Each entry owns one lobe. Keep the sampled object even for an uncertain
// return so that a change of visibility cannot be mistaken for stable sky.
// x = dense hit ID + 1, confidence, 4-bit support and lobe roughness.
// y = backward motion.
// z = log2(current,previous) virtual range. w = log2(previous plane depth)
// and the absolute contribution of this layer to the signed reflection.
uvec4 reflectionGuide(uint receiver,vec3 P,vec3 N,vec3 face,float roughness,
                      uint first,int count,vec3 contribution) {
    uint id=0u;
    float vote=0.,total=0.;
    // A weighted majority exists only for a coherent angular packet.
    // Vote by visibility, not radiance. One firefly must never choose motion.
    for(int i=0;i<count;++i) {
        uint addr=glossyRecord(first+uint(i));
        float w=uintBitsToFloat(readRecord(addr).w);
        total+=abs(w);
        if(w<=0.)continue;
        uint key=readRecord(addr+4u).w&65535u;
        if(id==key)vote+=w;
        else if(vote>w)vote-=w;
        else {id=key;vote=w-vote;}
    }
    if(id==0u || id>u.counts.w)return uvec4(0);
    vec3 m=abs(contribution);
    float energy=min(65504.,max(m.x,max(m.y,m.z)));
    uint width=uint(round(clamp(roughness*30.,0.,15.)));
    uvec4 outGuide=uvec4(id|(width<<28u),0u,0u,packHalf2x16(vec2(0.,energy)));
    if(roughness>.48 || dot(face,N)<.96 || vote<=0.)return outGuide;
    vec3 displacement=vec3(0.);
    float weight=0.,squared=0.,flux=0.,maxFlux=0.;
    int supporting=0;
    for(int i=0;i<count;++i) {
        uint addr=glossyRecord(first+uint(i));
        vec4 ray=uintBitsToFloat(readRecord(addr));
        if(ray.w<=0.)continue;
        uvec4 hit=readRecord(addr+4u);
        if((hit.w&65535u)!=id)continue;
        float distanceToHit=unpackHalf2x16(hit.w).y;
        if(!(distanceToHit>0. && distanceToHit<=65504.))continue;
        displacement+=ray.w*distanceToHit*ray.xyz;
        squared+=ray.w*distanceToHit*distanceToHit;
        weight+=ray.w;
        vec3 rgb=uintBitsToFloat(hit.xyz);
        float f=ray.w*max(rgb.x,max(rgb.y,rgb.z));
        flux+=f;maxFlux=max(maxFlux,f);
        ++supporting;
    }
    float support=weight/max(1e-8,total);
    outGuide.x|=uint(round(15.*clamp(support,0.,1.)))<<24u;
    if(supporting<2 || support<.6)return outGuide;
    displacement/=weight;
    float spread=max(0.,1.-dot(displacement,displacement)/max(squared/weight,1.e-18));
    float confidence=support*(1.-smoothstep(.01,.18,spread))*
        (1.-smoothstep(.72,.98,maxFlux/max(flux,1.e-12)))*(1.-smoothstep(.22,.48,roughness));
    if(confidence<.12)return outGuide;
    vec3 H=P+face*u.options.y+displacement;
    vec3 image=(u.view*vec4(H-2.*N*dot(H-P,N),1.)).xyz;
    if(!(image.z<0.))return outGuide;
    vec4 oldK=rigid.toPrevious[u.counts.w][0];
    vec3 prevP=previousCameraPoint(P,receiver,oldK,1.);
    vec3 prevN=normalize(previousCameraPoint(N,receiver,oldK,0.));
    vec3 prevH=previousCameraPoint(H,id-1u,oldK,1.);
    vec3 virtualPoint=prevH-2.*prevN*dot(prevH-prevP,prevN);
    float den=dot(virtualPoint,prevN);
    if(!(virtualPoint.z<0. && den<0.))return outGuide;
    float fraction=dot(prevP,prevN)/den;
    if(!(fraction>0. && fraction<1.))return outGuide;
    // Subtract the *same hit's* current virtual projection. Subtracting
    // the pixel center here would turn GGX scattering into apparent motion.
    vec2 delta=imagePoint(virtualPoint,oldK)-imagePoint(image,u.intrinsics);
    if(!all(lessThan(abs(delta),vec2(65504.))))return outGuide;
    vec2 target=traceCenter+delta;
    vec3 ray=vec3((target-oldK.zw)*vec2(1,-1)/oldK.xy,-1.);
    float depth=dot(prevP,prevN)/dot(ray,prevN);
    if(!(depth>0. && depth<1.e30))return outGuide;
    outGuide.x|=uint(round(255.*confidence))<<16u;
    outGuide.y=packHalf2x16(delta);
    outGuide.z=packHalf2x16(log2(vec2(length(image),length(virtualPoint))));
    outGuide.w=packHalf2x16(vec2(log2(depth),energy));
    return outGuide;
}
bool checkHistory,fixedReceiver;
// Fixed lenses need only test movers. For jitter or camera moves revalidate
// against current bounds of the entire scene, including the receiver itself.
bool clearRay(vec3 origin,vec3 L,bool fixedLens) {
    int col=fixedLens?0:2;
    int n=int(rigid.toPrevious[u.counts.w][col].w);
    vec3 inv=1./mix(L,vec3(1e-25),lessThan(abs(L),vec3(1e-25)));
    for(int k=0;k<n;++k) {
        mat4 box=rigid.toPrevious[u.counts.w+uint(k)];
        vec3 a=(box[col].xyz-origin)*inv,b=(box[col+1].xyz-origin)*inv;
        vec3 lo=min(a,b),hi=max(a,b);
        if(max(0.,max(lo.x,max(lo.y,lo.z)))<=min(hi.x,min(hi.y,hi.z)))return false;
    }
    return true;
}
void enqueueReflection(vec3 P,vec3 face,vec3 L,int i,float weight) {
    uint r=lobeStart+uint(i);
    uint addr=glossyRecord(rayBase+r);
    uvec4 record=uvec4(0);
    if(weight>0. && dot(face,L)>0.) {
        ++numRays;
        if(checkHistory && (reflectionOptions()&1u)!=0u && reflectionHistory.data[historyBase+r].x==0xffffffffu &&
           clearRay(P+face*u.options.y,L,fixedReceiver)) {
            ++savedQueries;
            skyMask|=1u<<r;
            weight=-weight;
        } else if(residentIntersection(P,face,L,record)) {
            pendingMask|=1u<<r;
            if(checkHistory) {
                uvec4 e=reflectionHistory.data[historyBase+r];
                vec2 q=unpackUnorm2x16(e.z)-uintBitsToFloat(record.zw);
                if(e.x!=0xffffffffu && (e.x&65535u)==record.x+1u && e.y==record.y && dot(q,q)<.000256 &&
                   stableHit(record.x,P+face*u.options.y+cacheHitDistance*L))matchedMask|=1u<<r;
            }
        } else {
            skyMask|=1u<<r;
            weight=-weight;
        }
    }
    // Negative weights denote current sky, zeroes are outside the lobe.
    writeRecord(addr,uvec4(floatBitsToUint(L),floatBitsToUint(weight)));
    writeRecord(addr+4u,record);
}
uint packetCount(uint pixel);
void gatherPacket(uint first,int count,out float sum,out float covered,out vec3 incoming) {
    sum=0.;covered=0.;incoming=vec3(0.);
    for(int i=0;i<count;++i){
        uint addr=glossyRecord(first+uint(i));
        float w=uintBitsToFloat(readRecord(addr).w);
        sum+=abs(w);
        if(w>0.) {
            incoming+=w*uintBitsToFloat(readRecord(addr+4u).xyz);
            covered+=w;
        }
    }
}
// A mixed pixel will lose its reconstruction guide after MSAA resolve.
// Limit the influence of a single angular outlier within its own surface,
// only for rough returns. Preserve supported glints and blocked sky.
vec3 robustEdgeReturn(vec3 delta,float roughness,vec3 base,int count) {
    vec3 positive=max(delta,vec3(0.));
    float peak=max(positive.x,max(positive.y,positive.z));
    float knee=.12*max(base.x,max(base.y,base.z));
    if(roughness<.20 || knee<=0. || peak<=knee)return delta;
    float total=0.,largest=0.;
    for(int i=0;i<count;i++){
        uint addr=glossyRecord(rayBase+lobeStart+uint(i));
        float w=uintBitsToFloat(readRecord(addr).w);
        if(w<=0.)continue;
        vec3 light=uintBitsToFloat(readRecord(addr+4u).xyz);
        float flux=w*max(light.x,max(light.y,light.z));
        total+=flux;
        largest=max(largest,flux);
    }
    float unsupported=smoothstep(.70,.95,largest/max(total,1e-12));
    float excess=1.-knee/peak;
    return delta-positive*(unsupported*excess*excess);
}
bool resolveReflection(vec3 N,vec3 V,float roughness,int count,out vec3 incoming) {
    float sum,covered;
    gatherPacket(rayBase+lobeStart,count,sum,covered,incoming);
    // Neighbouring VNDF packets on a smooth receiver sample nearly the
    // same incident field. Pool rays before applying the receiver's own
    // BRDF and environment, without mixing albedo or history colours.
    bool pair=(reuse.frame.w&0x40000000u)!=0u;
    bool boundary=traceCoverage!=15u && pairedTransport() && pair;
    if(varianceBudget() && reuse.frame.z==1u && waveStage==7u && sum>0. &&
       (traceCoverage==15u || boundary) && roughness>=.20) {
        uint pixel=rayBase>>5u, sampleIndex=(rayBase>>3u)&3u;
        uint source=boundary?1u:packetCount(pixel);
        if(source!=0u) {
            uvec2 local=uvec2(pixel%reuse.tile.z,pixel/reuse.tile.z);
            vec4 pos=texelFetch(surfacePosition,ivec2(traceCenter),int(sampleIndex));
            vec3 face=texelFetch(surfaceFace,ivec2(traceCenter),int(sampleIndex)).xyz;
            float depth=hits[4u*pixel+sampleIndex].base.w;
            // Normalize each packet first. Switching 2/4/8 samples changes
            // the precision of its estimate, never its spatial weight.
            vec4 pooled=vec4(0.);
            float used=0.;
            // Paired apertures already integrate two independent views.
            // Use the four axes per lens; include diagonals for a single view.
            int neighbors=pair?4:8;
            for(int j=0;j<neighbors;j++) {
                // Leave a pixel between correlated packets. A 3x3 edge
                // detector must not confuse a shared return with a line.
                int x=(j&1)==0?1:-1;
                ivec2 axis=j<2?ivec2(x,0):ivec2(0,x);
                ivec2 offset=j<4?axis*(boundary?1:2):ivec2(2*x,j<6?-2:2);
                uvec2 q=uvec2(ivec2(local)+offset);
                if(any(greaterThanEqual(q,reuse.tile.zw)))continue;
                uint next=q.y*reuse.tile.z+q.x;
                uint k=next*4u;
                // A sky lane has no primary job; never read its scratch.
                if(hits[k].guide.w==0.)continue;
                uint packet=packetCount(next);
                if(packet==0u || (lobeStart!=0u && (packet&16u)==0u))continue;
                ivec2 nearPixel=ivec2(q+reuse.tile.xy);
                vec4 other=texelFetch(surfacePosition,nearPixel,0);
                vec4 mid=texelFetch(surfacePosition,(nearPixel+ivec2(traceCenter))/2,0);
                vec3 step=other.xyz-pos.xyz;
                if(other.w!=pos.w || abs(dot(step,face))>.025*length(step) ||
                   (!boundary && (mid.w!=pos.w || distance(mid.xyz,.5*(other.xyz+pos.xyz))>.15*length(step))) ||
                   abs(hits[k].base.w-depth)>.01*depth ||
                   dot(N,hits[k].guide.xyz)<.9995)continue;
                float r=lobeStart==0u?hits[k].diffuse.w:texelFetch(surfaceGeometry,nearPixel,0).w;
                if(abs(r-roughness)>.09)continue;
                uint samples=packet&15u;
                float total,visibility;
                vec3 light;
                gatherPacket(32u*next+(lobeStart==0u?0u:samples),int(samples),total,visibility,light);
                if(total>0.) {
                    pooled+=vec4(light,visibility)/total;
                    used+=1.;
                }
            }
            // Fixed pair weights for full coverage. Missing neighbors keep
            // their share at the center. Edge lanes have one-sided support.
            if(used>0.) {
                float divisor=boundary?1.+used:1.+float(neighbors);
                vec4 value=(vec4(incoming,covered)*((divisor-used)/sum)+pooled)/divisor;
                incoming=value.rgb;covered=min(1.,value.a);sum=1.;
            }
        }
    }
    if(covered==0.)return false;
    vec3 env=residentEnvironmentEnabled()?residentEnvironmentSpecular(reflect(-V,N),roughness):studio.environment.rgb;
    incoming=(incoming+env*(sum-covered))/sum;
    return true;
}
