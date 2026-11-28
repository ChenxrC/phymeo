// Optional bounded whole-shadow recovery for hardware candidate t misordering.
// Conditional binary64 arithmetic profile, with the same finite-conformance
// scope as the interval predicate. Normal successful RT paths remain unchanged.
layout(constant_id=87) const uint PR_DIELECTRIC_SHADOW_PRECISION_ABI=2u;
const uint DSP_RAYS=16u,DSP_TRIANGLES=65536u,DSP_HITS=64u,DSP_NODES=16384u;
// 0=proved miss, 1=proved in triangle and range, 2=unresolved.
uint dspIntersect(vec3 O,vec3 D,double maximum,mat4 world,vec3 a,vec3 b,vec3 c,
                  out dvec2 distance,out bool entering){
    distance=dvec2(0.0);entering=false;
    if(!dcInput(O)||!dcInput(D)||!dcInput(a)||!dcInput(b)||!dcInput(c))return 2u;
    for(uint k=0u;k<4u;++k)if(!dcInput(world[k].xyz))return 2u;
    DcVector p0=dcAffine(world,a),e1=dcMinus(dcAffine(world,b),p0),e2=dcMinus(dcAffine(world,c),p0);
    DcVector direction=dcVector(D),offset=dcMinus(dcVector(O),p0),p=dcCross(direction,e2),q=dcCross(offset,e1);
    DcInterval det=dcDot(e1,p),u=dcDot(offset,p),v=dcDot(direction,q),w=dcSub(dcSub(det,u),v),numerator=dcDot(e2,q);
    if(!dcFinite(det)||!dcFinite(u)||!dcFinite(v)||!dcFinite(w)||!dcFinite(numerator))return 2u;
    // Mixed edge signs exclude the triangle regardless of determinant sign.
    bool positive=u.low>0.0lf||v.low>0.0lf||w.low>0.0lf;
    bool negative=u.high<0.0lf||v.high<0.0lf||w.high<0.0lf;
    if(positive&&negative)return 0u;
    DcInterval segment=dcMul(det,DcInterval(0.0lf,maximum));
    if(numerator.high<segment.low||numerator.low>segment.high)return 0u;
    if(det.low>0.0lf){
        if(u.high<0.0lf||v.high<0.0lf||w.high<0.0lf)return 0u;
        if(u.low<=0.0lf||v.low<=0.0lf||w.low<=0.0lf)return 2u;
        entering=true;
    }else if(det.high<0.0lf){
        if(u.low>0.0lf||v.low>0.0lf||w.low>0.0lf)return 0u;
        if(u.high>=0.0lf||v.high>=0.0lf||w.high>=0.0lf)return 2u;
    }else return 2u;
    DcInterval t=dcDiv(numerator,det);
    if(!dcFinite(t))return 2u;
    if(t.high<=0.0lf||t.low>=maximum)return 0u;
    if(t.low<=0.0lf||t.high>=maximum)return 2u;
    distance=dvec2(t.low,t.high);return 1u;
}
vec3 dspFace(uint slot,uint primitive){
    Instance instance=scene.instances[slot];Mesh mesh=assets.meshes[instance.binding.x];uint first=mesh.range.z+3u*primitive;
    uvec3 vi=mesh.range.x+uvec3(topology.indices[first],topology.indices[first+1u],topology.indices[first+2u]);
    vec3 a=geometry.vertices[vi.x].position.xyz;
    vec3 e1=mat3(motion.transforms[slot].world)*(geometry.vertices[vi.y].position.xyz-a);
    vec3 e2=mat3(motion.transforms[slot].world)*(geometry.vertices[vi.z].position.xyz-a);
    vec3 normal=cross(e1,e2);float scale=max(abs(normal.x),max(abs(normal.y),abs(normal.z)));
    if(scale<=0.0||isnan(scale)||isinf(scale)){dielectricFail(8u);return vec3(0.0);}
    return normalize(normal/scale);
}
vec3 dspFailure(uint counter,uint flag,uint tested,uint count){
    dielectricCount(19u,tested);dielectricCount(20u,count);dielectricCount(counter,1u);dielectricFail(flag);return vec3(0.0);
}
vec3 dspFinish(vec3 value){dielectricCount(23u,1u);return value;}
vec3 dielectricShadowPrecision(vec3 O,vec3 D,float maximum,uint initialStack[8],uint initialDepth){
    if(PR_DIELECTRIC_SHADOW_PRECISION_ABI!=2u){dielectricFail(8u);return vec3(0.0);}
    // One hardware atomic claims a disjoint bounded scratch region. No retry.
    uint request=atomicAdd(dielectricStatus.words[18],1u);
    if(request==0xffffffffu)dielectricFail(32u);
    if(request>=DSP_RAYS)return dspFailure(21u,128u,0u,0u);
    // Validate storage bits before any promotion or BVH culling. A box-only
    // miss must not publish results outside the declared conversion profile.
    if(!dcInput(O)||!dcInput(D))return dspFailure(22u,256u,0u,0u);
    uint base=request*DSP_HITS,tested=0u,count=0u;
    uint nodes=0u;DmpRay ray=dmpRay(O,D,0.0lf,double(maximum));
    for(uint slot=0u;slot<dielectric.limits.y;++slot){
        Mesh mesh=assets.meshes[scene.instances[slot].binding.x];mat4 world=motion.transforms[slot].world;
        uint nodeIndex=mesh.bvh.x,end=nodeIndex+mesh.bvh.y;
        for(uint visited=0u;visited<mesh.bvh.y&&nodeIndex<end;++visited){
            if(nodes>=DSP_NODES){dielectricCount(32u,nodes);return dspFailure(21u,128u,tested,count);}++nodes;
            Node node=tree.nodes[nodeIndex];double entry;
            // Only a proved world-box miss is culled. All eligible interfaces
            // in the original full segment are still collected and sorted.
            if(!dmpBox(ray,node,world,double(maximum),entry)){nodeIndex=node.data.z;continue;}
            if(node.data.y==0u){++nodeIndex;continue;}
            for(uint index=0u;index<node.data.y;++index){
                if(tested>=DSP_TRIANGLES){dielectricCount(32u,nodes);return dspFailure(21u,128u,tested,count);}++tested;
                uint global=node.data.x+index,primitive=global-mesh.range.z/3u,first=3u*global;
                uvec3 vi=mesh.range.x+uvec3(topology.indices[first],topology.indices[first+1u],topology.indices[first+2u]);
                dvec2 distance;bool entering;
                uint found=dspIntersect(O,D,double(maximum),world,geometry.vertices[vi.x].position.xyz,geometry.vertices[vi.y].position.xyz,geometry.vertices[vi.z].position.xyz,distance,entering);
                if(found==2u){dielectricCount(32u,nodes);return dspFailure(22u,256u,tested,count);}
                if(found==0u)continue;
                if(count>=DSP_HITS){dielectricCount(32u,nodes);return dspFailure(21u,128u,tested,count);}
                precise double value=(distance.x+distance.y)*0.5lf;
                dielectricStatus.shadowHits[base+count]=DielectricPrecisionHit(distance,value,uvec2(slot|(entering?0x80000000u:0u),primitive));++count;
            }
            nodeIndex=node.data.z;
        }
    }
    dielectricCount(32u,nodes);
    dielectricCount(19u,tested);dielectricCount(20u,count);memoryBarrierBuffer();
    // Bounded insertion sort; reject intervals whose order cannot be resolved.
    for(uint i=1u;i<count;++i){
        DielectricPrecisionHit key=dielectricStatus.shadowHits[base+i];uint j=i;
        for(uint k=0u;k<DSP_HITS&&j>0u;++k){
            DielectricPrecisionHit previous=dielectricStatus.shadowHits[base+j-1u];
            if(previous.value<=key.value)break;
            dielectricStatus.shadowHits[base+j]=previous;--j;
        }
        dielectricStatus.shadowHits[base+j]=key;
    }
    for(uint i=1u;i<count;++i)if(dielectricStatus.shadowHits[base+i-1u].interval.y>=dielectricStatus.shadowHits[base+i].interval.x){
        dielectricCount(22u,1u);dielectricFail(256u);return vec3(0.0);
    }
    uint stack[8],depth=initialDepth;for(uint i=0u;i<depth;++i)stack[i]=initialStack[i];
    vec3 throughput=vec3(1.0);double previous=0.0lf;
    for(uint i=0u;i<count;++i){
        DielectricPrecisionHit hit=dielectricStatus.shadowHits[base+i];uint slot=hit.identity.x&0x7fffffffu;bool entering=(hit.identity.x&0x80000000u)!=0u;
        precise double length=hit.value-previous;previous=hit.value;
        if(depth!=0u)throughput*=dielectricAttenuation(stack[depth-1u],float(length));
        if(!dielectricEnabled(slot))return dspFinish(vec3(0.0));
        dielectricCount(14u,1u);vec3 face=dspFace(slot,hit.identity.y),normal;float ni,nt;
        if(!dielectricBoundaryKnown(slot,face,entering,stack,depth,ni,nt,normal))return vec3(0.0);
        float ct;bool tir;float f=dielectricFresnel(clamp(-dot(D,normal),0.0,1.0),ni,nt,ct,tir);
        if(tir)return dspFinish(vec3(0.0));
        throughput*=vec3((1.0-f)*dielectric.records[slot].optical.z);
        if(entering)stack[depth++]=slot;else --depth;
        if(all(lessThanEqual(throughput,vec3(0.0))))return dspFinish(throughput);
    }
    if(depth!=0u)throughput*=dielectricAttenuation(stack[depth-1u],float(double(maximum)-previous));
    return dspFinish(throughput);
}
