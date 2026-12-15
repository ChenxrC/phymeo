// Membership-triggered, bounded nearest-interface recovery for main paths.
// Conditional binary64 intervals; not a Vulkan-wide precision guarantee.
// Local BVH bounds are exact min/max of the original FP32 triangle vertices.
// Their interval affine image encloses every triangle, without a rounded inverse.
layout(constant_id=88) const uint PR_DIELECTRIC_MAIN_PRECISION_ABI=1u;
const uint DMP_REQUESTS=32u,DMP_QUERIES=256u,DMP_NODES=16384u,DMP_TRIANGLES=4096u;
struct DmpRay { DcVector origin;vec3 direction;DcInterval cursor;double minimum,maximum;uint previousSlot,previousPrimitive,queries; };
struct DmpHit { dvec2 interval;double value;uint slot,primitive;vec2 bary;bool entering; };
DcVector dmpAdd(DcVector a,DcVector b){return DcVector(dcAdd(a.x,b.x),dcAdd(a.y,b.y),dcAdd(a.z,b.z));}
DcVector dmpScale(DcVector a,DcInterval b){return DcVector(dcMul(a.x,b),dcMul(a.y,b),dcMul(a.z,b));}
DcInterval dmpAxis(DcVector v,uint i){return i==0u?v.x:(i==1u?v.y:v.z);}
vec3 dmpMiddle(DcVector v){return vec3((v.x.low+v.x.high)*0.5lf,(v.y.low+v.y.high)*0.5lf,(v.z.low+v.z.high)*0.5lf);}
DcVector dmpPoint(DmpRay ray,DmpHit hit){return dmpAdd(ray.origin,dmpScale(dcVector(ray.direction),DcInterval(hit.interval.x,hit.interval.y)));}
bool dmpFinite(DcVector a){return dcFinite(a.x)&&dcFinite(a.y)&&dcFinite(a.z);}
DmpRay dmpRay(vec3 O,vec3 D,double minimum,double maximum){return DmpRay(dcVector(O),D,dcPoint(0.0lf),minimum,maximum,0xffffffffu,0xffffffffu,0u);}
bool dmpBegin(vec3 originalOrigin,vec3 originalDirection){
    if(PR_DIELECTRIC_MAIN_PRECISION_ABI!=1u){dielectricFail(8u);return false;}
    if(!dcInput(originalOrigin)||!dcInput(originalDirection)){dielectricCount(30u,1u);dielectricFail(1024u);return false;}
    uint request=atomicAdd(dielectricStatus.words[24],1u);
    if(request==0xffffffffu){dielectricFail(32u);return false;}
    if(request>=DMP_REQUESTS){dielectricCount(29u,1u);dielectricFail(512u);return false;}
    return true;
}
bool dmpBegin(){return dmpBegin(u.camera.xyz,vec3(0,0,-1));}
uint dmpFailure(bool budget,uint nodes,uint triangles){
    dielectricCount(26u,nodes);dielectricCount(27u,triangles);dielectricCount(budget?29u:30u,1u);dielectricFail(budget?512u:1024u);return 2u;
}
// Conservative world AABB of a complete local box. Sign-aware interval affine
// arithmetic is equivalent to the union of all eight transformed corners.
bool dmpBox(DmpRay ray,Node node,mat4 world,double maximum,out double entry){
    if(!dcInput(node.minimum.xyz)||!dcInput(node.maximum.xyz)){entry=ray.cursor.low;return true;}
    for(uint k=0u;k<4u;++k)if(!dcInput(world[k].xyz)){entry=ray.cursor.low;return true;}
    DcInterval bounds[3];
    for(uint k=0u;k<3u;++k){
        bounds[k]=dcPoint(double(world[3][k]));
        for(uint j=0u;j<3u;++j)bounds[k]=dcAdd(bounds[k],dcMul(dcPoint(double(world[j][k])),DcInterval(double(node.minimum[j]),double(node.maximum[j]))));
        if(!dcFinite(bounds[k])){entry=ray.cursor.low;return true;}
    }
    double first=max(ray.cursor.low,ray.minimum),last=maximum;
    for(uint k=0u;k<3u;++k){
        DcInterval origin=dmpAxis(ray.origin,k);
        if(ray.direction[k]==0.0){if(origin.high<bounds[k].low||origin.low>bounds[k].high){entry=first;return false;}}
        else{
            DcInterval a=dcDiv(dcSub(dcPoint(bounds[k].low),origin),dcPoint(double(ray.direction[k])));
            DcInterval b=dcDiv(dcSub(dcPoint(bounds[k].high),origin),dcPoint(double(ray.direction[k])));
            if(!dcFinite(a)||!dcFinite(b)){entry=ray.cursor.low;return true;}
            first=max(first,min(a.low,b.low));last=min(last,max(a.high,b.high));
            if(first>last){entry=first;return false;}
        }
    }
    entry=first;return true;
}
// 0 proved miss, 1 strict interior hit, 2 unresolved. Unknown edges/ranges are
// never converted into a guessed intersection or silently dropped.
uint dmpIntersect(DmpRay ray,mat4 world,vec3 a,vec3 b,vec3 c,out DmpHit hit){
    hit.interval=dvec2(ray.cursor.low,ray.maximum);
    if(!dcInput(ray.direction)||!dcInput(a)||!dcInput(b)||!dcInput(c)||!dmpFinite(ray.origin))return 2u;
    for(uint k=0u;k<4u;++k)if(!dcInput(world[k].xyz))return 2u;
    DcVector p0=dcAffine(world,a),e1=dcMinus(dcAffine(world,b),p0),e2=dcMinus(dcAffine(world,c),p0);
    DcVector D=dcVector(ray.direction),s=dcMinus(ray.origin,p0),p=dcCross(D,e2),q=dcCross(s,e1);
    DcInterval det=dcDot(e1,p),u=dcDot(s,p),v=dcDot(D,q),w=dcSub(dcSub(det,u),v),numerator=dcDot(e2,q);
    if(!dcFinite(det)||!dcFinite(u)||!dcFinite(v)||!dcFinite(w)||!dcFinite(numerator))return 2u;
    bool positive=u.low>0.0lf||v.low>0.0lf||w.low>0.0lf,negative=u.high<0.0lf||v.high<0.0lf||w.high<0.0lf;
    if(positive&&negative)return 0u;
    if(det.low<=0.0lf&&det.high>=0.0lf)return 2u;
    DcInterval t=dcDiv(numerator,det);if(!dcFinite(t))return 2u;
    hit.interval=dvec2(t.low,t.high);
    if(t.high<=max(ray.cursor.low,ray.minimum)||t.low>=ray.maximum)return 0u;
    if(t.low<=max(ray.cursor.high,ray.minimum)||t.high>=ray.maximum)return 2u;
    if(det.low>0.0lf){if(u.high<0.0lf||v.high<0.0lf||w.high<0.0lf)return 0u;if(u.low<=0.0lf||v.low<=0.0lf||w.low<=0.0lf)return 2u;hit.entering=true;}
    else{if(u.low>0.0lf||v.low>0.0lf||w.low>0.0lf)return 0u;if(u.high>=0.0lf||v.high>=0.0lf||w.high>=0.0lf)return 2u;hit.entering=false;}
    DcInterval bu=dcDiv(u,det),bv=dcDiv(v,det);
    if(!dcFinite(bu)||!dcFinite(bv))return 2u;
    hit.value=(t.low+t.high)*0.5lf;hit.bary=vec2((bu.low+bu.high)*0.5lf,(bv.low+bv.high)*0.5lf);return 1u;
}
uint dmpNearest(inout DmpRay ray,out DmpHit hit){
    uint query=atomicAdd(dielectricStatus.words[25],1u);
    if(query==0xffffffffu){dielectricFail(32u);return 2u;}
    if(query>=DMP_QUERIES||ray.queries>=33u)return dmpFailure(true,0u,0u);
    ++ray.queries;if(!dcInput(ray.direction)||!dmpFinite(ray.origin))return dmpFailure(false,0u,0u);
    uint nodes=0u,triangles=0u;bool found=false;double unknown=1e300lf;
    hit.interval=dvec2(ray.maximum);hit.value=ray.maximum;
    for(uint slot=0u;slot<dielectric.limits.y;++slot){
        Mesh mesh=assets.meshes[scene.instances[slot].binding.x];mat4 world=motion.transforms[slot].world;
        uint nodeIndex=mesh.bvh.x,end=nodeIndex+mesh.bvh.y;
        for(uint visited=0u;visited<mesh.bvh.y&&nodeIndex<end;++visited){
            if(nodes>=DMP_NODES)return dmpFailure(true,nodes,triangles);++nodes;
            Node node=tree.nodes[nodeIndex];double boxEntry;
            if(!dmpBox(ray,node,world,min(hit.interval.y,ray.maximum),boxEntry)){nodeIndex=node.data.z;continue;}
            if(node.data.y==0u){++nodeIndex;continue;}
            for(uint index=0u;index<node.data.y;++index){
                uint global=node.data.x+index,primitive=global-mesh.range.z/3u;
                // A straight line cannot meet its previous triangle's plane
                // twice. Adjacent triangles, including near-coplanar facets,
                // remain eligible; no q0/normal-angle culling is used here.
                if(slot==ray.previousSlot&&primitive==ray.previousPrimitive)continue;
                if(triangles>=DMP_TRIANGLES)return dmpFailure(true,nodes,triangles);++triangles;
                uint first=3u*global;uvec3 vi=mesh.range.x+uvec3(topology.indices[first],topology.indices[first+1u],topology.indices[first+2u]);
                DmpHit candidate;uint result=dmpIntersect(ray,world,geometry.vertices[vi.x].position.xyz,geometry.vertices[vi.y].position.xyz,geometry.vertices[vi.z].position.xyz,candidate);
                if(result==0u)continue;
                if(result==2u){unknown=min(unknown,max(boxEntry,candidate.interval.x));continue;}
                candidate.slot=slot;candidate.primitive=primitive;
                if(!found||candidate.interval.y<hit.interval.x){hit=candidate;found=true;}
                else if(candidate.interval.x<=hit.interval.y)unknown=min(unknown,min(hit.interval.x,candidate.interval.x));
            }
            nodeIndex=node.data.z;
        }
    }
    if(unknown<=(found?hit.interval.y:ray.maximum))return dmpFailure(false,nodes,triangles);
    dielectricCount(26u,nodes);dielectricCount(27u,triangles);if(found)dielectricCount(28u,1u);
    return found?1u:0u;
}
DielectricIntersection dmpLegacyHit(DmpRay ray,DmpHit hit){
    vec3 direction=ray.direction;
    precise double magnitude=sqrt(double(direction.x)*double(direction.x)+double(direction.y)*double(direction.y)+double(direction.z)*double(direction.z));
    precise double distance=(hit.value-(ray.cursor.low+ray.cursor.high)*0.5lf)*magnitude;
    return DielectricIntersection(hit.slot,hit.primitive,float(distance),hit.bary,dmpMiddle(dmpPoint(ray,hit)),dspFace(hit.slot,hit.primitive));
}
void dmpAdvance(inout DmpRay ray,DmpHit hit,vec3 direction,bool straight){
    if(straight)ray.cursor=DcInterval(hit.interval.x,hit.interval.y);
    else{ray.origin=dmpPoint(ray,hit);ray.direction=direction;ray.cursor=dcPoint(0.0lf);}
    ray.minimum=0.0lf;ray.maximum=double(3.402823466e38);ray.previousSlot=hit.slot;ray.previousPrimitive=hit.primitive;
}

// Analytic emitters share the same physical ray and double segment cursor.
uint dmpEmitter(DmpRay ray,bool found,DmpHit closest,out vec3 radiance,out float distance){
    radiance=vec3(0.0);distance=0.0;bool selected=false;DcInterval best=found?DcInterval(closest.interval.x,closest.interval.y):dcPoint(ray.maximum);
    for(int j=0;j<studioPanelCount();++j){
        StudioPanel panel=studio.panels[j];
        if(all(lessThanEqual(panel.radiance.rgb,vec3(0.0)))||length(cross(panel.halfU.xyz,panel.halfV.xyz))<=0.0)continue;
        DcVector U=dcVector(panel.halfU.xyz),V=dcVector(panel.halfV.xyz),N=dcCross(U,V),D=dcVector(ray.direction);
        DcInterval emit=dcDot(D,N);emit=DcInterval(-emit.high,-emit.low);
        if(emit.high<=0.0lf)continue;
        if(emit.low<=0.0lf){dielectricCount(30u,1u);dielectricFail(1024u);return 2u;}
        DcInterval t=dcDiv(dcDot(dcMinus(ray.origin,dcVector(panel.position.xyz)),N),emit);
        if(!dcFinite(t)){dielectricCount(30u,1u);dielectricFail(1024u);return 2u;}
        if(t.high<=ray.cursor.low||t.low>=best.high)continue;
        DcVector offset=dcMinus(dmpAdd(ray.origin,dmpScale(D,t)),dcVector(panel.position.xyz));
        DcInterval u=dcDot(offset,U),v=dcDot(offset,V),uu=dcDot(U,U),vv=dcDot(V,V);
        if(u.low>uu.high||u.high < -uu.high||v.low>vv.high||v.high < -vv.high)continue;
        if(panel.position.w==1.0){
            DcInterval a=dcDiv(u,uu),b=dcDiv(v,vv);
            DcInterval r2=dcAdd(dcMul(a,a),dcMul(b,b));
            if(r2.low>1.0lf)continue;
            if(r2.high>1.0lf){dielectricCount(30u,1u);dielectricFail(1024u);return 2u;}
        }
        if(t.low<=ray.cursor.high||t.high>=best.low||u.low < -uu.low||u.high>uu.low||v.low < -vv.low||v.high>vv.low){dielectricCount(30u,1u);dielectricFail(1024u);return 2u;}
        best=t;radiance=panel.radiance.rgb;selected=true;
    }
    if(selected){
        vec3 D=ray.direction;precise double magnitude=sqrt(double(D.x)*double(D.x)+double(D.y)*double(D.y)+double(D.z)*double(D.z));
        distance=float(((best.low+best.high)-(ray.cursor.low+ray.cursor.high))*0.5lf*magnitude);
    }
    return selected?1u:0u;
}
