// FP64 outward interval rejection of spurious RT triangle candidates.
// This only rejects a provably outside edge. Uncertain signs are retained;
// it cannot discover hardware false negatives or reorder equal-distance hits.
// The binary64 scalar-arithmetic error model is an explicit assumption, NOT
// implied by Vulkan shaderFloat64. Same-fragment dynamic finite conformance
// probes record measured device/driver/compiler/bundle evidence, not a proof
// for every input or every Vulkan implementation.
// Inputs are the original FP32 ray, vertices and affine matrix, promoted BEFORE
// transforms/subtractions. No division or fixed barycentric culling tolerance.
layout(constant_id=86) const uint PR_DIELECTRIC_CANDIDATE_ABI=1u;
struct DcInterval { double low,high; };
DcInterval dcPoint(double x){return DcInterval(x,x);}
DcInterval dcOut(double low,double high){
    // Under that arithmetic assumption, 16 eps plus a normal floor covers the
    // rounded bound and its outward expansion, including cancellation to zero.
    // Nonfinite bounds never certify rejection. FP32 input products in this
    // degree-five predicate fit normal binary64; the floor avoids denorm use.
    precise double magnitude=max(abs(low),abs(high));
    precise double scaled=magnitude*3.5527136788005009e-15lf;
    precise double error=max(scaled,1.1830521861667747e-271lf);
    precise double lower=low-error,upper=high+error;
    return DcInterval(lower,upper);
}
DcInterval dcAdd(DcInterval a,DcInterval b){precise double low=a.low+b.low,high=a.high+b.high;return dcOut(low,high);}
DcInterval dcSub(DcInterval a,DcInterval b){precise double low=a.low-b.high,high=a.high-b.low;return dcOut(low,high);}
DcInterval dcMul(DcInterval a,DcInterval b){
    precise dvec4 p=dvec4(a.low*b.low,a.low*b.high,a.high*b.low,a.high*b.high);
    return dcOut(min(min(p.x,p.y),min(p.z,p.w)),max(max(p.x,p.y),max(p.z,p.w)));
}
bool dcFinite(DcInterval a){return !any(isnan(dvec2(a.low,a.high)))&&!any(isinf(dvec2(a.low,a.high)));}
struct DcVector { DcInterval x,y,z; };
DcVector dcVector(vec3 x){return DcVector(dcPoint(double(x.x)),dcPoint(double(x.y)),dcPoint(double(x.z)));}
DcVector dcMinus(DcVector a,DcVector b){return DcVector(dcSub(a.x,b.x),dcSub(a.y,b.y),dcSub(a.z,b.z));}
DcVector dcCross(DcVector a,DcVector b){return DcVector(dcSub(dcMul(a.y,b.z),dcMul(a.z,b.y)),dcSub(dcMul(a.z,b.x),dcMul(a.x,b.z)),dcSub(dcMul(a.x,b.y),dcMul(a.y,b.x)));}
DcInterval dcDot(DcVector a,DcVector b){return dcAdd(dcAdd(dcMul(a.x,b.x),dcMul(a.y,b.y)),dcMul(a.z,b.z));}
DcVector dcAffine(mat4 transform,vec3 p){
    DcInterval v[3];
    for(uint k=0u;k<3u;++k){
        v[k]=dcPoint(double(transform[3][k]));
        for(uint j=0u;j<3u;++j)v[k]=dcAdd(v[k],dcMul(dcPoint(double(transform[j][k])),dcPoint(double(p[j]))));
    }
    return DcVector(v[0],v[1],v[2]);
}
void dielectricCandidateIntervals(vec3 origin,vec3 direction,mat4 world,vec3 a,vec3 b,vec3 c,
                                  out DcInterval determinant,out DcInterval u,out DcInterval v,out DcInterval w){
    DcVector p0=dcAffine(world,a),e1=dcMinus(dcAffine(world,b),p0),e2=dcMinus(dcAffine(world,c),p0);
    DcVector D=dcVector(direction),s=dcMinus(dcVector(origin),p0),p=dcCross(D,e2),q=dcCross(s,e1);
    determinant=dcDot(e1,p);u=dcDot(s,p);v=dcDot(D,q);w=dcSub(dcSub(determinant,u),v);
}
bool dcInput(vec3 value){
    // Inspect storage bits BEFORE conversion/arithmetic; a source subnormal is
    // outside this arithmetic profile and can never certify rejection.
    // Keep classification in explicit integer bitfields. A dynamic GPU probe
    // found that the equivalent uint magnitude-range idiom misclassified a
    // retained subnormal origin in one measured shader context. Do not infer
    // a universal compiler/driver cause from that finite conformance result.
    uvec3 bits=floatBitsToUint(value);
    uvec3 exponent=(bits>>23u)&uvec3(255u),mantissa=bits&uvec3(0x007fffffu);
    bool tiny=(exponent.x==0u&&mantissa.x!=0u)||(exponent.y==0u&&mantissa.y!=0u)||(exponent.z==0u&&mantissa.z!=0u);
    return !tiny&&all(notEqual(exponent,uvec3(255u)));
}
bool dielectricCandidateOutside(vec3 origin,vec3 direction,mat4 world,vec3 a,vec3 b,vec3 c){
    if(PR_DIELECTRIC_CANDIDATE_ABI!=1u||!dcInput(origin)||!dcInput(direction)||!dcInput(a)||!dcInput(b)||!dcInput(c))return false;
    for(uint k=0u;k<4u;++k)if(!dcInput(world[k].xyz))return false;
    DcInterval determinant,u,v,w;
    dielectricCandidateIntervals(origin,direction,world,a,b,c,determinant,u,v,w);
    if(!dcFinite(determinant)||!dcFinite(u)||!dcFinite(v)||!dcFinite(w))return false;
    if(determinant.low>0.0lf)return u.high<0.0lf||v.high<0.0lf||w.high<0.0lf;
    if(determinant.high<0.0lf)return u.low>0.0lf||v.low>0.0lf||w.low>0.0lf;
    return false;
}

DcInterval dcDiv(DcInterval a,DcInterval b){
    precise dvec4 q=dvec4(a.low/b.low,a.low/b.high,a.high/b.low,a.high/b.high);
    return dcOut(min(min(q.x,q.y),min(q.z,q.w)),max(max(q.x,q.y),max(q.z,q.w)));
}
