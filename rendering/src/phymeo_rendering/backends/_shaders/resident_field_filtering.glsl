// Joint continuous material-field quadrature. No visibility or scene queries.
// The caller places nodes about the ORIGINAL camera stratum centre via its
// propagated UV Jacobian. All nodes share the actual hit/view/Ng/visibility.
vec4 fpFieldNormals[64]; // xyz world unit shading N, w authored roughness
vec4 fpFieldColors[64];
#ifdef PR_RESIDENT_FOOTPRINT_FULL
vec3 fpFieldViews[64];
#endif  // xyz linear albedo, w normalized integration weight
uint fpFieldCount=0u;
uint fpFieldKey=0u,fpFieldCameraIndex=0u,fpFieldPathIndex=0u;
uint fpFieldHash(uint x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16)^0x9e3779b9u;}
vec2 fpCameraJitter=vec2(0.0); // within original camera stratum, in cell widths

vec3 fpFieldNode(uint i,uint count){
    uint n=count==4u?2u:(count==16u?4u:8u),x=i%n,y=i/n;
#ifdef PR_RESIDENT_FIELD_STRATIFIED
    uint bits=23u-(n==2u?1u:(n==4u?2u:3u));
    uint state=fpFieldHash(fpFieldKey^((i+1u)*0x27d4eb2du));
    uint sx=fpFieldHash(state^0x68bc21ebu),sy=fpFieldHash(state^0x02e5be93u);
    uint gx=(x<<bits)|(sx>>(32u-bits)),gy=(y<<bits)|(sy>>(32u-bits));
    return vec3((vec2(gx,gy)+.5)/8388608.0-.5,1.0/float(count));
#else
    float q[8],w[8];
    if(n==2u){q[0]=.2113248654051871;q[1]=.7886751345948129;w[0]=.5;w[1]=.5;}
    else if(n==4u){
        q[0]=.06943184420297371;q[1]=.33000947820757187;q[2]=.6699905217924281;q[3]=.9305681557970262;
        w[0]=.1739274225687269;w[1]=.3260725774312731;w[2]=w[1];w[3]=w[0];}
    else{
        q[0]=.019855071751231856;q[1]=.10166676129318664;q[2]=.2372337950418355;q[3]=.4082826787521751;
        q[4]=.5917173212478248;q[5]=.7627662049581645;q[6]=.8983332387068134;q[7]=.9801449282487682;
        w[0]=.05061426814518815;w[1]=.11119051722668724;w[2]=.15685332293894363;w[3]=.18134189168918088;
        w[4]=w[3];w[5]=w[2];w[6]=w[1];w[7]=w[0];}
    return vec3(q[x]-.5,q[y]-.5,w[x]*w[y]);
#endif
}

void fpFieldResponse(vec3 V,vec3 L,float metallic,out vec3 diffuseCos,out vec3 specularCos){
    diffuseCos=vec3(0.0);specularCos=vec3(0.0);
#ifdef PR_RESIDENT_FOOTPRINT_FULL
    vec3 H=vec3(0.0);float vh=0.0;
#else
    vec3 halfSum=V+L;if(dot(halfSum,halfSum)<=1e-20)return;
    vec3 H=normalize(halfSum);float vh=max(dot(V,H),0.0);
#endif
    [[dont_unroll]] for(uint k=0u;k<64u;++k){if(k>=fpFieldCount)break;
        vec3 N=fpFieldNormals[k].xyz,albedo=fpFieldColors[k].rgb;
#ifdef PR_RESIDENT_FOOTPRINT_FULL
        V=fpFieldViews[k];vec3 localHalf=V+L;if(dot(localHalf,localHalf)<=1e-20)continue;
        H=normalize(localHalf);vh=max(dot(V,H),0.0);
#endif
        float nv=dot(N,V),nl=dot(N,L);if(nv<=0.0||nl<=0.0)continue;
        nv=max(nv,1e-5);float roughness=fpFieldNormals[k].w;
        float alpha=max(roughness*roughness,.045*.045),a2=alpha*alpha;
        float nh=max(dot(N,H),0.0),denominator=nh*nh*(a2-1.0)+1.0;
        float distribution=a2/(PI*denominator*denominator);
        float gv=2.0*nv/(nv+sqrt(a2+(1.0-a2)*nv*nv));
        float gl=2.0*nl/(nl+sqrt(a2+(1.0-a2)*nl*nl));
        vec3 f0=mix(vec3(.04),albedo,metallic),F=f0+(1.0-f0)*pow(1.0-vh,5.0);
        float weight=fpFieldColors[k].w;
        diffuseCos+=weight*(1.0-F)*(1.0-metallic)*albedo*(nl/PI);
        specularCos+=weight*distribution*gv*gl*F*nl/max(4.0*nv*nl,1e-8);
    }
}
