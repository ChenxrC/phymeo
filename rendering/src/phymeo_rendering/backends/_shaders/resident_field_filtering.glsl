// Joint continuous material-field quadrature. No visibility or scene queries.
// The caller places nodes about the ORIGINAL camera stratum centre via its
// propagated UV Jacobian. All nodes share the actual hit/view/Ng/visibility.
vec4 fpFieldNormals[64]; // xyz world unit shading N, w authored roughness
vec4 fpFieldColors[64];  // xyz linear albedo, w normalized integration weight
uint fpFieldCount=0u;
vec2 fpCameraJitter=vec2(0.0); // within original camera stratum, in cell widths

vec3 fpFieldNode(uint i,uint count){
    uint n=count==4u?2u:(count==16u?4u:8u),x=i%n,y=i/n;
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
}

void fpFieldResponse(vec3 V,vec3 L,float metallic,out vec3 diffuseCos,out vec3 specularCos){
    diffuseCos=vec3(0.0);specularCos=vec3(0.0);
    vec3 halfSum=V+L;if(dot(halfSum,halfSum)<=1e-20)return;
    vec3 H=normalize(halfSum);float vh=max(dot(V,H),0.0);
    [[dont_unroll]] for(uint k=0u;k<64u;++k){if(k>=fpFieldCount)break;
        vec3 N=fpFieldNormals[k].xyz,albedo=fpFieldColors[k].rgb;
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
