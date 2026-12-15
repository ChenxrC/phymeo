// Opaque ABI1: linear RGB, fourth roughness moment, unnormalized normal mean.
layout(constant_id=119) const uint PR_RASTER_FOOTPRINT_ABI=1u;

#if defined(PR_LIGHTING_VISIBILITY) || defined(PR_LIGHTING_CACHE)
layout(constant_id=147) const uint PR_SUBPIXEL_ABI=1u;
#endif

#ifdef PR_LIGHTING_VISIBILITY
// The cache compute shader already declares this budget in resident_studio.
layout(constant_id=139) const uint PR_LIGHTING_BUDGET=0u;
layout(constant_id=146) const uint PR_STANDARD_SAMPLE_LOCATIONS=0u;

// Only untextured fragments can reuse the redundant Ng slot.
// Invert the projected centroid quad so a partial neighbour doesn't change
// the estimated highlight width as the primitive crosses a pixel boundary.
uint subpixelFootprint(vec3 N,vec3 V,vec3 face,mat2x3 dp,mat2x3 dn,float r,
                       out vec3 packedSlopes) {
    if(min(dot(V,N),dot(V,face))<.2 || dot(N,face)<.8)return 0u;
    vec3 p=(u.view*vec4(worldPosition,1)).xyz;
    mat2x3 d=mat3(u.view)*dp;
    vec2 ray=-p.xy/p.z;
    mat2 J=mat2(d[0].xy+ray*d[0].z,d[1].xy+ray*d[1].z);
    if(!(abs(determinant(J))>1e-5*(dot(J[0],J[0])+dot(J[1],J[1]))))return 0u;
    vec2 pitch=vec2(-p.z,p.z)/u.intrinsics.xy;
    mat2x3 slope=dn*inverse(J)*mat2(pitch.x,0.,0.,pitch.y);
    float len=dot(worldNormal,N);
    if(!(abs(len)>1e-5))return 0u;
    vec3 x=(slope[0]-dot(slope[0],N)*N)/len;
    vec3 y=(slope[1]-dot(slope[1],N)*N)/len;
    float spread=dot(x,x)+dot(y,y);
    float alpha=max(r*r,.045*.045);
    if(!(spread>.18*alpha*alpha && spread<.06))return 0u;
    // Gate before shading, independently of the sampled radiance.
    bool candidate=false;
    for(uint i=0u;i<u.counts.x;++i) {
        vec3 L=normalize(-u.lightDirections[i].xyz);
        if(dot(N,L)>0. && distance(N,normalize(V+L))<1.5*sqrt(spread)+5.*alpha)
            candidate=true;
    }
    bool directional=candidate;
    if(!directional && (spread<=.5*alpha*alpha || (gl_SampleMaskIn[0]&15)!=15))return 0u;
    vec3 R=reflect(-V,N);
    for(int j=0;j<studioPanelCount() && !candidate;++j) {
        StudioPanel panel=studio.panels[j];
        if(!any(greaterThan(panel.radiance.rgb,vec3(0.))))continue;
        vec3 U=panel.halfU.xyz,W=panel.halfV.xyz,F=normalize(cross(U,W));
        float emit=-dot(R,F);
        if(emit<=.05)continue;
        vec3 delta=worldPosition-panel.position.xyz;
        float t=dot(delta,F)/emit;
        if(t<=0.)continue;
        vec3 hit=delta+t*R;
        vec2 size=vec2(length(U),length(W));
        vec2 q=abs(vec2(dot(hit,U),dot(hit,W)))/size;
        float margin=t*(2.*sqrt(spread)+2.*alpha)/emit;
        if(panel.position.w==0.)candidate=abs(max(q.x-size.x,q.y-size.y))<=margin;
        else candidate=abs(length(q/size)-1.)*min(size.x,size.y)<=margin;
    }
    if(!candidate)return 0u;
    // Two signed 12-bit components per FP32 integer, no NaN payloads.
    packedSlopes=round(x*8192.)+2048.+4096.*(round(y*8192.)+2048.);
    return spread>(directional ? 1. : 2.25)*alpha*alpha ? 4u : 2u;
}

// A centroid interpolant may land on any covered sample. Reconstruct the
// smooth normal at the mean of this primitive's covered Vulkan 4x locations.
// The caller keeps the actual depth winner, face, position and mask intact.
vec3 coverageNormal(int mask,vec3 normal,vec3 view,mat2x3 dp,mat2x3 dn) {
    vec4 taps=vec4((ivec4(mask)>>ivec4(0,1,2,3))&1);
    vec2 offset=vec2(dot(taps,vec4(-1,3,-3,1)),dot(taps,vec4(-3,-1,1,3)))/(8.0*float(bitCount(mask)));
    vec2 pixel=floor(gl_FragCoord.xy)+.5+offset;
    vec2 ray=(pixel-u.intrinsics.zw)*vec2(1,-1)/u.intrinsics.xy;

    // Both P and the unnormalized vertex normal are affine on the triangle.
    // Solve (P + dP*t).xy + ray*(P + dP*t).z = 0 in camera space. This
    // accounts for perspective and the actual, possibly irregular, centroid
    // offsets in the derivative quad without inspecting another primitive.
    vec3 p=(u.view*vec4(worldPosition,1)).xyz;
    mat2x3 d=mat3(u.view)*dp;
    mat2 jacobian=mat2(d[0].xy+ray*d[0].z,d[1].xy+ray*d[1].z);
    float scale=dot(jacobian[0],jacobian[0])+dot(jacobian[1],jacobian[1]);
    if(!(abs(determinant(jacobian))>1e-5*scale))return normal;
    vec2 t=inverse(jacobian)*(-p.xy-ray*p.z);
    if(!all(lessThanEqual(abs(t),vec2(2)))) {
        // At a shared vertex the quad can be very skewed. Large basis
        // coefficients need not imply extrapolation beyond this pixel.
        // Bound the actual screen displacement for directional AA.
        if((PR_LIGHTING_BUDGET&32u)==0u || u.counts.x==0u)return normal;
        vec2 origin=u.intrinsics.zw+p.xy*vec2(-1,1)*u.intrinsics.xy/p.z;
        if(!all(lessThanEqual(abs(origin-pixel),vec2(.751))))return normal;
    }
    vec3 raw=worldNormal+dn*t;
    float len2=dot(raw,raw);
    if(!(len2>1e-20))return normal;
    vec3 corrected=raw*inversesqrt(len2);
    if(dot(worldNormal,normal)<0.0)corrected=-corrected;
    return dot(corrected,normal)>.95 && dot(corrected,view)>0.0 ? corrected : normal;
}
#endif

#if defined(PR_LIGHTING_VISIBILITY) || defined(PR_LIGHTING_CACHE)
// Unit-normal derivatives are tangent slopes in the local frame. The trace
// of the covariance of a unit box is (|Nx|^2 + |Ny|^2)/12. A 32x32 box fit
// to the GGX slope density gives ~1.4 times this trace in alpha^2 units.
float geometricVariance(vec3 nx,vec3 ny,vec3 n,vec3 face,vec3 view) {
    float spread=dot(nx,nx)+dot(ny,ny);
    // Reject singular footprints and limit extrapolation on silhouettes,
    // at sharp shading transitions and on subpixel primitives.
    if(!(spread>0.0 && spread<1.0))return 0.0;
    float cosine=min(abs(dot(face,view)),abs(dot(n,view)));
    float trust=smoothstep(0.0,.15,cosine)*smoothstep(.25,.75,abs(dot(n,face)));
    return (1.4/12.0)*min(spread,.09)*(1.0-smoothstep(.09,1.0,spread))*trust;
}
#endif

#ifdef PR_LIGHTING_CACHE
// A point-like directional highlight can fit entirely between four visible
// positions. Integrate the sharp GGX density over each position's cell.
// These arithmetic taps don't trace extra rays or sample another surface.
float cellDensity(vec3 L,float roughness,vec2 cell) {
    float a=max(.045*.045,roughness*roughness);
    float a2=a*a,sum=0.;
    for(int iy=0;iy<4;++iy)for(int ix=0;ix<4;++ix) {
        vec2 uv=cell+traceExtent*((vec2(ix,iy)+.5)*.25-.5);
        vec2 ray=(traceCenter+uv-u.intrinsics.zw)*vec2(1,-1)/u.intrinsics.xy;
        vec3 eye=normalize(transpose(mat3(u.view))*vec3(-ray,1.));
        vec3 n=normalize(traceEnvN+traceSlopes*(uv-traceCentroid));
        vec3 h=normalize(eye+L);
        // sin² from the cross product avoids cancellation at the peak.
        vec3 s=cross(n,h);
        float d=a2+(1.-a2)*dot(s,s);
        if(dot(n,h)>0.)sum+=a2/(d*d);
    }
    return sum/(16.*3.141592653589793);
}

float subpixelDensity(vec3 L,float roughness) {
    if(traceRate!=1u)return cellDensity(L,roughness,traceCell);
    float sum=0.;
    for(uint m=traceCoverage;m!=0u;m&=m-1u) {
        int i=findLSB(m);
        vec2 cell=vec2((i&1)*2-1,(i&2)-1)*.25;
        sum+=cellDensity(L,roughness,cell);
    }
    return sum/float(bitCount(traceCoverage));
}

// Differentiate normalize(M * barycentricNormal) inside this triangle only.
// Bound each projected diameter by the triangle's barycentric span. Invalid
// cones (including the 1e30 texture fallback) carry no curvature information.
float reflectedGeometricVariance(mat2 footprint,mat3 normalMatrix,vec3 e1,vec3 e2,
                                 float rawLength2,vec3 n,vec3 face,vec3 view) {
    // Use all three coordinates so the bound survives vertex reordering.
    mat2 gradients=transpose(footprint);
    vec2 a=gradients[0],b=gradients[1];
    float span=max(dot(a+b,a+b),max(dot(a,a),dot(b,b)));
    if(!(span<1e30 && rawLength2>1e-20))return 0.0;
    mat2x3 dn=normalMatrix*mat2x3(e1,e2)*footprint;
    float scale=inversesqrt(rawLength2*max(1.0,span));
    vec3 nx=(dn[0]-n*dot(n,dn[0]))*scale;
    vec3 ny=(dn[1]-n*dot(n,dn[1]))*scale;
    return geometricVariance(nx,ny,n,face,view);
}
#endif

// Approximate a distribution of unresolved normal slopes by widening both
// GGX lobes. Keep the authored response when both variances are zero.
float filteredRoughness(float r) {
    // A flat normal can pick up several FP32 ulps after bilinear filtering.
    if(PR_RASTER_FOOTPRINT_ABI!=1u || fpNormalVariance<=4.76837158e-7) return r;
    float alpha=r*r;
    return sqrt(sqrt(min(1.0,alpha*alpha+fpNormalVariance)));
}

#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_INDIRECT)
// A secondary hit has no screen derivatives. Project a one-pixel cone onto
// its triangle, then map that ellipse from barycentrics to each texture.
// This approximation omits ray curvature and does not broaden the cone by
// lobe roughness, which is sampled separately in the reflection integrator.
mat2 reflectedBaryFootprint(vec3 origin,vec3 hit,vec3 direction,vec3 face,vec3 e1,vec3 e2) {
    float area=dot(cross(e1,e2),face);
    float cosine=dot(direction,face);
    if(abs(area)<1e-25 || abs(cosine)<1e-6) return mat2(1e30);
    vec3 axis=abs(direction.z)<0.9 ? vec3(0,0,1) : vec3(1,0,0);
    vec3 x=normalize(cross(axis,direction)), y=cross(direction,x);
    float diameter=(distance(origin,u.camera.xyz)+distance(hit,origin))/min(u.intrinsics.x,u.intrinsics.y);
    vec3 dx=(x-direction*(dot(face,x)/cosine))*diameter;
    vec3 dy=(y-direction*(dot(face,y)/cosine))*diameter;
    vec3 du=cross(e2,face)/area, dv=cross(face,e1)/area;
    return mat2(dot(du,dx),dot(dv,dx),dot(du,dy),dot(dv,dy));
}
#endif
