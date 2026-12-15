// Opaque ray-query transport. Use the same geometric hemisphere for the
// visibility and radiance estimates. Only the environment lobe is replaced.
#ifdef PR_RESIDENT_CONTACT
layout(constant_id=120) const uint PR_CONTACT_VISIBILITY_ABI=1u;
#else
layout(constant_id=121) const uint PR_OCCLUDED_BOUNCE_ABI=1u;
#endif

vec3 transportSky(vec3 N) {
    if(residentEnvironmentEnabled()) return residentEnvironmentDiffuse(N);
    return studio.environment.w!=0.0 ? studio.environment.rgb : vec3(0.0);
}

// Use a continuous tangent basis near horizontal faces.
vec3 cosineDirection(vec3 N, vec2 q) {
    float signZ=N.z>=0.0 ? 1.0 : -1.0;
    float a=-1.0/(signZ+N.z), b=N.x*N.y*a;
    vec3 x=vec3(1.0+signZ*N.x*N.x*a,signZ*b,-signZ*N.x);
    vec3 y=vec3(b,signZ+N.y*N.y*a,-N.y);
    float phi=2.0*PI*q.y;
    return (x*cos(phi)+y*sin(phi))*sqrt(q.x)+N*sqrt(max(0.0,1.0-q.x));
}
#ifdef PR_RESIDENT_TRANSPORT
// A terminal surface is not exposed to the entire HDR sky. A short fixed
// quadrature estimates diffuse sky visibility. There is no additional AO
// multiplier on a diffuse continuation that already traced the scene.
vec3 terminalSky(vec3 P,vec3 N,vec3 Ng
#ifdef PR_LIGHTING_CACHE
                 ,int grid
#endif
) {
    float visible=0.0;
    int visits=4;
#ifdef PR_LIGHTING_CACHE
    // Keep the full sky estimate at protected glossy hits. Both the
    // fused and split diffuse terminal use the same sampling contract.
    if(pairedTransport() && grid==2 && (reuse.frame.w&0x40000000u)!=0u &&
       (waveStage==6u || waveStage==3u || waveStage==9u))
        visits=2;
#endif
    for(int visit=0;visit<visits;++visit) {
        int i=visit;
#ifdef PR_LIGHTING_CACHE
        if(visits==2)i=(3*visit)^int(((diffusePairMask>>9u)^(reuse.frame.w>>31u))&1u);
#endif
        vec3 L=cosineDirection(N,vec2((float(i)+.5)*.25,fract(.125+float(i)*.618033989)));
        if(dot(Ng,L)>0.0 && !occluded(P+Ng*u.options.y,L,3.402823466e38))visible+=1./float(visits);
    }
    return visible*transportSky(N);
}

// A single visibility estimate along the centre of the secondary specular
// lobe. Explicit panel and directional lights retain their own shadow rays.
vec3 transportLighting(BounceSurface h,vec3 diffuseIncoming
#ifdef PR_LIGHTING_MRT
    ,int grid
#endif
) {
#ifdef PR_LIGHTING_MRT
    PanelVisibility panelVisibility;
    clearPanelVisibility(panelVisibility);
#endif
    vec3 R=reflect(-h.V,h.N);
    bool blocked=dot(h.Ng,R)<=0.0 || occluded(h.P+h.Ng*u.options.y,R,3.402823466e38);
    vec3 result=reflectionDirect(h.P,h.N,h.Ng,h.V,h.albedo,h.metal,h.roughness);
    result+=residentStudioRadianceSecondary(h.P,h.N,h.Ng,h.V,h.albedo,h.metal,h.roughness
        ,blocked,vec3(0.0)
        ,true,diffuseIncoming
#ifdef PR_LIGHTING_MRT
        ,panelVisibility,false,grid
#endif
    );
    if(h.coat.x>0.0 && PR_CLEARCOAT_ABI==1u) {
        vec3 top=reflectionDirect(h.P,h.N,h.Ng,h.V,vec3(.04),1.0,h.coat.y);
        top+=residentStudioRadianceSecondary(h.P,h.N,h.Ng,h.V,vec3(.04),1.0,h.coat.y
            ,blocked,vec3(0.0)
            ,false,vec3(0.0)
#ifdef PR_LIGHTING_MRT
            ,panelVisibility,true,grid
#endif
        );
        result=layeredClearcoat(result,top,dot(h.N,h.V),h.coat.x);
    }
    return result;
}
#endif
