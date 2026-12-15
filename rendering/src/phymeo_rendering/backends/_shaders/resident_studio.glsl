// Finite one-sided parallelograms. Geometry, BRDF and radiance are in world
// metres and linear RGB. Direct lighting uses deterministic area and visible
// GGX normal samples with MIS. All shadow rays end at the sampled emitter.
// By default the environment is distant, unoccluded fill. Optional resident
// specular/diffuse one-bounce variants replace their environment lobes using
// nonrecursive terminal lighting; the separate reference supports path tracing.
#ifndef PR_STUDIO_AREA_GRID
#define PR_STUDIO_AREA_GRID 2
#endif
#if PR_STUDIO_AREA_GRID != 2 && PR_STUDIO_AREA_GRID != 4 && PR_STUDIO_AREA_GRID != 8
#error Unsupported deterministic area-light grid
#endif
const int studioAreaSamples = PR_STUDIO_AREA_GRID * PR_STUDIO_AREA_GRID;
const int studioBrdfSamples = 8;

#if defined(PR_PRIMARY_PANEL_SEQUENCE)
#if PR_STUDIO_AREA_GRID != 2 || defined(PR_STUDIO_SECONDARY_GRID) || (PR_PRIMARY_PANEL_SEQUENCE != 8 && PR_PRIMARY_PANEL_SEQUENCE != 16)
#error Primary panel sequences require a 2x2 secondary grid and 8 or 16 primary samples
#endif
layout(constant_id=107) const uint PR_PRIMARY_PANEL_SEQUENCE_SAMPLES=PR_PRIMARY_PANEL_SEQUENCE;
#define PR_STUDIO_SEPARATE_BUDGET
#define PR_STUDIO_FUNCTION residentStudioRadianceBudget
#define PR_STUDIO_PRIMARY_BUDGET 4
#define PR_STUDIO_SECONDARY_BUDGET 2
#define PR_STUDIO_BUDGET_VALID (PR_PRIMARY_PANEL_SEQUENCE_SAMPLES==uint(PR_PRIMARY_PANEL_SEQUENCE))

// Multi-jittered rectangle quadrature. Every equal-area cell and every
// horizontal/vertical fine stratum contains one point. Interleaving the two
// axes breaks the coincident shadow boundaries from collinear grid points.
vec2 studioPanelPoint(int i, int panel) {
#if PR_PRIMARY_PANEL_SEQUENCE == 16
    const int yRank[16]=int[16](4,13,1,8,6,10,2,15,11,0,5,14,7,12,3,9);
#else
    const int yRank[8]=int[8](0,4,6,2,5,1,3,7);
#endif
    vec2 point=(vec2(i,yRank[i])+0.5)/float(PR_PRIMARY_PANEL_SEQUENCE);
#if defined(PR_RESIDENT_PROGRESSIVE) && !defined(PR_PREVIEW_SPARSE_MAIN)
    // Full progressive history only combines matching exposures. The native
    // owner resets this batch index when the camera or scene state changes.
    // Translate within each coarse cell so a long exposure covers its area.
    uint batch=uint(u.options.w)>>1u;
    if(batch!=0u) {
        vec2 divisions=vec2(4,PR_PRIMARY_PANEL_SEQUENCE/4);
        vec2 cell=point*divisions;
        vec2 phase=fract(float(batch)*vec2(0.754877666,0.569840291));
        point=(floor(cell)+fract(fract(cell)+phase))/divisions;
    }
#endif
    // Motion uses one fixed pattern in emitter space, with no previous frame
    // or screen-space noise. All visibility queries use the current scene.
    if(panel==1) point=vec2(1.0-point.y,point.x);
    return 2.0*point-1.0;
}
#elif defined(PR_STUDIO_SECONDARY_GRID)
#if PR_STUDIO_AREA_GRID != 8 || PR_STUDIO_SECONDARY_GRID != 2
#error Only primary 8 / secondary 2 split quadrature is supported
#endif
// Kept in the actual loaded SPIR-V and checked before any device allocation.
layout(constant_id=73) const uint PR_SECONDARY_LIGHT_BUDGET=0x0802u;
#define PR_STUDIO_FUNCTION residentStudioRadianceBudget
#define PR_STUDIO_SEPARATE_BUDGET
#define PR_STUDIO_PRIMARY_BUDGET PR_STUDIO_AREA_GRID
#define PR_STUDIO_SECONDARY_BUDGET PR_STUDIO_SECONDARY_GRID
#define PR_STUDIO_BUDGET_VALID (PR_SECONDARY_LIGHT_BUDGET==0x0802u)
#else
#define PR_STUDIO_FUNCTION residentStudioRadiance
// Default/equal budgets preprocess to the original implementation and calls.
#ifndef PR_LIGHTING_MRT
#define residentStudioRadianceSecondary residentStudioRadiance
#endif
#endif

float studioG1(float cosine, float alpha2) {
    return 2.0 * cosine / (cosine + sqrt(alpha2 + (1.0-alpha2)*cosine*cosine));
}

float studioD(float nh, float a2) {
    // This form avoids losing the small alpha term at the mirror direction.
    float d = max(0.0, 1.0-nh*nh) + a2*nh*nh;
    return a2 / (PI*d*d);
}

float studioMIS(float sampled, float other) {
    if (other <= 0.0) return 1.0;
    float ratio = other / sampled;
    return 1.0 / (1.0 + ratio*ratio);
}

// Sample the distribution of visible microfacet normals (Heitz, JCGT 2018).
// These fixed stratified directions are identical on replay and after reset.
vec3 studioVisibleNormalRotated(vec3 eye, float alpha, int i, int sampleCount, float rotation) {
    vec3 ve = normalize(vec3(alpha*eye.xy, eye.z));
    float xy = dot(ve.xy, ve.xy);
    vec3 t = xy > 1e-12 ? vec3(-ve.y,ve.x,0.0)*inversesqrt(xy) : vec3(1,0,0);
    vec3 b = cross(ve,t);
    float r = sqrt((float(i)+0.5)/float(sampleCount));
    float angle = 2.0*PI*(rotation + 0.0625 + float(bitfieldReverse(uint(i))) * 2.3283064365386963e-10);
    vec2 p = r*vec2(cos(angle),sin(angle));
    p.y = mix(sqrt(max(0.0,1.0-p.x*p.x)), p.y, 0.5*(1.0+ve.z));
    vec3 h = t*p.x + b*p.y + ve*sqrt(max(0.0,1.0-dot(p,p)));
    return normalize(vec3(alpha*h.xy, max(0.0,h.z)));
}
vec3 studioVisibleNormalSample(vec3 eye, float alpha, int i, int sampleCount) {
    return studioVisibleNormalRotated(eye,alpha,i,sampleCount,0.0);
}
vec3 studioVisibleNormal(vec3 eye,float alpha,int i) {
    return studioVisibleNormalSample(eye,alpha,i,studioBrdfSamples);
}

#ifdef PR_RESIDENT_FOOTPRINT_FIELD
vec3 fpFieldEnvironment(vec3 V,float metal){
    vec3 result=vec3(0.0);
    [[dont_unroll]] for(uint k=0u;k<64u;++k){if(k>=fpFieldCount)break;
        vec3 N=fpFieldNormals[k].xyz,albedo=fpFieldColors[k].rgb;
#ifdef PR_RESIDENT_FOOTPRINT_FULL
        V=fpFieldViews[k];
#endif
        float roughness=fpFieldNormals[k].w;
        if(dot(N,V)<=0.0)continue;
        vec3 f0=mix(vec3(.04),albedo,metal),diffuse=(1.0-metal)*albedo;
        float alpha=max(roughness*roughness,.045*.045),a2=alpha*alpha;
        vec3 diffuseEnv=studio.environment.rgb,specularEnv=studio.environment.rgb;
        if(residentEnvironmentEnabled()){
            diffuseEnv=residentEnvironmentDiffuse(N);
            specularEnv=residentEnvironmentSpecular(reflect(-V,N),roughness);
        }
        vec3 value=diffuseEnv*diffuse*(1.0-f0);
        vec3 axis=abs(N.z)<.9?vec3(0,0,1):vec3(0,1,0),T=normalize(cross(axis,N));
        mat3 frame=mat3(T,cross(N,T),N);vec3 eye=transpose(frame)*V;
        [[dont_unroll]] for(int i=0;i<studioBrdfSamples;++i){
            vec3 H=frame*studioVisibleNormal(eye,alpha,i),L=reflect(-V,H);float nl=dot(N,L);
            if(nl<=0.0)continue;
            vec3 F=f0+(1.0-f0)*pow(1.0-clamp(dot(V,H),0.0,1.0),5.0);
            value+=F*(studioG1(nl,a2)/float(studioBrdfSamples))*specularEnv;
        }
        result+=fpFieldColors[k].w*value;
    }
    return result;
}
#endif

#ifdef PR_LIGHTING_MRT
#ifdef PR_LIGHTING_WAVE
layout(constant_id=137) const uint waveStage=0u;
layout(constant_id=139) const uint PR_LIGHTING_BUDGET=0u;
#ifdef PR_LIGHTING_CACHE
layout(constant_id=141) const uint PR_DIFFUSE_MODE=0u;
#else
const uint PR_DIFFUSE_MODE=0u;
#endif
bool splitDiffuse() {return (PR_DIFFUSE_MODE&1u)!=0u;}
layout(constant_id=144) const uint PR_PAIRED_TRANSPORT_ABI=1u;
bool pairedTransport() {return (PR_LIGHTING_BUDGET&16u)!=0u && PR_PAIRED_TRANSPORT_ABI==1u;}
bool lightingAdaptiveIndirect() {
    return (waveStage==3u || waveStage==9u) && (PR_LIGHTING_BUDGET&2u)!=0u;
}
#endif
// Only the primary surface exports deltas. Secondary hits must still return
// their full lighting, including their own visibility and bounce overrides.
struct LightingDeltas { vec3 diffuse; vec3 reflection; };
layout(constant_id=128) const uint PR_LIGHTING_HAS_COAT=1u;
// Eight emitters. Up to 128 visibility bits fit in a single uvec4 at
// 4x4. The 8x8 variant has one pair of 32-bit words per emitter.
#if PR_STUDIO_AREA_GRID == 8
struct PanelVisibility { uvec2 blocked[8]; };
#else
struct PanelVisibility { uvec4 blocked; };
#endif
void clearPanelVisibility(out PanelVisibility v) {
#if PR_STUDIO_AREA_GRID == 8
    for(int j=0;j<8;j++)v.blocked[j]=uvec2(0u);
#else
    v.blocked=uvec4(0u);
#endif
}
bool panelBlocked(inout PanelVisibility v,bool coat,int j,int i,vec3 p,vec3 l,float dist) {
    if(PR_LIGHTING_HAS_COAT==0u)return occluded(p,l,dist);
#if PR_STUDIO_AREA_GRID == 8
    uint bit=1u<<uint(i&31);
    if(coat)return (v.blocked[j][i>>5]&bit)!=0u;
    bool blocked=occluded(p,l,dist);
    if(blocked)v.blocked[j][i>>5]|=bit;
#else
    int k=j*16+i;
    uint bit=1u<<uint(k&31);
    if(coat)return (v.blocked[k>>5]&bit)!=0u;
    bool blocked=occluded(p,l,dist);
    if(blocked)v.blocked[k>>5]|=bit;
#endif
    return blocked;
}
#ifdef PR_STUDIO_SECONDARY_GRID
const int lightingGlossyGrid=PR_STUDIO_SECONDARY_GRID;
const int lightingDiffuseGrid=PR_STUDIO_SECONDARY_GRID;
#else
const int lightingGlossyGrid=PR_STUDIO_AREA_GRID;
// Only the adaptive pipeline specializes this to 2. The default preserves
// the declared primary budget for diffuse continuations as well as glossy.
layout(constant_id=127) const uint PR_LIGHTING_DIFFUSE_GRID=PR_STUDIO_AREA_GRID;
#define lightingDiffuseGrid int(PR_LIGHTING_DIFFUSE_GRID)
#endif

#endif
#ifdef PR_LIGHTING_WAVE
// Private to this invocation. The diffuse shade wave selects a fresh subset
// per bounce, shared by the base and coat so their visibility masks alias.
uint diffusePairMask=0u;
#endif
vec3 PR_STUDIO_FUNCTION(vec3 P, vec3 N, vec3 Ng, vec3 V, vec3 albedo,
                            float metal, float roughness
#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_TRANSPORT)
                            ,bool overrideSpecular,vec3 reflectedRadiance
#endif
#ifdef PR_RESIDENT_INDIRECT
                            ,bool overrideDiffuse,vec3 diffuseIncoming
#endif
#if defined(PR_STUDIO_SEPARATE_BUDGET) || defined(PR_LIGHTING_MRT)
                            ,int areaGrid
#endif
#ifdef PR_LIGHTING_MRT
                            ,bool splitPrimary,out LightingDeltas deltas,inout PanelVisibility visibility,bool coat
#endif
                            ) {
#ifdef PR_PRIMARY_PANEL_SEQUENCE
    int studioAreaSamples=areaGrid==2 ? 4 : PR_PRIMARY_PANEL_SEQUENCE;
#elif defined(PR_STUDIO_SECONDARY_GRID) || defined(PR_LIGHTING_MRT)
    int studioAreaSamples=areaGrid*areaGrid;
#endif
    // Subsample the *existing* quadratures. Each retained node gets the
    // inverse selection probability via the visit count. The two MIS weights
    // below must still use the original counts to preserve the full estimator.
    int panelVisits=studioAreaSamples;
    int brdfVisits=studioBrdfSamples;
#ifdef PR_LIGHTING_WAVE
    bool subset=lightingAdaptiveIndirect() && lightingDiffuseGrid==2;
    // Both original proposal counts stay fixed in the MIS weights. Only
    // the number of visits in the estimator normalization changes.
    bool pairedPanels=waveStage==6u && (PR_LIGHTING_BUDGET&4u)!=0u &&
                      (reuse.frame.w&0x40000000u)!=0u && areaGrid==2;
    // Bit 1 distinguishes a mixed MSAA job; never split primary light there.
    bool pairedPrimary=pairedTransport() && waveStage==0u && areaGrid==4 &&
        (reuse.frame.w&0x40000002u)==0x40000000u && traceCoverage==15u;
    if(pairedPrimary)panelVisits=8;
    if(pairedPanels)panelVisits=2;
    if(pairedPanels && pairedTransport())brdfVisits=4;
    if(subset) {
        panelVisits=2;
        brdfVisits=2;
    }
#endif
    vec3 f0 = mix(vec3(0.04), albedo, metal);
    float nv = max(dot(N,V),1e-5);
    float alpha = max(roughness*roughness, 0.045*0.045);
    float a2 = alpha*alpha;
    float gv = studioG1(nv,a2);
    vec3 diffuse = (1.0-metal)*albedo;
    vec3 diffuseEnvironment = studio.environment.rgb;
    vec3 specularEnvironment = studio.environment.rgb;
#ifdef PR_RESIDENT_DIRECTIONAL_ENVIRONMENT
    if (residentEnvironmentEnabled()) {
        vec3 envN=N,envR=reflect(-V,N);
        float envRough=roughness;
#ifdef PR_LIGHTING_CACHE
        // Indirect replacement is still evaluated once per surface. Use
        // precisely the environment that reflectionDelta will subtract.
        if(waveStage==0u && (PR_LIGHTING_BUDGET&32u)!=0u && traceRate>0u) {
            envN=traceEnvN;
            envR=traceEnvR;
            envRough=coat ? traceEnvRough.y : traceEnvRough.x;
        }
#endif
        diffuseEnvironment = residentEnvironmentDiffuse(envN);
        specularEnvironment = residentEnvironmentSpecular(envR,envRough);
    }
#endif
#ifdef PR_LIGHTING_MRT
    deltas=LightingDeltas(vec3(0.0),vec3(0.0));
    if(splitPrimary) {
        // Keep both environment terms in the reference. Only the differences
        // are noisy, and a blocked environment can produce negative values.
        if(overrideDiffuse)
            deltas.diffuse=(diffuseIncoming-diffuseEnvironment)*diffuse*(1.0-f0);
    } else {
#endif
#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_TRANSPORT)
    if(overrideSpecular) specularEnvironment=reflectedRadiance;
#endif
#ifdef PR_RESIDENT_INDIRECT
    if(overrideDiffuse) diffuseEnvironment=diffuseIncoming;
#endif
#ifdef PR_LIGHTING_MRT
    }
#endif
    vec3 result = diffuseEnvironment*diffuse*(1.0-f0);
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
    if(fpFieldCount>1u)result=fpFieldEnvironment(V,metal);
#endif
    vec3 biasP = P + Ng*u.options.y;
    vec3 axis = abs(N.z) < 0.9 ? vec3(0,0,1) : vec3(0,1,0);
    vec3 T = normalize(cross(axis,N));
    mat3 basis = mat3(T,cross(N,T),N);
    vec3 localEye = transpose(basis)*V;

    for (int j=0; j<studioPanelCount(); ++j) {
        StudioPanel panel = studio.panels[j];
        if (all(lessThanEqual(panel.radiance.rgb,vec3(0.0)))) continue;
        vec3 U = panel.halfU.xyz, W = panel.halfV.xyz;
        vec3 crossUW = cross(U,W);
        float area = studioPanelAreaFactor(panel)*length(crossUW);
        vec3 emitterNormal = normalize(crossUW);
        if (dot(emitterNormal,biasP-panel.position.xyz) <= 0.0) continue;
        for (int visit=0; visit<panelVisits; ++visit) {
            int i=visit;
#ifdef PR_LIGHTING_WAVE
            // Opposite corners retain the centroid of a 2x2 emitter grid.
            // Each panel uses a different bit. Keep i as the visibility key.
            if(subset || pairedPanels)i=(3*visit)^int((diffusePairMask>>uint(j))&1u);
            if(pairedPrimary) {
                // Two per row, column and quadrant. Lens 2 covers the complement.
                int row=visit>>1;
                i=4*row+2*(visit&1)+((row^j^int(reuse.frame.w>>31u))&1);
            }
#endif
#ifdef PR_PRIMARY_PANEL_SEQUENCE
            vec2 ab=areaGrid==2 ? vec2(i&1,i>>1)-vec2(0.5) : studioPanelPoint(i,j);
#elif defined(PR_STUDIO_SECONDARY_GRID) || defined(PR_LIGHTING_MRT)
            vec2 ab;
            if(areaGrid==2) ab=vec2(i&1,i>>1)-vec2(0.5);
            else ab=2.0*(vec2(i%areaGrid,i/areaGrid)+vec2(0.5))/float(areaGrid)-vec2(1.0);
#elif PR_STUDIO_AREA_GRID == 2
            // Preserve the original expression and arithmetic for default output.
            vec2 ab = vec2(i&1,i>>1)-vec2(0.5);
#else
            vec2 ab = 2.0 * (vec2(i % PR_STUDIO_AREA_GRID, i / PR_STUDIO_AREA_GRID) + vec2(0.5))
                      / float(PR_STUDIO_AREA_GRID) - vec2(1.0);
#endif
            ab=studioShapeSample(panel,ab);
            vec3 delta = panel.position.xyz + ab.x*U + ab.y*W - biasP;
            float d2 = dot(delta,delta), dist = sqrt(d2);
            vec3 L = delta/dist;
            float nl = dot(N,L), emit = -dot(emitterNormal,L);
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
            if(emit<=0.0||(fpFieldCount<=1u&&nl<=0.0)||occluded(biasP,L,dist))continue;
#elif defined(PR_LIGHTING_MRT)
            if (nl<=0.0 || emit<=0.0 || panelBlocked(visibility,coat,j,i,biasP,L,dist)) continue;
#else
            if (nl<=0.0 || emit<=0.0 || occluded(biasP,L,dist)) continue;
#endif
            float pdfArea = d2/(area*emit);
            vec3 H = normalize(V+L);
            vec3 F = f0+(1.0-f0)*pow(1.0-clamp(dot(V,H),0.0,1.0),5.0);
            float pdfGGX = studioD(clamp(dot(N,H),0.0,1.0),a2)*gv/(4.0*nv);
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
            if(fpFieldCount>1u&&nl<=0.0)pdfGGX=0.0;
#endif
            float w = studioMIS(float(studioAreaSamples)*pdfArea,float(studioBrdfSamples)*pdfGGX);
            vec3 brdfCos = (1.0-F)*diffuse*(nl/PI) + F*(w*pdfGGX*studioG1(nl,a2));
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
            if(fpFieldCount>1u){vec3 fieldDiffuse,fieldSpecular;fpFieldResponse(V,L,metal,fieldDiffuse,fieldSpecular);
                brdfCos=fieldDiffuse+w*fieldSpecular;}
#endif
#ifdef PR_RESIDENT_DIELECTRIC
            result += panel.radiance.rgb*brdfCos*residentDielectricShadow(biasP,L,dist)/(float(panelVisits)*pdfArea);
#else
            result += panel.radiance.rgb*brdfCos/(float(panelVisits)*pdfArea);
#endif
        }
    }
    for (int visit=0; visit<brdfVisits; ++visit) {
        int i=visit;
#ifdef PR_LIGHTING_WAVE
        // Adjacent GGX indices are half a revolution apart in the original
        // bit-reversed sequence. Retain a pair, not two unrelated directions.
        if(subset)i=2*int((diffusePairMask>>8u)&3u)+visit;
        else if(pairedPanels && pairedTransport()){
            // Keep antipodal pairs together, alternating inner and outer rings.
            int phase=int(((diffusePairMask>>8u)^(reuse.frame.w>>31u))&1u);
            i=visit<2 ? visit+2*phase : visit+4-2*phase;
        }
#endif
        vec3 H = basis*studioVisibleNormal(localEye,alpha,i);
        vec3 L = reflect(-V,H);
        float nl = dot(N,L);
        if (nl<=0.0) continue;
        vec3 F = f0+(1.0-f0)*pow(1.0-clamp(dot(V,H),0.0,1.0),5.0);
        vec3 response = F*(studioG1(nl,a2)/float(brdfVisits));
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
        if(fpFieldCount<=1u)
#endif
        result += response*specularEnvironment;
#ifdef PR_LIGHTING_MRT
#ifdef PR_RESIDENT_REUSE
        // The primary reflected radiance is constant across this quadrature.
        // Factor out its response to defer tracing until visibility is known.
        if(splitPrimary)deltas.reflection+=response;
#else
        if(splitPrimary && overrideSpecular)
            deltas.reflection+=response*(reflectedRadiance-specularEnvironment);
#endif
#endif
        float pdfGGX = studioD(clamp(dot(N,H),0.0,1.0),a2)*gv/(4.0*nv);
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
        if(fpFieldCount>1u){vec3 fieldDiffuse,fieldSpecular;fpFieldResponse(V,L,metal,fieldDiffuse,fieldSpecular);
            response=pdfGGX>0.0?fieldSpecular/(float(brdfVisits)*pdfGGX):vec3(0.0);}
#endif
        for (int j=0; j<studioPanelCount(); ++j) {
            StudioPanel panel = studio.panels[j];
            if (all(lessThanEqual(panel.radiance.rgb,vec3(0.0)))) continue;
            vec3 U = panel.halfU.xyz, W = panel.halfV.xyz;
            vec3 crossUW = cross(U,W);
            float size = length(crossUW);
            vec3 emitterNormal = crossUW/size;
            float emit = -dot(emitterNormal,L);
            if (emit<=0.0) continue;
            float dist = dot(biasP-panel.position.xyz,emitterNormal)/emit;
            if (dist<=u.options.y) continue;
            vec3 offset = biasP+dist*L-panel.position.xyz;
            if (!studioPanelContains(panel,offset,U,W)) continue;
            if (occluded(biasP,L,dist)) continue;
            float pdfArea = dist*dist/(studioPanelAreaFactor(panel)*size*emit);
            float w = studioMIS(float(studioBrdfSamples)*pdfGGX,float(studioAreaSamples)*pdfArea);
#ifdef PR_RESIDENT_DIELECTRIC
            result += response*panel.radiance.rgb*w*residentDielectricShadow(biasP,L,dist);
#else
            result += response*panel.radiance.rgb*w;
#endif
        }
    }
    return result;
}

#ifdef PR_LIGHTING_MRT
// Explicitly thread the hit-local mask through the base and coat calls.
// The selected grid controls BOTH MIS proposal counts in the shared integrator.
vec3 residentStudioRadiance(vec3 P,vec3 N,vec3 Ng,vec3 V,vec3 albedo,float metal,float roughness,
    bool overrideSpecular,vec3 reflectedRadiance,bool overrideDiffuse,vec3 diffuseIncoming,
    out LightingDeltas deltas,inout PanelVisibility visibility,bool coat) {
    return PR_STUDIO_FUNCTION(P,N,Ng,V,albedo,metal,roughness,
        overrideSpecular,reflectedRadiance,overrideDiffuse,diffuseIncoming,
        PR_STUDIO_AREA_GRID,true,deltas,visibility,coat);
}
vec3 residentStudioRadianceSecondary(vec3 P,vec3 N,vec3 Ng,vec3 V,vec3 albedo,float metal,float roughness,
    bool overrideSpecular,vec3 reflectedRadiance,bool overrideDiffuse,vec3 diffuseIncoming,
    inout PanelVisibility visibility,bool coat,int grid) {
    LightingDeltas unused;
#ifdef PR_STUDIO_SEPARATE_BUDGET
    if(!PR_STUDIO_BUDGET_VALID)return vec3(0.0);
#endif
    return PR_STUDIO_FUNCTION(P,N,Ng,V,albedo,metal,roughness,
        overrideSpecular,reflectedRadiance,overrideDiffuse,diffuseIncoming,
        grid,false,unused,visibility,coat);
}
#else
#ifdef PR_STUDIO_SEPARATE_BUDGET
// Both entry points instantiate the SAME integrator. Samples and MIS use the
// selected grid inside that routine; GGX stays eight and shadows remain finite.
vec3 residentStudioRadiance(vec3 P,vec3 N,vec3 Ng,vec3 V,vec3 albedo,float metal,float roughness
#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_TRANSPORT)
    ,bool overrideSpecular,vec3 reflectedRadiance
#endif
#ifdef PR_RESIDENT_INDIRECT
    ,bool overrideDiffuse,vec3 diffuseIncoming
#endif
) {
    if(!PR_STUDIO_BUDGET_VALID)return vec3(0.0);
    return residentStudioRadianceBudget(P,N,Ng,V,albedo,metal,roughness
#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_TRANSPORT)
        ,overrideSpecular,reflectedRadiance
#endif
#ifdef PR_RESIDENT_INDIRECT
        ,overrideDiffuse,diffuseIncoming
#endif
        ,PR_STUDIO_PRIMARY_BUDGET);
}
vec3 residentStudioRadianceSecondary(vec3 P,vec3 N,vec3 Ng,vec3 V,vec3 albedo,float metal,float roughness
#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_TRANSPORT)
    ,bool overrideSpecular,vec3 reflectedRadiance
#endif
#ifdef PR_RESIDENT_INDIRECT
    ,bool overrideDiffuse,vec3 diffuseIncoming
#endif
) {
    if(!PR_STUDIO_BUDGET_VALID)return vec3(0.0);
    return residentStudioRadianceBudget(P,N,Ng,V,albedo,metal,roughness
#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_TRANSPORT)
        ,overrideSpecular,reflectedRadiance
#endif
#ifdef PR_RESIDENT_INDIRECT
        ,overrideDiffuse,diffuseIncoming
#endif
        ,PR_STUDIO_SECONDARY_BUDGET);
}
#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_INDIRECT)
vec3 residentStudioRadianceSecondary(vec3 P,vec3 N,vec3 Ng,vec3 V,vec3 albedo,float metal,float roughness) {
    return residentStudioRadianceSecondary(P,N,Ng,V,albedo,metal,roughness
#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_TRANSPORT)
        ,false,vec3(0.0)
#endif
#ifdef PR_RESIDENT_INDIRECT
        ,false,vec3(0.0)
#endif
    );
}
#endif
#endif

#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_INDIRECT)
// Terminal hit: both optional lobe overrides disabled, no recursive query.
vec3 residentStudioRadiance(vec3 P,vec3 N,vec3 Ng,vec3 V,vec3 albedo,float metal,float roughness) {
    return residentStudioRadiance(P,N,Ng,V,albedo,metal,roughness
#if defined(PR_RESIDENT_REFLECTION) || defined(PR_RESIDENT_TRANSPORT)
        ,false,vec3(0.0)
#endif
#ifdef PR_RESIDENT_INDIRECT
        ,false,vec3(0.0)
#endif
    );
}
#endif
#endif
