// Q05 noisy guides. Included after dielectric types, before transport functions.
#ifdef PR_RESIDENT_GGX
layout(constant_id=83) const uint PR_DIELECTRIC_GUIDES_ABI=2u;
#define PR_EXPECTED_GUIDES_ABI 2u
struct DielectricGuideRecord {vec4 albedo_coverage;vec4 normal_distance;vec4 outcomes;vec4 rough_events;};
#else
layout(constant_id=83) const uint PR_DIELECTRIC_GUIDES_ABI=1u;
#define PR_EXPECTED_GUIDES_ABI 1u
struct DielectricGuideRecord {vec4 albedo_coverage;vec4 normal_distance;vec4 outcomes;};
#endif
layout(set=0,binding=19,std430) buffer DielectricGuideOutput {
    // Each pixel has raw then accumulated record; each record is 48 bytes.
    DielectricGuideRecord records[];
} dielectricGuides;
bool dielectricGuideActive=false,dielectricGuidePathOpen=false;
float dielectricGuidePathWeight=0.0,dielectricGuidePathDistance=0.0;
DielectricGuideRecord dielectricGuideCurrent;

void dielectricGuidesBeginPixel(bool enabledInvocation) {
    // Pilot invocations have no guide output, including no mean initialization.
    dielectricGuideActive=enabledInvocation&&PR_DIELECTRIC_GUIDES_ABI==PR_EXPECTED_GUIDES_ABI&&(dielectric.control.w&2048u)!=0u;
    dielectricGuidePathOpen=false;
    dielectricGuideCurrent.albedo_coverage=vec4(0.0);
    dielectricGuideCurrent.normal_distance=vec4(0.0);
    dielectricGuideCurrent.outcomes=vec4(0.0);
#ifdef PR_RESIDENT_GGX
    dielectricGuideCurrent.rough_events=vec4(0.0);
#endif
}
void dielectricGuidesBeginPixel() {dielectricGuidesBeginPixel(true);}
void dielectricGuidesSkipPixel() {
    if(!dielectricGuideActive)return;
    // A skipped production pixel is NOT a sampled no-surface path. It must
    // have sampling-mask=0: clear only this batch's raw record, retain mean.
    if(dielectricGuidePathOpen||dielectricGuideCurrent.albedo_coverage.w!=0.0||
       any(notEqual(dielectricGuideCurrent.outcomes,vec4(0.0)))){dielectricFail(8u);return;}
    uint pixel=uint(gl_FragCoord.x)+uint(u.clipping.x)*uint(gl_FragCoord.y);
    #ifdef PR_RESIDENT_GGX
    dielectricGuides.records[2u*pixel]=DielectricGuideRecord(vec4(0.0),vec4(0.0),vec4(0.0),vec4(0.0));
#else
    dielectricGuides.records[2u*pixel]=DielectricGuideRecord(vec4(0.0),vec4(0.0),vec4(0.0));
#endif
    dielectricGuideActive=false;
}
void dielectricGuidesBeginPath(float sameRgbPathWeight) {
    if(!dielectricGuideActive)return;
    if(dielectricGuidePathOpen||isnan(sameRgbPathWeight)||isinf(sameRgbPathWeight)||sameRgbPathWeight<=0.0) {
        dielectricFail(8u);return;
    }
    dielectricGuidePathOpen=true;dielectricGuidePathWeight=sameRgbPathWeight;
    dielectricGuidePathDistance=0.0;
}
void dielectricGuidesAdvance(float physicalSegmentMetres) {
    if(!dielectricGuideActive)return;
    if(!dielectricGuidePathOpen||physicalSegmentMetres<0.0||isnan(physicalSegmentMetres)||isinf(physicalSegmentMetres)) {
        dielectricFail(8u);return;
    }
    dielectricGuidePathDistance+=physicalSegmentMetres;
    if(isnan(dielectricGuidePathDistance)||isinf(dielectricGuidePathDistance))dielectricFail(8u);
}
void dielectricGuidesSurface(vec3 actualAlbedo,vec3 actualWorldShadingNormal) {
    if(!dielectricGuideActive)return;
    vec3 N;
    if(!dielectricGuidePathOpen||any(isnan(actualAlbedo))||any(isinf(actualAlbedo))||
       any(lessThan(actualAlbedo,vec3(0.0)))||any(greaterThan(actualAlbedo,vec3(1.0)))||
       !dielectricNormalUnit(actualWorldShadingNormal,N)) {dielectricFail(8u);return;}
    // Unit normal per sample, then average components. Never renormalize mean.
    dielectricGuideCurrent.albedo_coverage+=dielectricGuidePathWeight*vec4(actualAlbedo,1.0);
    dielectricGuideCurrent.normal_distance+=dielectricGuidePathWeight*vec4(N,dielectricGuidePathDistance);
    dielectricGuidePathOpen=false;
}
#ifdef PR_RESIDENT_FOOTPRINT_FIELD
void dielectricGuidesSurfaceField(vec3 meanAlbedo,vec3 meanWorldUnitNormal){
    if(!dielectricGuideActive)return;
    if(!dielectricGuidePathOpen||any(isnan(meanAlbedo))||any(isinf(meanAlbedo))||
        any(lessThan(meanAlbedo,vec3(0.0)))||any(greaterThan(meanAlbedo,vec3(1.0)))||
        any(isnan(meanWorldUnitNormal))||any(isinf(meanWorldUnitNormal))||
        dot(meanWorldUnitNormal,meanWorldUnitNormal)>1.00001){dielectricFail(8u);return;}
    // Weighted mean of actual unit normals at inner reconstruction nodes.
    // Do NOT normalize this mean again; zero is a valid cancelling mean.
    dielectricGuideCurrent.albedo_coverage+=dielectricGuidePathWeight*vec4(meanAlbedo,1.0);
    dielectricGuideCurrent.normal_distance+=dielectricGuidePathWeight*vec4(meanWorldUnitNormal,dielectricGuidePathDistance);
    dielectricGuidePathOpen=false;
}
#endif
// 0 environment, 1 analytic emitter, 2 event truncation, 3 zero-throughput absorption.
void dielectricGuidesOutcome(uint outcome) {
    if(!dielectricGuideActive)return;
    if(!dielectricGuidePathOpen||outcome>3u){dielectricFail(8u);return;}
    dielectricGuideCurrent.outcomes[outcome]+=dielectricGuidePathWeight;
    dielectricGuidePathOpen=false;
}
#ifdef PR_RESIDENT_GGX
void dielectricGuidesNull(){
    if(!dielectricGuideActive)return;
    if(!dielectricGuidePathOpen){dielectricFail(8u);return;}
    dielectricGuideCurrent.rough_events.x+=dielectricGuidePathWeight;dielectricGuidePathOpen=false;
}
#endif
void dielectricGuidesCommitPixel(float currentWeight,float historyWeight) {
    if(!dielectricGuideActive)return;
    float coverage=dielectricGuideCurrent.albedo_coverage.w+dot(dielectricGuideCurrent.outcomes,vec4(1.0));
#ifdef PR_RESIDENT_GGX
    coverage+=dielectricGuideCurrent.rough_events.x;
    if(any(isnan(dielectricGuideCurrent.rough_events))||any(isinf(dielectricGuideCurrent.rough_events))){dielectricFail(8u);return;}
#endif
    if(dielectricGuidePathOpen||abs(coverage-1.0)>2e-4||
       any(isnan(dielectricGuideCurrent.albedo_coverage))||any(isinf(dielectricGuideCurrent.albedo_coverage))||
       any(isnan(dielectricGuideCurrent.normal_distance))||any(isinf(dielectricGuideCurrent.normal_distance))||
       any(isnan(dielectricGuideCurrent.outcomes))||any(isinf(dielectricGuideCurrent.outcomes))||
       isnan(currentWeight)||isinf(currentWeight)||currentWeight<=0.0||
       isnan(historyWeight)||isinf(historyWeight)||historyWeight<0.0){dielectricFail(8u);return;}
    uint pixel=uint(gl_FragCoord.x)+uint(u.clipping.x)*uint(gl_FragCoord.y);
    dielectricGuides.records[2u*pixel]=dielectricGuideCurrent;
    if(historyWeight==0.0) {
        // Reset does not read uninitialized or invalid previous GPU contents.
        dielectricGuides.records[2u*pixel+1u]=dielectricGuideCurrent;
    } else {
        // Ratio avoids overflow in current+history; weights are exactly RGB's.
        float blend=1.0/(1.0+historyWeight/currentWeight);
        DielectricGuideRecord previous=dielectricGuides.records[2u*pixel+1u];
        previous.albedo_coverage+=(dielectricGuideCurrent.albedo_coverage-previous.albedo_coverage)*blend;
        previous.normal_distance+=(dielectricGuideCurrent.normal_distance-previous.normal_distance)*blend;
        previous.outcomes+=(dielectricGuideCurrent.outcomes-previous.outcomes)*blend;
#ifdef PR_RESIDENT_GGX
        previous.rough_events+=(dielectricGuideCurrent.rough_events-previous.rough_events)*blend;
        if(any(isnan(previous.rough_events))||any(isinf(previous.rough_events))){dielectricFail(8u);return;}
#endif
        if(any(isnan(previous.albedo_coverage))||any(isinf(previous.albedo_coverage))||
           any(isnan(previous.normal_distance))||any(isinf(previous.normal_distance))||
           any(isnan(previous.outcomes))||any(isinf(previous.outcomes))){dielectricFail(8u);return;}
        dielectricGuides.records[2u*pixel+1u]=previous;
    }
}
