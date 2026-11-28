// Q05 noisy guides. Included after dielectric types, before transport functions.
layout(constant_id=83) const uint PR_DIELECTRIC_GUIDES_ABI=1u;
struct DielectricGuideRecord {vec4 albedo_coverage;vec4 normal_distance;vec4 outcomes;};
layout(set=0,binding=19,std430) buffer DielectricGuideOutput {
    // Each pixel has raw then accumulated record; each record is 48 bytes.
    DielectricGuideRecord records[];
} dielectricGuides;
bool dielectricGuideActive=false,dielectricGuidePathOpen=false;
float dielectricGuidePathWeight=0.0,dielectricGuidePathDistance=0.0;
DielectricGuideRecord dielectricGuideCurrent;

void dielectricGuidesBeginPixel(bool enabledInvocation) {
    // Pilot invocations have no guide output, including no mean initialization.
    dielectricGuideActive=enabledInvocation&&PR_DIELECTRIC_GUIDES_ABI==1u&&(dielectric.control.w&2048u)!=0u;
    dielectricGuidePathOpen=false;
    dielectricGuideCurrent.albedo_coverage=vec4(0.0);
    dielectricGuideCurrent.normal_distance=vec4(0.0);
    dielectricGuideCurrent.outcomes=vec4(0.0);
}
void dielectricGuidesBeginPixel() {dielectricGuidesBeginPixel(true);}
void dielectricGuidesSkipPixel() {
    if(!dielectricGuideActive)return;
    // A skipped production pixel is NOT a sampled no-surface path. It must
    // have sampling-mask=0: clear only this batch's raw record, retain mean.
    if(dielectricGuidePathOpen||dielectricGuideCurrent.albedo_coverage.w!=0.0||
       any(notEqual(dielectricGuideCurrent.outcomes,vec4(0.0)))){dielectricFail(8u);return;}
    uint pixel=uint(gl_FragCoord.x)+uint(u.clipping.x)*uint(gl_FragCoord.y);
    dielectricGuides.records[2u*pixel]=DielectricGuideRecord(vec4(0.0),vec4(0.0),vec4(0.0));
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
// 0 environment, 1 analytic emitter, 2 event truncation, 3 zero-throughput absorption.
void dielectricGuidesOutcome(uint outcome) {
    if(!dielectricGuideActive)return;
    if(!dielectricGuidePathOpen||outcome>3u){dielectricFail(8u);return;}
    dielectricGuideCurrent.outcomes[outcome]+=dielectricGuidePathWeight;
    dielectricGuidePathOpen=false;
}
void dielectricGuidesCommitPixel(float currentWeight,float historyWeight) {
    if(!dielectricGuideActive)return;
    float coverage=dielectricGuideCurrent.albedo_coverage.w+dot(dielectricGuideCurrent.outcomes,vec4(1.0));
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
        if(any(isnan(previous.albedo_coverage))||any(isinf(previous.albedo_coverage))||
           any(isnan(previous.normal_distance))||any(isinf(previous.normal_distance))||
           any(isnan(previous.outcomes))||any(isinf(previous.outcomes))){dielectricFail(8u);return;}
        dielectricGuides.records[2u*pixel+1u]=previous;
    }
}
