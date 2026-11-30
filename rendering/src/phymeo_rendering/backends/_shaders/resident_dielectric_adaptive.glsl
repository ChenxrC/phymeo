// Q04 independent pilot allocation. Header64B + 32B per pixel.
layout(constant_id=84) const uint PR_DIELECTRIC_ADAPTIVE_ABI=1u;
struct DielectricSamplingRecord {uvec4 counts;vec4 moments;};
#ifndef PR_ADAPTIVE_BINDING
#define PR_ADAPTIVE_BINDING 18
#endif
#ifdef PR_ADAPTIVE_COMPUTE
layout(set=0,binding=PR_ADAPTIVE_BINDING,std430) buffer
#else
layout(set=0,binding=PR_ADAPTIVE_BINDING,std430) readonly buffer
#endif
DielectricSamplingState {
    uvec4 budgets; // ABI, min production, max production/global, pilot batches
    vec4 errors; // absolute/relative pre-exposure luminance error, floor, interval
    uvec4 dispatch; // width, height, small index, phase (1 pilot, 0 production)
    uvec4 counters; // active pixels, invalid, reserved, reserved
    DielectricSamplingRecord pixels[];
} dielectricSampling;
bool dielectricAdaptiveSchedule(DielectricSamplingRecord s,uint index){
    return s.counts.x< s.counts.y ||
        (((index+1u)%uint(dielectricSampling.errors.w))==0u && s.counts.x<dielectricSampling.budgets.z);
}
#ifndef PR_ADAPTIVE_COMPUTE
bool dielectricAdaptiveInvocationActive=true;
bool dielectricAdaptiveEnabled(){
    if((dielectric.control.w&4096u)==0u)return false;
    if(PR_DIELECTRIC_ADAPTIVE_ABI!=1u||dielectricSampling.budgets.x!=1u){dielectricFail(8u);return false;}
    return true;
}
bool dielectricAdaptivePilot(){
    if(!dielectricAdaptiveEnabled())return false;
    return dielectricSampling.dispatch.w==1u;
}
bool dielectricAdaptiveBeginPixel(){
    dielectricAdaptiveInvocationActive=true;
    if(!dielectricAdaptiveEnabled())return true;
    uint pixel=uint(gl_FragCoord.x)+uint(u.clipping.x)*uint(gl_FragCoord.y);
    if(dielectricAdaptivePilot())return true;
    dielectricAdaptiveInvocationActive=dielectricAdaptiveSchedule(dielectricSampling.pixels[pixel],uint(u.options.w));
    return dielectricAdaptiveInvocationActive;
}
uint dielectricAdaptiveSalt(){
    // An odd multiplication permutes uint32: these bounded uint domains are
    // disjoint, including production0 salt0. Never encode phase in FP32 UBO.
    return ((dielectricAdaptivePilot()?65536u:0u)+uint(u.options.w))*0x9e3779b9u;
}
float dielectricAdaptiveHistoryWeight(){
    if(!dielectricAdaptiveEnabled())return (dielectric.control.w&1024u)!=0u?float(uint(u.options.w)):0.0;
    if(dielectricAdaptivePilot())return 0.0;
    uint pixel=uint(gl_FragCoord.x)+uint(u.clipping.x)*uint(gl_FragCoord.y);
    return float(dielectricSampling.pixels[pixel].counts.x);
}
#endif
