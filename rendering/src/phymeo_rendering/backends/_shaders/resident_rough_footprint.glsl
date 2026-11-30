// Continuous same-uniform fixed-geometric-facet differential. The production
// world sampler/f*cos/pdf and medium transition have already been accepted.
#include "resident_dielectric_microfacet_jvp.glsl"
void fpContinueRough(vec3 incoming,vec3 normal,vec3 outgoing,float r,float ni,float nt,vec3 uniforms,bool reflected){
    dielectricCount(36u,1u);
    bool accepted=false;
    if(fpRay.valid&&fpSurfaceValid){
        DmfJvpSample value=dmfFixedNgJvp(incoming,normal,dvec3(fpRay.dx),dvec3(fpRay.dy),double(r),double(ni),double(nt),dvec3(uniforms),.5lf);
        dielectricCount(37u,value.primalEvaluations);dielectricCount(47u,1u);
        uint event=reflected?DMF_REFLECTION:DMF_TRANSMISSION;
        vec3 dx=vec3(value.dwiDx),dy=vec3(value.dwiDy);
        accepted=value.valid&&value.event==event&&fpFinite(dx)&&fpFinite(dy);
        if(accepted)fpRay=FpRay(fpPx,fpPy,dx,dy,true);
    }
    if(!accepted){
        // Chart/branch/critical/nonlinear uncertainty is a filter fallback,
        // NOT a BSDF null, stack repair, new branch or re-sampling operation.
        fpWholePeriod=true;fpRay.valid=false;fpConservative();dielectricCount(38u,1u);
    }
}
