#include "resident_dielectric_microfacet_guard.glsl"
// Fixed-Ng same-u PRECAST JVP. Include after resident_dielectric_microfacet.glsl.
// Does not modify the production sampler, trace ray, medium, RNG, BSDF or ABI.
// dDdx/dy span one whole camera cell. guardRadius=.5 checks axis half-cell
// endpoints/secants, NOT smoothness everywhere in the two-dimensional cell.
const uint DMF_JVP_OK=0u,DMF_JVP_INPUT=1u,DMF_JVP_GRAZING=2u,DMF_JVP_POLE=3u,
    DMF_JVP_RADICAND=4u,DMF_JVP_NULL=5u,DMF_JVP_CRITICAL=6u,DMF_JVP_BRANCH=7u,
    DMF_JVP_NONFINITE=8u,DMF_JVP_NEIGHBOUR_BRANCH=9u,DMF_JVP_NEIGHBOUR_POLE=10u,
    DMF_JVP_LINEARIZATION=11u,DMF_JVP_DOMAIN=12u,DMF_JVP_NEIGHBOUR_NUMERICAL=13u;
const double DMF_JVP_ROUND=2.8421709430404007434844970703125e-14lf;
struct DmfJvpSample {dvec3 wiWorld,mWorld,dwiDx,dwiDy,dmDx,dmDy;uint event,reason,primalEvaluations;bool valid;};
// Each dvec3 is a scalar (value, dx, dy); a vector has three such scalars.
struct DmfJv {dvec3 x,y,z;};
dvec3 djC(double a){return dvec3(a,0.0lf,0.0lf);}
dvec3 djM(dvec3 a,dvec3 b){return dvec3(a.x*b.x,a.y*b.x+a.x*b.y,a.z*b.x+a.x*b.z);}
dvec3 djD(dvec3 a,dvec3 b,inout uint reason){
    if(b.x==0.0lf||!dmfVector(b)){reason=DMF_JVP_NONFINITE;return djC(0.0lf);}
    double q=a.x/b.x;return dvec3(q,(a.y-q*b.y)/b.x,(a.z-q*b.z)/b.x);
}
dvec3 djS(dvec3 a,inout uint reason){
    if(!dmfVector(a)){reason=DMF_JVP_NONFINITE;return djC(1.0lf);}
    if(a.x<=0.0lf){reason=DMF_JVP_RADICAND;return djC(1.0lf);}
    double s=sqrt(a.x);return dvec3(s,a.y/(2.0lf*s),a.z/(2.0lf*s));
}
DmfJv djV(dvec3 v,dvec3 x,dvec3 y){return DmfJv(dvec3(v.x,x.x,y.x),dvec3(v.y,x.y,y.y),dvec3(v.z,x.z,y.z));}
DmfJv djConst(dvec3 v){return djV(v,dvec3(0.0lf),dvec3(0.0lf));}
dvec3 djDot(DmfJv a,DmfJv b){return djM(a.x,b.x)+djM(a.y,b.y)+djM(a.z,b.z);}
DmfJv djScale(DmfJv a,dvec3 s){return DmfJv(djM(a.x,s),djM(a.y,s),djM(a.z,s));}
DmfJv djAdd(DmfJv a,DmfJv b){return DmfJv(a.x+b.x,a.y+b.y,a.z+b.z);}
DmfJv djNeg(DmfJv a){return DmfJv(-a.x,-a.y,-a.z);}
DmfJv djCross(DmfJv a,DmfJv b){return DmfJv(djM(a.y,b.z)-djM(a.z,b.y),djM(a.z,b.x)-djM(a.x,b.z),djM(a.x,b.y)-djM(a.y,b.x));}
DmfJv djUnit(DmfJv a,inout uint reason){dvec3 s=djS(djDot(a,a),reason);return DmfJv(djD(a.x,s,reason),djD(a.y,s,reason),djD(a.z,s,reason));}
bool djFinite(DmfJv a){return dmfVector(a.x)&&dmfVector(a.y)&&dmfVector(a.z);}
dvec3 djValue(DmfJv a){return dvec3(a.x.x,a.y.x,a.z.x);}
dvec3 djDx(DmfJv a){return dvec3(a.x.y,a.y.y,a.z.y);}
dvec3 djDy(DmfJv a){return dvec3(a.x.z,a.y.z,a.z.z);}
DmfJv djWorld(DmfJv a,dmat3 f,inout uint reason){
    return djUnit(DmfJv(a.x*f[0].x+a.y*f[1].x+a.z*f[2].x,
        a.x*f[0].y+a.y*f[1].y+a.z*f[2].y,a.x*f[0].z+a.y*f[1].z+a.z*f[2].z),reason);
}
bool djClose(dvec3 secant,dvec3 jvp){return length(secant-jvp)<=1e-8lf+1e-3lf*length(jvp);}
DmfJvpSample dmfFixedNgJvp(vec3 incident,vec3 Ng,dvec3 dDdx,dvec3 dDdy,double r,double ni,double nt,dvec3 u,double guardRadius){
    DmfJvpSample result=DmfJvpSample(dvec3(0.0lf),dvec3(0.0lf),dvec3(0.0lf),dvec3(0.0lf),dvec3(0.0lf),dvec3(0.0lf),
        DMF_NULL,DMF_JVP_INPUT,0u,false);
    if(!dmfUnit(incident)||!dmfUnit(Ng)||!dmfVector(dDdx)||!dmfVector(dDdy)||!dmfFinite(guardRadius)||guardRadius<0.0lf||
       !dmfFinite(r)||!dmfFinite(ni)||!dmfFinite(nt)||!dmfVector(u)||r<=0.0lf||
       double(float(r))!=r||double(float(ni))!=ni||double(float(nt))!=nt||any(notEqual(dvec3(vec3(u)),u))||
       !dmfParameters(float(r),float(ni),float(nt))||!dmfInput(vec3(u))||
       any(lessThanEqual(u,dvec3(0.0lf)))||any(greaterThanEqual(u,dvec3(1.0lf))))return result;
    dvec3 D=normalize(dvec3(incident)),N=normalize(dvec3(Ng));dmat3 frame=dmfWorldFrame(N);
    dvec3 wo0=dmfWorldOutgoing(incident,Ng,frame);
    if(wo0.z<0.0lf)return result;
    if(ni==nt){
        // Same-IOR unit-ray differential is exactly the incoming differential.
        result.wiWorld=D;result.mWorld=N;result.dwiDx=dDdx;result.dwiDy=dDdy;
        result.event=DMF_TRANSMISSION;result.reason=DMF_JVP_OK;result.valid=true;return result;
    }
    result.primalEvaluations=1u;
    if(wo0.z==0.0lf){result.reason=DMF_JVP_GRAZING;return result;}
    if(length(wo0.xy)==0.0lf){result.reason=DMF_JVP_POLE;return result;}
    uint reason=DMF_JVP_OK;
    DmfJv d=djUnit(djV(D,dDdx,dDdy),reason);
    DmfJv wo=djUnit(DmfJv(-(d.x*frame[0].x+d.y*frame[0].y+d.z*frame[0].z),
        -(d.x*frame[1].x+d.y*frame[1].y+d.z*frame[1].z),-(d.x*frame[2].x+d.y*frame[2].y+d.z*frame[2].z)),reason);
    wo.x.x=wo0.x;wo.y.x=wo0.y;wo.z.x=wo0.z;
    double alpha=r*r;
    DmfJv view=djUnit(DmfJv(wo.x*alpha,wo.y*alpha,wo.z),reason);
    dvec3 xy=djS(djM(view.x,view.x)+djM(view.y,view.y),reason);
    DmfJv t1=DmfJv(djD(-view.y,xy,reason),djD(view.x,xy,reason),djC(0.0lf)),t2=djCross(view,t1);
    double radius=sqrt(u.x);dvec2 disk=radius*dmfDiskSincos(u.y);
    dvec3 x=djC(disk.x),fraction=.5lf*(djC(1.0lf)+view.z);
    dvec3 y=(djC(1.0lf)-fraction)*sqrt(max(0.0lf,1.0lf-disk.x*disk.x))+fraction*disk.y;
    dvec3 z=djS(djC(1.0lf)-djM(x,x)-djM(y,y),reason);
    DmfJv hemisphere=djAdd(djAdd(djScale(t1,x),djScale(t2,y)),djScale(view,z));
    DmfJv m=djUnit(DmfJv(hemisphere.x*alpha,hemisphere.y*alpha,hemisphere.z),reason);
    dvec3 om=djDot(wo,m);
    if(reason!=DMF_JVP_OK){result.reason=reason;return result;}
    if(!djFinite(m)||!dmfVector(om)){result.reason=DMF_JVP_NONFINITE;return result;}
    if(m.z.x<=0.0lf||om.x<=0.0lf){result.reason=DMF_JVP_NULL;return result;}
    if(om.x>1.0lf){result.reason=DMF_JVP_DOMAIN;return result;}
    double eta=ni/nt,sin2=eta*eta*(1.0lf-om.x)*(1.0lf+om.x);
    if(abs(1.0lf-sin2)<=DMF_JVP_ROUND*max(1.0lf,abs(sin2))){result.reason=DMF_JVP_CRITICAL;return result;}
    double ct,F=dmfFresnel(om.x,ni,nt,ct);
    if(abs(u.z-F)<=DMF_JVP_ROUND){result.reason=DMF_JVP_BRANCH;return result;}
    bool reflected=u.z<F;DmfJv wi;
    if(reflected)wi=djUnit(djAdd(djScale(m,2.0lf*om),djNeg(wo)),reason);
    else{
        if(sin2>=1.0lf||ct==0.0lf){result.reason=DMF_JVP_CRITICAL;return result;}
        double coefficient=eta*eta*om.x/ct;dvec3 transmitted=dvec3(ct,coefficient*om.y,coefficient*om.z);
        wi=djUnit(djAdd(djScale(wo,djC(-eta)),djScale(m,eta*om-transmitted)),reason);
    }
    if(reflected?wi.z.x<=0.0lf:wi.z.x>=0.0lf){result.reason=DMF_JVP_NULL;return result;}
    DmfJv w=djWorld(wi,frame,reason),mw=djWorld(m,frame,reason);
    if(reason!=DMF_JVP_OK||!djFinite(w)||!djFinite(mw)){result.reason=reason==0u?DMF_JVP_NONFINITE:reason;return result;}
    result.event=reflected?DMF_REFLECTION:DMF_TRANSMISSION;
    result.wiWorld=djValue(w);result.mWorld=djValue(mw);result.dwiDx=djDx(w);result.dwiDy=djDy(w);result.dmDx=djDx(mw);result.dmDy=djDy(mw);
    if(guardRadius>0.0lf){
        bool fixedChecksReady=false,fixedValid=false;
        dvec3 derivatives[2]=dvec3[2](dDdx,dDdy);
        for(uint axis=0u;axis<2u;++axis){
            dvec3 a=transpose(frame)*(-D),b=transpose(frame)*(-derivatives[axis]);double b2=dot(b.xy,b.xy);
            if(b2>0.0lf){double t=-dot(a.xy,b.xy)/b2;
                if(abs(t)<=guardRadius&&length(a.xy+t*b.xy)<=DMF_JVP_ROUND*(length(a.xy)+abs(t)*length(b.xy))){result.reason=DMF_JVP_NEIGHBOUR_POLE;return result;}}
            DmfLatentSample points[2];
            for(uint side=0u;side<2u;++side){
                dvec3 raw=D+(side==0u?guardRadius:-guardRadius)*derivatives[axis];
                if(!dmfVector(raw)||length(raw)==0.0lf){result.reason=DMF_JVP_NEIGHBOUR_NUMERICAL;return result;}
                dvec3 local=normalize(transpose(frame)*(-normalize(raw)));
                if(local.z<=0.0lf){result.reason=DMF_JVP_GRAZING;return result;}
                if(!fixedChecksReady){fixedValid=dmfLatentGuardFixedInputs(frame,r,ni,nt,u);fixedChecksReady=true;}
                points[side]=dmfLatentGuardSample(frame,local,r,ni,nt,u,true,fixedValid);++result.primalEvaluations;
                if(!points[side].supported){result.reason=DMF_JVP_NEIGHBOUR_NUMERICAL;return result;}
                if(!points[side].valid||points[side].event!=result.event){result.reason=DMF_JVP_NEIGHBOUR_BRANCH;return result;}
            }
            dvec3 dw=(points[0].wiWorld-points[1].wiWorld)/(2.0lf*guardRadius),dm=(points[0].mWorld-points[1].mWorld)/(2.0lf*guardRadius);
            if(!djClose(dw,axis==0u?result.dwiDx:result.dwiDy)||!djClose(dm,axis==0u?result.dmDx:result.dmDy)){
                result.reason=DMF_JVP_LINEARIZATION;return result;}
        }
    }
    result.reason=DMF_JVP_OK;result.valid=true;return result;
}
