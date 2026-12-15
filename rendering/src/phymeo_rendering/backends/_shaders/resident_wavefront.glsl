// A 128x128 subtile owns at most four distinct surfaces per pixel. The
// indirect dispatch records are (glossy, diffuse intersections, diffuse
// hits, diffuse gather). The intersections use Y for the 16 angular strata.
layout(constant_id=136) const uint PR_WAVE_ABI=1u;
layout(set=1,binding=31,std430) buffer LightWaves {
    uvec4 dispatches[4];
    uint words[];
} waves;

// Glossy job + three response floats, diffuse job, hit queue indices,
// and 16 packed hit records per surface. After shading, radiance replaces
// the hit in-place. All values keep their original 32-bit precision.
uint capacity() {return 4u*reuse.tile.z*reuse.tile.w;}
// Split glossy jobs grow inwards from opposite ends of the same bank.
// They share a capacity since each surface goes to exactly one queue.
// Extra indirect headers after dispatches[] use words in groups of four.
bool splitGlossy() {return (PR_LIGHTING_BUDGET&1u)!=0u;}
uint waveBase() {
#ifdef PR_LIGHTING_CACHE
    return splitDiffuse()?12u:8u; // protected, reflected, optional diffuse terminal
#else
    return splitGlossy()?4u:0u;
#endif
}
uint glossyIndex(uint i,bool full) {return waveBase()+4u*(full?capacity()-1u-i:i);}
uint diffuseIndex(uint i) {return waveBase()+4u*capacity()+i;}
uint hitIndex(uint i) {return waveBase()+5u*capacity()+i;}
// Threads visit adjacent packets within one angular stratum. Store
// each stratum contiguously instead of striding 256 bytes per lane.
uint recordIndex(uint ray) {
    return waveBase()+21u*capacity()+4u*((ray&15u)*waves.dispatches[1].w+(ray>>4u));
}
void writeRecord(uint offset,uvec4 value) {
    for(uint i=0;i<4;i++)waves.words[offset+i]=value[i];
}
uvec4 readRecord(uint offset) {
    return uvec4(waves.words[offset],waves.words[offset+1],waves.words[offset+2],waves.words[offset+3]);
}
const uint QUAD=0x80000000u;
const uint INTERLEAVE=0x40000000u;
uint cleanJob(uint job) {return job&~QUAD;}
uint sampleBase(uint job) {return 4u*(cleanJob(job)>>4u);}
uint anchor(uint job) {return sampleBase(job)+uint(findLSB(job&15u));}
ivec2 wavePixel(uint job) {
    uint pixel=cleanJob(job)>>4u;
    return ivec2(reuse.tile.xy+uvec2(pixel%reuse.tile.z,pixel/reuse.tile.z));
}

// Preserve locality within each spatial workgroup. Pack live lanes by
// outgoing octant before one global reservation per non-empty group.
shared uint counts[8],starts[8],baseIndex;
uint reserveWave(uint queue,bool live,vec3 direction) {
    uint lane=gl_LocalInvocationIndex;
    if(lane<8u)counts[lane]=0u;
    barrier();
    uint key=(direction.x<0.?1u:0u)|(direction.y<0.?2u:0u)|(direction.z<0.?4u:0u);
    uint rank=0u;
    if(live)rank=atomicAdd(counts[key],1u);
    barrier();
    if(lane==0u) {
        uint n=0u;
        for(uint i=0;i<8;i++){starts[i]=n;n+=counts[i];}
        if(n!=0u && queue==4u) {
            baseIndex=atomicAdd(waves.words[3],n);
            atomicMax(waves.words[0],(baseIndex+n+63u)/64u);
        } else if(n!=0u) {
            baseIndex=atomicAdd(waves.dispatches[queue].w,n);
            uint end=baseIndex+n;
            atomicMax(waves.dispatches[queue].x,(end+63u)/64u);
            if(queue==1u)atomicMax(waves.dispatches[3].x,(end+63u)/64u);
        } else baseIndex=0u;
    }
    barrier();
    uint index=baseIndex+starts[key]+rank;
    barrier();
    return index;
}

vec3 applyDiffuse(vec3 incoming,vec3 N,vec3 V,float metal,vec3 albedo,float coat) {
    vec3 env=residentEnvironmentEnabled()?residentEnvironmentDiffuse(N):studio.environment.rgb;
    vec3 d=(incoming-env)*((1.-metal)*albedo)*(1.-mix(vec3(.04),albedo,metal));
    if(coat>0.)d=layeredClearcoat(d,vec3(0.),dot(N,V),coat);
    return d;
}

#ifdef PR_LIGHTING_CACHE
// Only the ray count follows history. No old color is copied. The
// previous raw image is immutable during both aperture views.
const uint LOW_RAYS=1u<<28u, HIGH_RAYS=1u<<29u;
// Glossy intersections consume at most 8 of the 16 hit-list words per
// MSAA slot. The remaining half is free until diffuse tracing starts.
uint packetInfo(uint pixel){return hitIndex(8u*capacity()+pixel);}
uint packetCount(uint pixel){return waves.words[packetInfo(pixel)];}
uint reflectionBudget(vec3 N,float rough,float depth,vec3 base) {
    if(reuse.frame.z!=1u || traceCoverage!=15u || rough<.15)return 0u;
    uvec2 p=uvec2(traceCenter);
    if(any(equal(p,uvec2(0))) || any(greaterThanEqual(p+1u,reuse.frame.xy)))return 0u;
    uint stride=reuse.frame.x,idx=p.y*stride+p.x;
    CachedLighting a=prior.raw[idx];
    if(!(a.guide.w>0. && a.specular.w==float(ids.y+1u) && dot(N,a.guide.xyz)>.97 &&
         abs(a.diffuse.w-rough)<.05 && abs(a.base.w-depth)<.012*depth))return 0u;
    const vec3 lum=vec3(.2126,.7152,.0722);
    float scale=max(1e-7,dot(max(abs(base),abs(a.base.rgb)),lum));
    if(dot(abs(base-a.base.rgb),lum)>.25*scale)return 0u;
    float center=dot(a.specular.rgb,lum);
    float sum=0.,squares=0.;
    uint taps[4]=uint[](idx-1u,idx+1u,idx-stride,idx+stride);
    for(int k=0;k<4;k++) {
        CachedLighting b=prior.raw[taps[k]];
        if(!(b.guide.w>0. && a.specular.w==b.specular.w && dot(N,b.guide.xyz)>.998 &&
             abs(b.base.w-a.base.w)<.012*depth && abs(b.diffuse.w-rough)<.065))return 0u;
        float y=dot(b.specular.rgb,lum)-center;
        sum+=y;
        squares+=y*y;
    }
    // Population variance of the center and four neighbors. Subtracting
    // the center first avoids cancellation for bright, uniform reflectors.
    float variance=max(0.,.2*squares-.04*sum*sum);
    if(variance>.0324*scale*scale)return HIGH_RAYS;
    if(variance<.0009*scale*scale)return LOW_RAYS;
    return 0u;
}
#endif

#ifdef PR_LIGHTING_CACHE
// Two-sample boundaries keep exactly their own raster positions. Each
// standard sample owns its quadrant for the angular integration.
vec2 subpixelOffset(uint i,uint rate) {
    const vec2 taps[4]=vec2[4](vec2(-1,-3),vec2(3,-1),vec2(-3,1),vec2(1,3));
    traceCentroid=vec2(0.);
    traceExtent=vec2(.5);
    if(traceCoverage!=15u) {
        if(rate==1u) {
            for(uint m=traceCoverage;m!=0u;m&=m-1u)traceCentroid+=taps[findLSB(m)];
            traceCentroid*=.125/float(bitCount(traceCoverage));
            return traceCentroid;
        }
        vec2 a=taps[findLSB(traceCoverage)]*.125,b=taps[findMSB(traceCoverage)]*.125;
        traceCentroid=.5*(a+b);
        vec2 tap=i==0u?a:b;
        traceCell=sign(tap)*.25;
        return tap;
    }
    if(rate==2u) {
        vec3 x=traceSlopes[0],y=traceSlopes[1];
        vec2 axis=dot(x,x)>=dot(y,y) ? vec2(1,0) : vec2(0,1);
        traceCell=axis*(i==0u ? .25 : -.25);
        traceExtent=1.-.5*axis;
        return traceCell;
    }
    traceCell=sign(taps[i])*.25;
    return taps[i]*.125;
}
#endif

void wavePrimary() {
    uint job=0u;
    uint budget=0u;
    vec3 N,Ng,face,albedo,topResponse=vec3(0.),glossAxis=vec3(0.),diffuseAxis=vec3(0.);
    float roughness;
    vec2 coat;
    bool glossy=false,diffuse=false,protect=false,interleave=false;
    if(loadSurface(job,N,Ng,face,albedo,roughness,coat)) {
        vec3 V=normalize(u.camera.xyz-worldPosition);
        uint rate=1u;
        vec2 lobes=vec2(roughness,coat.y);
#ifdef PR_LIGHTING_CACHE
        vec2 authored=lobes;
        if((PR_LIGHTING_BUDGET&32u)!=0u && PR_SUBPIXEL_ABI==1u && traceRate>0u) {
            rate=traceRate;
            if(rate==2u)atomicAdd(reflectionHistory.totals.y,1u);
            if(rate==4u)atomicAdd(reflectionHistory.totals.w,1u);
            traceEnvN=N;
            traceEnvR=reflect(-V,N);
            traceEnvRough=lobes;
            authored=vec2(scene.instances[ids.y].colorRoughness.w,scene.instances[ids.y].material.z);
            // Restore authored lobes; include only the variance unresolved
            // by the smaller footprint, not a second full-pixel filter.
            vec2 a=authored*authored,b=lobes*lobes;
            lobes=sqrt(sqrt(mix(a*a,b*b,1./float(rate*rate))));
        }
#endif
        vec3 response=vec3(0.),color=vec3(0.);
        for(uint i=0u;i<rate;++i) {
            vec3 P=worldPosition,S=N,G=Ng,E=V;
#ifdef PR_LIGHTING_CACHE
            if((PR_LIGHTING_BUDGET&32u)!=0u && traceRate>0u) {
                vec2 offset=subpixelOffset(i,rate);
                traceRoughness=authored.x;
                vec2 ray=(traceCenter+offset-u.intrinsics.zw)*vec2(1,-1)/u.intrinsics.xy;
                vec3 D=transpose(mat3(u.view))*vec3(ray,-1.);
                float den=dot(D,face);
                if(den<-.01) {
                    P=u.camera.xyz+D*(dot(worldPosition-u.camera.xyz,face)/den);
                    S=normalize(N+traceSlopes*(offset-traceCentroid));
                    G=S;
                    E=normalize(-D);
                }
            }
#endif
            PanelVisibility panels;
            clearPanelVisibility(panels);
            vec3 weight;
            vec3 sampleColor=lightingReference(P,S,G,E,albedo,metalRough.x,lobes.x,panels,false,weight);
            response+=weight;
            if(coat.x>0.) {
#ifdef PR_LIGHTING_CACHE
                traceRoughness=authored.y;
#endif
                vec3 top=lightingReference(P,S,G,E,vec3(.04),1.,lobes.y,panels,true,weight);
                topResponse+=weight;
                sampleColor=layeredClearcoat(sampleColor,top,dot(S,E),coat.x);
            }
            color+=sampleColor;
        }
        color/=float(rate);
        response/=float(rate);
        topResponse/=float(rate);
        bool valid=any(notEqual(face,vec3(0.)));
        bool hasDiffuse=metalRough.x<1. && any(greaterThan(albedo,vec3(0.)));
        LightingDeltas d=LightingDeltas(vec3(0.),vec3(0.));
        bool cached=valid && lookupLighting(N,roughness,color,hasDiffuse,d);
        glossy=valid && u.counts.z!=0u && (!cached || reuse.frame.z!=2u);
#ifdef PR_LIGHTING_CACHE
        if(tracksReflection() && cached && reuse.frame.z==2u && (job&15u)==15u) {
            uint phase=reuse.frame.w&1u;
            for(uint lobe=0u;lobe<2u;++lobe) {
                uvec4 g=reflectionHistory.data[motionIndex(phase)+lobe];
                // The scene has stopped. Never propagate the last velocity.
                g.y=0u;
                g.z=(g.z&65535u)|(g.z<<16u);
                g.w=(g.w&0xffff0000u)|(packHalf2x16(vec2(log2(-(u.view*vec4(worldPosition,1.)).z),0.))&65535u);
                reflectionHistory.data[motionIndex(1u-phase)+lobe]=g;
            }
        }
#endif
        if(splitGlossy() && glossy) {
            // Protect narrow lobes, strong Fresnel and high-contrast edges.
            // History is only a conservative trigger, never a light source.
            float topGain=coat.x*max(topResponse.r,max(topResponse.g,topResponse.b));
            float peak=max(topGain,max(response.r,max(response.g,response.b)));
            // The clear layer may be very sharp but return little energy.
            // Do not promote the entire underlying rough lobe in that case.
            protect=roughness<.105 || (coat.y<.105 && topGain>.4) ||
                    (peak>.55 && roughness<.2) || ((job&15u)!=15u && peak>.65);
            if(!protect && reuse.frame.z!=0u && peak>.25) {
                uvec2 xy=uvec2(traceCenter);
                CachedLighting old=prior.raw[xy.y*reuse.frame.x+xy.x];
                vec3 contrast=abs(color-old.base.rgb);
                protect=old.guide.w>=1. && old.specular.w==float(ids.y+1u) &&
                        any(greaterThan(contrast,.25*max(abs(color),vec3(1e-6))));
            }
        }
        vec3 rho=(1.-metalRough.x)*albedo*(1.-mix(vec3(.04),albedo,metalRough.x));
        diffuse=valid && u.counts.z!=0u && !cached && any(greaterThan(rho,vec3(0.)));
        if(!cached && !diffuse)d.diffuse=applyDiffuse(vec3(0.),N,V,metalRough.x,albedo,coat.x);
#ifdef PR_LIGHTING_CACHE
        // A lens can only share a full, independent surface. Mixing a reused
        // lane into an adaptive quad would let its gather overwrite the lane.
        if(diffuse && (job&15u)==15u && (PR_DIFFUSE_MODE&2u)!=0u &&
           (reuse.frame.w&0x80000000u)!=0u) {
            job=cleanJob(job);
            vec3 incomingDelta;
            if(lookupAperture(N,roughness,color,incomingDelta)){
                d.diffuse=incomingDelta;
                diffuse=false;
            }
        }
#endif
        // A group that might consult temporal history must never combine
        // cached and newly traced samples. Refresh groups are 16x16 aligned.
        uvec2 p=uvec2(traceCenter);
        bool mayReuse=reuse.frame.z!=0u && (((p.x>>4u)^(p.y>>4u)^reuse.frame.w)&1u)!=0u;
        // Metal is constant for an instance. Keep the full sample sequence
        // on conducting surfaces even when a small diffuse lobe remains.
        if(mayReuse || metalRough.x>.2)job=cleanJob(job);
        if((job&QUAD)!=0u && ((p.x|p.y)&1u)!=0u)diffuse=false;
        float depth=-(u.view*vec4(worldPosition,1.)).z;
#ifdef PR_LIGHTING_CACHE
        if(varianceBudget() && glossy && !protect && (job&15u)==15u)
            budget=reflectionBudget(N,roughness,depth,color);
        if((PR_DIFFUSE_MODE&8u)!=0u && diffuse && (reuse.frame.w&0x40000000u)!=0u && (job&QUAD)==0u) {
            // The receiver throughput includes the resolved MSAA footprint.
            float impact=max(rho.x,max(rho.y,rho.z))*(float(bitCount(job&15u))*.25);
            interleave=impact<.36;
        }
#endif
        storeSurface(cleanJob(job),TraceHit(vec4(color,depth),vec4(d.diffuse,roughness),
            vec4(glossy?response:d.reflection,float(ids.y+1u)),vec4(N,cached?2.:(interleave?3.:1.))));
#ifdef PR_LIGHTING_CACHE
        if(varianceBudget() && reuse.frame.z==1u && (job&1u)!=0u) {
            uint count=budget==0u?4u:(budget==LOW_RAYS?2u:8u);
            bool eligible=glossy && !protect && (job&15u)==15u && roughness>=.29;
            if(coat.x>0. && coat.y!=roughness)count|=16u;
            waves.words[packetInfo(cleanJob(job)>>4u)]=eligible?count:0u;
        }
#endif
        glossAxis=reflect(-V,N);diffuseAxis=N;
    }
#ifdef PR_LIGHTING_CACHE
    if(varianceBudget()) {
        // Prioritize matching loop lengths, retaining the azimuth bins
        // for the common four-sample group.
        glossAxis.z=budget==0u?-1.:1.;
        if(budget!=0u)glossAxis.y=budget==HIGH_RAYS?-1.:1.;
    }
#endif
    uint g=reserveWave(0u,glossy && !protect,glossAxis);
    if(splitGlossy()) {
        uint full=reserveWave(4u,protect,glossAxis);
        if(protect)g=full;
    }
    if(glossy)writeRecord(glossyIndex(g,protect),uvec4(cleanJob(job)|budget,floatBitsToUint(topResponse)));
    uint d=reserveWave(1u,diffuse,diffuseAxis);
    if(diffuse)waves.words[diffuseIndex(d)]=job|(interleave?INTERLEAVE:0u);
}

#ifdef PR_LIGHTING_CACHE
// Contact tests run in the query dispatch. Only unresolved hits enter the
// expensive material and terminal-lighting dispatch. Gather uses VNDF order.
void scheduleReflections(uint job,bool full,bool two,vec3 N,vec3 V) {
    bool packet=checkHistory && (reflectionOptions()&1u)!=0u;
    bool complete=packet && pendingMask==matchedMask && pendingMask!=0u;
    if(packet) {
        atomicAdd(reflectionHistory.counts.x,1u);
        if(complete)atomicAdd(reflectionHistory.counts.y,1u);
    }
    if(!complete) {
        if(checkHistory && (reflectionOptions()&2u)!=0u) {
            atomicAdd(reflectionHistory.counts.z,bitCount(pendingMask));
            atomicAdd(reflectionHistory.counts.w,bitCount(matchedMask));
        } else matchedMask=0u;
    }
    atomicAdd(reflectionHistory.totals.x,numRays);
    if(savedQueries!=0u)atomicAdd(reflectionHistory.totals.y,savedQueries);
    if(pendingMask!=0u)atomicAdd(reflectionHistory.totals.z,bitCount(pendingMask));
    if(matchedMask!=0u)atomicAdd(reflectionHistory.totals.w,bitCount(matchedMask));
    for(uint mask=matchedMask;mask!=0u;mask&=mask-1u) {
        uint r=findLSB(mask);
        uvec4 e=reflectionHistory.data[historyBase+r];
        vec3 incoming=vec3(unpackHalf2x16(e.w),unpackHalf2x16(e.x).y);
        writeRecord(glossyRecord(rayBase+r)+4u,uvec4(floatBitsToUint(incoming),0u));
    }
    bool writeHistory=historyBase!=0u && matchedMask==0u && savedQueries==0u;
    if(writeHistory) {
        uint slot=uint(hits[anchor(job)].specular.w)-1u;
        reflectionHistory.data[historyBase-1u]=uvec4(cacheTag(),slot|(full?QUAD:0u)|(two?0x40000000u:0u),
            packDirection(N),packDirection(V));
        // Invalidate untraced directions too. A later hit may replace a miss.
        for(uint r=0;r<cacheWidth()*(two?2u:1u);++r)
            if((pendingMask&(1u<<r))==0u)
                reflectionHistory.data[historyBase+r]=uvec4((skyMask&(1u<<r))!=0u?0xffffffffu:0u);
    }
    uint remaining=pendingMask&~matchedMask;
    if(remaining==0u)return;
    uint n=bitCount(remaining),dst=atomicAdd(waves.words[7],n);
    atomicMax(waves.words[4],(dst+n+63u)/64u);
    for(;remaining!=0u;remaining&=remaining-1u) {
        uint r=findLSB(remaining);
        uint task=varianceBudget()?(job<<4u)|r:rayBase+r;
        waves.words[hitIndex(dst++)]=task|(full?QUAD:0u)|(writeHistory?0x40000000u:0u);
    }
}

void shadeReflections(uint i) {
    if(i>=waves.words[7])return;
    uint task=waves.words[hitIndex(i)];
    uint ray=task&0x3fffffffu;
    uint job;
    if(varianceBudget()){
        job=ray>>4u;
        ray=8u*anchor(job)+(ray&15u);
    } else job=waves.words[waveBase()+4u*(ray>>3u)];
    ivec2 p=wavePixel(job);
    vec3 P=texelFetch(surfacePosition,p,findLSB(job&15u)).xyz;
    traceCenter=vec2(p)+.5;
    uint addr=glossyRecord(ray);
    vec3 L=uintBitsToFloat(readRecord(addr).xyz);
    uvec4 record=readRecord(addr+4u);
    int grid=splitGlossy() && (task&QUAD)==0u ? 2 : lightingGlossyGrid;
    if((PR_LIGHTING_BUDGET&4u)!=0u) {
        // Derive the same diagonal from the pixel and lobe, independent
        // of queue order. The second lens selects the opposite diagonal.
        uint local=varianceBudget()?(task&15u):(ray&7u);
        diffusePairMask=indirectHash(DIFFUSE_PIXEL_SEED(uvec2(p))^(local*0x91375cdfu));
        if((reuse.frame.w&0x80000000u)!=0u)diffusePairMask^=0xffu;
    }
    BounceSurface h;
    vec3 incoming;
    residentShadeIntersection(P,L,record,true,incoming,h,grid);
    uint key=0u;
    if(tracksReflection() && h.valid && record.x<65535u)
        key=(record.x+1u)|(packHalf2x16(vec2(0.,distance(P,h.P)))&0xffff0000u);
    writeRecord(addr+4u,uvec4(floatBitsToUint(incoming),key));
    if((task&0x40000000u)!=0u) {
        uvec4 entry=uvec4(0);
        if(h.valid && record.x<65535u && all(lessThanEqual(abs(incoming),vec3(65504.))))
            entry=uvec4((record.x+1u)|packHalf2x16(vec2(0.,incoming.z)),record.y,
                        packUnorm2x16(uintBitsToFloat(record.zw)),packHalf2x16(incoming.xy));
        reflectionHistory.data[cacheIndex(uvec2(p))+1u+(ray&7u)]=entry;
    }
}
#endif


void waveGlossy(uint i) {
    bool full=waveStage==5u || waveStage==8u;
    if(i>=(full?waves.words[3]:waves.dispatches[0].w))return;
    uvec4 task=readRecord(glossyIndex(i,full));
    uint job=task.x;
    int count=int(u.camera.w)-32;
#ifdef PR_LIGHTING_CACHE
    if(varianceBudget()){
        traceCoverage=job&15u;
        count=(job&HIGH_RAYS)!=0u?8:(job&LOW_RAYS)!=0u?2:4;
        job&=~(LOW_RAYS|HIGH_RAYS);
    }
#endif
    ivec2 p=wavePixel(job);traceCenter=vec2(p)+.5;
    int k=findLSB(job&15u);
    vec3 P=texelFetch(surfacePosition,p,k).xyz;
    vec4 nr=texelFetch(surfaceNormal,p,k);
    vec3 N=nr.xyz,V=normalize(u.camera.xyz-P),face=texelFetch(surfaceFace,p,k).xyz;
    float coat=texelFetch(surfaceMaterial,p,k).w;
#ifdef PR_LIGHTING_CACHE
    // Each MSAA sample owns space for eight rays. Only surfaces covering
    // all four samples can use 16, so the next sample is always free.
    rayBase=(varianceBudget()?anchor(job):(full?capacity()-1u-i:i))*8u;
    lobeStart=0u;
    bool two=coat>0. && texelFetch(surfaceGeometry,p,k).w!=nr.w;
    if(waveStage<6u) {
        if(varianceBudget() && count!=4){
            uint lobes=two?2u:1u;
            if(count==2){
                atomicAdd(reflectionHistory.counts.x,1u);
                atomicAdd(reflectionHistory.counts.z,2u*lobes);
            } else {
                atomicAdd(reflectionHistory.counts.y,1u);
                atomicAdd(reflectionHistory.counts.w,4u*lobes);
            }
        }
        pendingMask=matchedMask=historyBase=0u;
        savedQueries=skyMask=numRays=0u;
        checkHistory=false;
        if((job&15u)==15u && cacheLens()!=0u && PR_REFLECTION_CACHE_ABI==1u) {
            historyBase=cacheIndex(uvec2(p))+1u;
            TraceHit h=hits[anchor(job)];
            fixedReceiver=(reuse.frame.w&128u)!=0u && rigid.toPrevious[uint(h.specular.w)-1u][3].w!=0.;
            checkHistory=canReadReflection(uvec2(p),uint(h.specular.w)-1u,
                (full?QUAD:0u)|(two?0x40000000u:0u),N,V,nr.w,h.base.rgb,h.base.w);
        }
    }
#endif
    vec3 incoming,delta=vec3(0.);
    bool found=residentRoughReflection(P,N,face,V,nr.w,count,incoming);
    if(found)delta=reflectionDelta(hits[anchor(job)].specular.rgb,incoming,N,V,nr.w);
#ifdef PR_LIGHTING_CACHE
    bool recordMotion=tracksReflection() && waveStage>=7u && (job&15u)==15u;
    uint destination=motionIndex(1u-(reuse.frame.w&1u));
    uint receiver=uint(hits[anchor(job)].specular.w)-1u;
    if(recordMotion && found)
        reflectionHistory.data[destination]=reflectionGuide(receiver,P,N,face,nr.w,rayBase,count,
            layeredClearcoat(delta,vec3(0.),dot(N,V),coat));
    bool mixed=varianceBudget() && reuse.frame.z==1u && waveStage==7u && traceCoverage!=15u;
    if(mixed && found)delta=robustEdgeReturn(delta,nr.w,hits[anchor(job)].base.rgb,count);
#endif
    if(coat>0.) {
        float rough=texelFetch(surfaceGeometry,p,k).w;
#ifdef PR_LIGHTING_CACHE
        lobeStart=uint(count);
#endif
        if(rough!=nr.w)found=residentRoughReflection(P,N,face,V,rough,count,incoming);
        vec3 top=found?reflectionDelta(uintBitsToFloat(task.yzw),incoming,N,V,rough):vec3(0.);
#ifdef PR_LIGHTING_CACHE
        if(recordMotion && found)
            reflectionHistory.data[destination+1u]=reflectionGuide(receiver,P,N,face,rough,
                rayBase+(two?uint(count):0u),count,coat*top);
        if(mixed && found && two)top=robustEdgeReturn(top,rough,hits[anchor(job)].base.rgb,count);
#endif
        delta=layeredClearcoat(delta,top,dot(N,V),coat);
    }
#ifdef PR_LIGHTING_CACHE
    if(waveStage<6u) {
        scheduleReflections(job,full,two,N,V);
        return;
    }
#endif
    for(uint mask=job&15u;mask!=0u;mask&=mask-1u)
        hits[sampleBase(job)+findLSB(mask)].specular.rgb=delta;
}

// Recreate the exact original stratum and RNG key from the packed source
// index. Neither a ray origin nor a float direction needs queue storage.
void waveRay(uint ray,out vec3 P,out vec3 N,out vec3 face,out vec3 L,out uint key) {
    uint job=waves.words[diffuseIndex(ray>>4u)];
    bool paired=(job&INTERLEAVE)!=0u;
    job&=~INTERLEAVE;
    ivec2 p=wavePixel(job);
    int k=findLSB(job&15u);
    P=texelFetch(surfacePosition,p,k).xyz;
    N=texelFetch(surfaceNormal,p,k).xyz;
    face=texelFetch(surfaceFace,p,k).xyz;
    uint i=ray&15u;
    if((PR_DIFFUSE_MODE&8u)!=0u && paired) {
        // Use complementary stratum choices for matching views.
        uint bit=(indirectHash(DIFFUSE_PIXEL_SEED(uvec2(p))^0x4be0a13bu)^(reuse.frame.w>>31u))&1u;
        if(pairedTransport()){
            // One sample per 2x2 quadrant and the complementary
            // diagonal on the paired lens, using the original RNG keys.
            uint h=indirectHash(DIFFUSE_PIXEL_SEED(uvec2(p))^0x7e1df2bdu);
            uint j=(h>>(2u*i))&3u;
            i=(i&1u)*2u+(i>>1u)*8u+((j&1u)^bit)+4u*(((j>>1u)&1u)^bit);
        } else i=i*2u+((i^(i>>1u)^bit)&1u);
    }
    key=indirectHash(DIFFUSE_PIXEL_SEED(uvec2(p))^(i*0x9e3779b9u));
    L=cosineDirection(N,(vec2(i&3u,i>>2u)+DIFFUSE_JITTER(key))*.25);
}

void waveIntersect(uint i) {
    bool found=false;
    vec3 L=vec3(0.);
    uint ray=(i<<4u)|gl_WorkGroupID.y;
    if(i<waves.dispatches[1].w && ((PR_DIFFUSE_MODE&8u)==0u || gl_WorkGroupID.y<(pairedTransport()?4u:8u) ||
       (waves.words[diffuseIndex(i)]&INTERLEAVE)==0u)) {
        vec3 P,N,face;
        uint key;
        waveRay(ray,P,N,face,L,key);
        uvec4 record=uvec4(0);
        if(dot(L,face)>0.) {
            found=residentIntersection(P,face,L,record);
            if(!found)record=uvec4(floatBitsToUint(transportSky(N)),0u);
        }
        writeRecord(recordIndex(ray),record);
    }
    uint dst=reserveWave(2u,found,L);
    if(found)waves.words[hitIndex(dst)]=ray;
}

#ifdef PR_LIGHTING_CACHE
// Beyond the existing 85 words per surface reserve three vec4 planes
// and a scalar plane per ray. Only second-hop triangle hits touch them.
uint terminalRecord(uint i,uint plane) {
    return waveBase()+85u*capacity()+4u*(plane*16u*capacity()+i);
}
void enqueueDiffuseTerminal(uint ray,vec3 P,vec3 direction,uvec4 record,vec2 gain) {
    uint i=atomicAdd(waves.words[11],1u);
    if((i&63u)==0u)atomicAdd(waves.words[8],1u);
    // At most 128*128*4*16 rays. The terminal panel sequence needs
    // only mask bits 0..9 (eight emitter bits and two GGX pair bits).
    uint task=ray|(diffusePairMask<<20u);
    writeRecord(terminalRecord(i,0u),record);
    writeRecord(terminalRecord(i,1u),uvec4(floatBitsToUint(P),task));
    writeRecord(terminalRecord(i,2u),floatBitsToUint(vec4(direction,gain.x)));
    waves.words[terminalRecord(0u,3u)+i]=floatBitsToUint(gain.y);
}

void waveDiffuseTerminal(uint i) {
    if(i>=waves.words[11])return;
    uvec4 source=readRecord(terminalRecord(i,1u));
    vec4 path=uintBitsToFloat(readRecord(terminalRecord(i,2u)));
    uint ray=source.w&0xfffffu;
    diffusePairMask=source.w>>20u;
    vec3 incoming;
    BounceSurface terminal;
    residentShadeIntersection(uintBitsToFloat(source.xyz),path.xyz,readRecord(terminalRecord(i,0u)),
                              true,incoming,terminal,lightingDiffuseGrid);
    uint offset=recordIndex(ray);
    vec4 local=uintBitsToFloat(readRecord(offset));
    vec3 gain=vec3(path.w,uintBitsToFloat(waves.words[terminalRecord(0u,3u)+i]),local.w);
    writeRecord(offset,uvec4(floatBitsToUint(local.rgb+incoming*gain),0u));
}
#endif

void waveShade(uint i) {
    if(i>=waves.dispatches[2].w)return;
    uint ray=waves.words[hitIndex(i)];
    vec3 P,N,face,L,unused;
    uint key;
    waveRay(ray,P,N,face,L,key);
    BounceSurface h;
    uint offset=recordIndex(ray);
    residentShadeIntersection(P,L,readRecord(offset),false,unused,h,lightingDiffuseGrid);
    // The fourth word is free after the first intersection is consumed.
    float gainB;
    vec3 radiance=completeDiffuseHit(h,key,ray,gainB);
    writeRecord(offset,floatBitsToUint(vec4(radiance,gainB)));
}

void waveGather(uint i) {
    if(i>=waves.dispatches[1].w)return;
    uint job=waves.words[diffuseIndex(i)];
    bool paired=(PR_DIFFUSE_MODE&8u)!=0u && (job&INTERLEAVE)!=0u;
    job&=~INTERLEAVE;
    vec3 sum=vec3(0.);
    uint count=paired?(pairedTransport()?4u:8u):16u;
    for(uint s=0;s<count;s++)
        sum+=uintBitsToFloat(readRecord(recordIndex(i*16u+s)).xyz);
    uint n=(job&QUAD)!=0u?4u:1u;
    for(uint j=0;j<n;j++) {
        uint dst=cleanJob(job)+16u*((j&1u)+(j>>1u)*reuse.tile.z);
        ivec2 p=wavePixel(dst);
        int k=findLSB(dst&15u);
        vec4 pos=texelFetch(surfacePosition,p,k),mat=texelFetch(surfaceMaterial,p,k);
        vec3 N=texelFetch(surfaceNormal,p,k).xyz,V=normalize(u.camera.xyz-pos.xyz);
        float metal=scene.instances[uint(pos.w)-1u].material.x;
        vec3 delta=applyDiffuse(sum*(1./float(count)),N,V,metal,mat.rgb,mat.w);
        for(uint mask=dst&15u;mask!=0u;mask&=mask-1u)
            hits[sampleBase(dst)+findLSB(mask)].diffuse.rgb=delta;
    }
}

void main() {
    if(PR_WAVE_ABI!=1u)return;
    uint i=gl_GlobalInvocationID.x;
    if(waveStage==0u)wavePrimary();
    else if(waveStage==1u || waveStage==5u)waveGlossy(i);
#ifdef PR_LIGHTING_CACHE
    else if(waveStage==6u)shadeReflections(i);
    else if(waveStage==7u || waveStage==8u)waveGlossy(i);
    else if(waveStage==9u)waveDiffuseTerminal(i);
#endif
    else if(waveStage==2u)waveIntersect(i);
    else if(waveStage==3u)waveShade(i);
    else if(waveStage==4u)waveGather(i);
}
