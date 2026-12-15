// Optional exports keep old libraries usable for ordinary RGB captures.
static int lighting_setup(void* handle,const PrLightingCode* shaders,uint32_t count,uint32_t adaptive_grid,
                          bool reuse=false,uint32_t scheduling=0,uint32_t budget=0,uint32_t cache=0,
                          uint32_t diffuse=0){
    try{
        last_error.clear();
        require(handle && shaders && count==(scheduling>=2?7u:5u),"lighting shader bundle size mismatch");
        auto& c=*static_cast<Context*>(handle);
        require(!c.poisoned && c.resident_state && !c.resident_state->lighting && !c.properties.captures &&
                !c.shared_input && c.ray_query && c.msaa_state && c.indirect_info.enabled &&
                c.indirect_info.max_bounces==2 && c.reflection_info.enabled && c.rough_reflection_samples &&
                !c.progressive_info.enabled && !c.dielectric_info.enabled,
                "lighting requires fresh opaque resident ray-query reflection + indirect + 4x MSAA");
        const auto errors=c.errors.load();
        auto state=std::make_shared<LightingState>(c);
        state->setup(shaders,adaptive_grid,reuse,scheduling,budget,cache,diffuse);
        require(errors==c.errors.load(),"Vulkan validation failed during lighting setup");
        c.resident_state->lighting=std::move(state);
        return 0;
    }catch(const std::exception& e){last_error=e.what();return -1;}
     catch(...){last_error="unknown lighting setup failure";return -1;}
}
int pr_resident_lighting_setup(void* handle,const PrLightingCode* shaders,uint32_t count){
    return lighting_setup(handle,shaders,count,0);
}
int pr_resident_lighting_setup_adaptive(void* handle,const PrLightingCode* shaders,uint32_t count,uint32_t primary_grid){
    if(primary_grid!=4 && primary_grid!=8){last_error="adaptive lighting requires primary 4x4 or 8x8";return -1;}
    return lighting_setup(handle,shaders,count,primary_grid);
}
int pr_resident_lighting_setup_reuse(void* handle,const PrLightingCode* shaders,uint32_t count,uint32_t adaptive_grid){
    return lighting_setup(handle,shaders,count,adaptive_grid,true);
}
int pr_resident_lighting_setup_scheduled(void* handle,const PrLightingCode* shaders,uint32_t count,
        uint32_t adaptive_grid,uint32_t reuse,uint32_t scheduling){
    if(reuse>1 || scheduling<1 || scheduling>4){last_error="invalid lighting schedule";return -1;}
    return lighting_setup(handle,shaders,count,adaptive_grid,reuse!=0,scheduling);
}
int pr_resident_lighting_setup_budget(void* handle,const PrLightingCode* shaders,uint32_t count,
        uint32_t grid,uint32_t reuse,uint32_t scheduling,uint32_t budget){
    if((grid!=4 && grid!=8) || reuse>1 || scheduling<3 || scheduling>4 || !budget || budget>3){
        last_error="invalid wavefront lighting budget";return -1;
    }
    return lighting_setup(handle,shaders,count,grid,reuse!=0,scheduling,budget);
}
static int lighting_setup_cache(void* handle,const PrLightingCode* shaders,uint32_t count,
        uint32_t grid,uint32_t reuse,uint32_t scheduling,uint32_t budget,uint32_t cache,uint32_t diffuse){
    const uint32_t base=budget&~(32u|64u|128u);
    const bool queueBudget=cache==4 && (budget==7 || ((base==15 || base==31) &&
                              (budget&(64u|128u))!=(64u|128u)));
    if((grid!=0 && grid!=4 && grid!=8) || reuse!=1 || scheduling<3 || scheduling>4 ||
       (budget>3 && !queueBudget) || (budget && !grid) || !cache || cache>4){
        last_error="invalid wavefront reflection cache settings";return -1;
    }
    return lighting_setup(handle,shaders,count,grid,true,scheduling,budget,cache,diffuse);
}
int pr_resident_lighting_setup_cache(void* handle,const PrLightingCode* shaders,uint32_t count,
        uint32_t grid,uint32_t reuse,uint32_t scheduling,uint32_t budget,uint32_t cache){
    return lighting_setup_cache(handle,shaders,count,grid,reuse,scheduling,budget,cache,0);
}
int pr_resident_lighting_setup_diffuse(void* handle,const PrLightingCode* shaders,uint32_t count,
        uint32_t grid,uint32_t reuse,uint32_t scheduling,uint32_t budget,uint32_t cache,uint32_t diffuse){
    // Reprojection extends aperture reuse. Interleaving also requires the
    // aperture phase bit, otherwise both lenses trace the same half.
    const auto mode=diffuse&~1u;
    if(!diffuse || (mode!=0 && mode!=2 && mode!=6 && mode!=14)){
        last_error="invalid wavefront diffuse mode";return -1;
    }
    return lighting_setup_cache(handle,shaders,count,grid,reuse,scheduling,budget,cache,diffuse);
}
static LightingState& checked_lighting(void* handle){
    require(handle,"missing lighting session");
    auto& c=*static_cast<Context*>(handle);
    require(!c.poisoned && c.resident_state && c.resident_state->lighting,"lighting session unavailable");
    return *c.resident_state->lighting;
}
int pr_resident_lighting_cache_info(void* handle,uint64_t* out,size_t bytes){
    try{
        last_error.clear();
        require(out && bytes==10*sizeof(uint64_t),"invalid reflection cache output");
        const auto& state=checked_lighting(handle);
        require(state.cacheReady,"no completed reflection cache capture");
        std::copy_n(state.cacheCounts,8,out);
        out[8]=state.cacheLenses;
        out[9]=state.cacheBytes;
        return 0;
    }catch(const std::exception& e){last_error=e.what();return -1;}
     catch(...){last_error="unknown reflection cache query failure";return -1;}
}
int pr_resident_lighting_set_timing(void* handle,uint32_t mode){
    try{
        last_error.clear();
        checked_lighting(handle).timer.configure(mode);
        return 0;
    }catch(const std::exception& e){last_error=e.what();return -1;}
     catch(...){last_error="unknown lighting timing setup failure";return -1;}
}
int pr_resident_lighting_timing(void* handle,PrLightingTiming* output,size_t bytes){
    try{
        last_error.clear();
        require(output && bytes==sizeof(*output),"invalid lighting timing output");
        const auto& timer=checked_lighting(handle).timer;
        require(timer.ready,"no completed timed lighting capture");
        if(timer.invalid)throw std::runtime_error(timer.invalid);
        *output=timer.timing;
        return 0;
    }catch(const std::exception& e){last_error=e.what();return -1;}
     catch(...){last_error="unknown lighting timing failure";return -1;}
}
int pr_resident_lighting_checks_finite(){return 1;}
int pr_resident_lighting_capture(void* handle,const float* matrices,uint32_t slots,
    const PrParams* cameras,uint32_t samples,uint32_t width,uint32_t height,
    const PrLightingSettings* opt,const float* motion,float* rgba,size_t bytes,PrLightingStats* stats){
    try{
        last_error.clear();
        auto& state=checked_lighting(handle);
        state.timer.ready=false;
        state.cacheReady=false;
        require(opt && stats,"missing lighting parameters");
        *stats=state.capture(matrices,slots,cameras,samples,width,height,*opt,motion,rgba,bytes);
        return 0;
    }catch(const std::exception& e){last_error=e.what();return -1;}
     catch(...){last_error="unknown lighting capture failure";return -1;}
}
static int read_lighting_layers(void* handle,float* layers,size_t bytes,bool motion){
    try{
        last_error.clear();require(handle && layers,"missing lighting layer arguments");
        auto& state=checked_lighting(handle);
        auto& c=state.c;
        require(!motion || (state.reflectionMotion && state.cacheReady),"no completed reflection motion capture");
        require(state.valid && bytes==(motion?state.motionBytes():size_t(state.width)*state.height*64),
                "lighting layer extent mismatch");
        auto& frame=*c.resident_state->target;
        const auto errors=c.errors.load();
        try{
            state.begin(frame);state.publish(frame,true,layers,bytes,errors,motion);
        }catch(...){c.poisoned=true;throw;}
        return 0;
    }catch(const std::exception& e){last_error=e.what();return -1;}
     catch(...){last_error="unknown lighting layer failure";return -1;}
}
int pr_resident_lighting_layers(void* handle,float* layers,size_t bytes){
    return read_lighting_layers(handle,layers,bytes,false);
}
int pr_resident_lighting_reflection_motion(void* handle,float* records,size_t bytes){
    return read_lighting_layers(handle,records,bytes,true);
}
