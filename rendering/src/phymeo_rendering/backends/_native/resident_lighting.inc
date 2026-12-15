// One shaded raster or a visibility pass per lens. Intermediate data and both
// sides of the history stay resident. Only the final FP32 RGBA is published.
struct LightingPush {
    uint32_t width,height,history,slots;
    float spatial,temporal,aa,lens,jitter[4];
    uint32_t x,y,w,h;
};
static_assert(sizeof(LightingPush)==64,"lighting push layout");

// Check every channel while copying. Testing the exponent also catches
// signalling NaNs without a floating point operation or a second image pass.
static bool copyLightingSpan(float* out,const void* mapped,size_t pixels){
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
    const auto* src=static_cast<const uint8_t*>(mapped);
#if defined(__SSE2__) || defined(_M_X64)
    const auto exponent=_mm_set1_epi32(0x7f800000);
    auto bad=_mm_setzero_si128();
    for(size_t i=0;i<pixels;++i){
        const auto rgba=_mm_loadu_si128(reinterpret_cast<const __m128i*>(src+16*i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out+4*i),rgba);
        bad=_mm_or_si128(bad,_mm_cmpeq_epi32(_mm_and_si128(rgba,exponent),exponent));
    }
    return _mm_movemask_epi8(bad)==0;
#else
    bool valid=true;
    for(size_t i=0;i<4*pixels;++i){
        uint32_t bits;
        std::memcpy(&bits,src+4*i,4);
        std::memcpy(out+i,&bits,4);
        valid&=(bits&0x7f800000u)!=0x7f800000u;
    }
    return valid;
#endif
}

static bool copyLightingRgba(float* out,const void* mapped,size_t pixels){
#if defined(_MSC_VER) && defined(_M_X64)
    // MSVC's parallel algorithms share the system thread pool. Bound the
    // number of workers, and keep small transfers on the calling thread.
    // Other toolchains may require a separate parallel runtime.
    if(pixels>=512u*1024u){
        std::array<uint8_t,8> valid{};
        std::for_each(std::execution::par,valid.begin(),valid.end(),[&](uint8_t& ok) {
            size_t i=size_t(&ok-valid.data());
            size_t first=i*pixels/valid.size(),end=(i+1)*pixels/valid.size();
            ok=copyLightingSpan(out+4*first,static_cast<const uint8_t*>(mapped)+16*first,end-first);
        });
        return std::all_of(valid.begin(),valid.end(),[](uint8_t ok){return ok!=0;});
    }
#endif
    return copyLightingSpan(out,mapped,pixels);
}

struct LightingState {
    Context& c;
    LightingTimer timer{c};
    LightingGraphics graphics;
    VkDescriptorSetLayout descriptors{};
    VkPipelineLayout layout{};
    VkDescriptorPool pool{};
    VkDescriptorSet set{};
    // Resolve through enqueue, then passes[4 + waveStage]. Reflection
    // caching adds hit shading (10) and regular/protected gathers (11/12).
    // The optional second diffuse hit queue uses pass 13.
    VkPipeline passes[14]{};
    VkDescriptorSetLayout traceDescriptors{};
    VkPipelineLayout traceLayout{};
    VkDescriptorSet traceSet{};
    Buffer tasks{},hits{},waves{};
    bool wavefront=false,splitGlossy=false,batchWaves=false,pairedPanels=false;
    uint32_t diffuseMode{};
    bool diffuseShader=false;
    bool splitBounce() const {return (diffuseMode&1u)!=0;}
    // One in-place SSBO. Only full-coverage jobs own a cache record.
    // The two counter vectors travel with the image in the final submit.
    Buffer reflectionCache{};
    VkDeviceSize cacheBytes{};
    uint32_t cacheMode{},cacheLenses{},cacheTag{},cacheCounts[8]{};
    bool cacheReady=false;
    // Queue-only: after the counters, two generations of two uvec4 lobe
    // guides per pixel, then two vec4 temporal diagnostics per pixel.
    bool reflectionMotion=false;
    static constexpr VkDeviceSize motionStride=32;
    VkDeviceSize motionBytes() const {return VkDeviceSize(width)*height*motionStride;}
    size_t cacheReadbackBytes() const {return cacheMode?sizeof(cacheCounts):0;}
    // Up to 4 surfaces per pixel. For each, 5 words for lobe requests,
    // 16 hit indices and 16 packed triangle records of four words each.
    static constexpr uint32_t waveSide=128;
    VkDeviceSize waveBytesPerPixel() const {
        // A split continuation reserves 13 extra words per angular stratum.
        return 4*(5+16+16*4+(splitBounce()?16*13:0))*sizeof(uint32_t);
    }
    VkDeviceSize waveHeaderBytes() const {return splitBounce()?112:cacheMode?96:splitGlossy?80:64;}
    static constexpr uint32_t motionBoxes=16;
    bool reuseLighting=false;
    static constexpr uint32_t side=512;
    // One start, four scene/raster endpoints, seven per wave tile and
    // three full-image endpoints (spatial, temporal, output copy).
    static constexpr uint32_t batchSide=2*side;
    static constexpr uint32_t maxWaveTiles=(batchSide/waveSide)*(batchSide/waveSide);
    static_assert(8+7*maxWaveTiles<=LightingTimer::capacity,"lighting timestamp pool bound");
    struct TracePush { LightingReusePush reuse; uint32_t x,y,w,h; };
    static_assert(sizeof(TracePush)==128,"visible ray push layout");
    // current, spatial, two history generations, result, transform table
    Buffer buffers[6]{}, host{}, debug{};
    uint32_t width{},height{},previous=2;
    bool valid=false;
    // The legacy shortcut requires identical inputs. The optional reflection
    // cache also tests individual objects and moved shadow casters.
    std::vector<PrParams> lastCameras;
    std::vector<float> lastInstances;
    std::vector<float> cacheMotion;
    float jitter[2]{};
    explicit LightingState(Context& owner):c(owner),graphics(c){}
    void drop(Buffer& b){
        release(b.handle,[&](auto h){vkDestroyBuffer(c.device,h,nullptr);});
        c.free_memory(b.memory,b.allocation);
    }
    void clear(){
        for(auto& b:buffers)drop(b);
        drop(host);drop(debug);drop(tasks);drop(hits);drop(waves);
        drop(reflectionCache);
        cacheBytes=0;cacheLenses=0;cacheTag=0;cacheReady=false;
        width=height=0;valid=false;
    }
    ~LightingState(){
        release(pool,[&](auto h){vkDestroyDescriptorPool(c.device,h,nullptr);});
        clear();
        for(auto& pass:passes)release(pass,[&](auto h){vkDestroyPipeline(c.device,h,nullptr);});
        release(traceLayout,[&](auto h){vkDestroyPipelineLayout(c.device,h,nullptr);});
        release(traceDescriptors,[&](auto h){vkDestroyDescriptorSetLayout(c.device,h,nullptr);});
        release(layout,[&](auto h){vkDestroyPipelineLayout(c.device,h,nullptr);});
        release(descriptors,[&](auto h){vkDestroyDescriptorSetLayout(c.device,h,nullptr);});
    }

    void setup(const PrLightingCode* shaders,uint32_t adaptive_grid,bool reuse,uint32_t scheduling,
               uint32_t budget,uint32_t cache,uint32_t diffuse){
        const bool compact=scheduling>=2;
        wavefront=scheduling>=3;
        cacheMode=cache;
        diffuseMode=diffuse;
        require(!cacheMode || (c.rough_reflection_samples>=1 && c.rough_reflection_samples<=4),
                "reflection cache needs 1 to 4 rough reflection samples");
        const bool variance=(budget&8u)!=0u;
        reflectionMotion=(budget&(64u|128u))!=0u;
        require(!variance || (cacheMode==4 && c.rough_reflection_samples==4),
                "variance requires queue-only mode and 4 rough reflection samples");
        splitGlossy=(budget&1u)!=0;
        // Keep the original submission bound for expensive panel grids
        // and unbounded secondary sampling. The scratch extent never grows.
        pairedPanels=(budget&4u)!=0;
        batchWaves=splitBounce() && (budget&3u)==3u && adaptive_grid==4u;
        const uint32_t adaptiveResolution=scheduling==4?1u:0u;
        reuseLighting=reuse;
        const uint32_t ids[]{122,126,compact?133u:123u,124,125};
        const char* names[]{"PR_LIGHTING_MRT_ABI","PR_LIGHTING_SKY_ABI",compact?"PR_LIGHTING_QUEUE_RESOLVE_ABI":"PR_LIGHTING_ACCUMULATE_ABI",
                            "PR_LIGHTING_FILTER_ABI","PR_LIGHTING_TEMPORAL_ABI"};
        for(uint32_t i=0;i<5;i++)
            require(named_shader_marker(shaders[i].code,shaders[i].bytes,ids[i],names[i],i<2?4:5),names[i]);
        const auto& trace=shaders[compact?6:0];
        const uint32_t stage=compact?5u:4u;
        auto marker=[&](uint32_t id,const char* name){
            return named_shader_marker(trace.code,trace.bytes,id,name,stage);
        };
        const auto& temporal=shaders[4];
        require(named_shader_marker(temporal.code,temporal.bytes,148,"PR_REFLECTION_MOTION_ABI",5)==reflectionMotion &&
                (!reflectionMotion || (marker(148,"PR_REFLECTION_MOTION_ABI") &&
                 named_shader_marker(temporal.code,temporal.bytes,139,"PR_LIGHTING_BUDGET",5,0))),
                "reflection motion requires matching temporal and cache shaders");
        if(variance){
            require(named_shader_marker(shaders[0].code,shaders[0].bytes,139,"PR_LIGHTING_BUDGET",4,0) &&
                    named_shader_marker(shaders[0].code,shaders[0].bytes,146,"PR_STANDARD_SAMPLE_LOCATIONS",4,0),
                    "rebuild visibility shader with geometric normal filtering");
            if((budget&32u)!=0u){
                require(c.msaa_info.standard_sample_locations,
                        "adaptive specular AA requires standard 4x MSAA sample locations");
                require(named_shader_marker(temporal.code,temporal.bytes,139,"PR_LIGHTING_BUDGET",5,0),
                        "rebuild temporal shader with adaptive specular AA support");
                require(named_shader_marker(shaders[0].code,shaders[0].bytes,147,"PR_SUBPIXEL_ABI",4) &&
                        marker(147,"PR_SUBPIXEL_ABI"),
                        "rebuild visibility and cache shaders with adaptive specular AA support");
            }
            if((budget&16u)!=0u)
                require(marker(144,"PR_PAIRED_TRANSPORT_ABI"),"rebuild cache shader with paired transport support");
            require(named_shader_marker(shaders[3].code,shaders[3].bytes,145,"PR_ISOLATED_GLOSSY_ABI",5),
                    "rebuild spatial filter shader with isolated reflection support");
            // A mixed installation must not silently run the old fixed budget.
            require(marker(143,"PR_GLOSSY_VARIANCE_ABI"),"rebuild cache shader with glossy variance support");
            require(named_shader_marker(shaders[3].code,shaders[3].bytes,142,"PR_GLOSSY_FILTER",5,0),
                    "rebuild spatial filter shader with glossy variance support");
        }
        require(named_shader_marker(shaders[0].code,shaders[0].bytes,131,"PR_LIGHTING_VISIBILITY_ABI")==compact &&
                named_shader_marker(shaders[1].code,shaders[1].bytes,135,"PR_LIGHTING_VISIBILITY_SKY_ABI")==compact,
                "lighting visibility attachments mismatch");
        if(compact){
            require(marker(134,"PR_LIGHTING_TRACE_ABI") &&
                    named_shader_marker(shaders[5].code,shaders[5].bytes,132,"PR_LIGHTING_QUEUE_ABI",5) &&
                    named_shader_marker(shaders[0].code,shaders[0].bytes,62,"PR_NORMAL_MAPS_ABI")==
                        bool(c.normal_info.shader_compatible),"visible surface queue shader mismatch");
            require(marker(136,"PR_WAVE_ABI")==wavefront,"secondary wavefront shader mismatch");
            require(marker(140,"PR_REFLECTION_CACHE_ABI")==bool(cacheMode),"reflection cache shader mismatch");
            // Older cache modules have no current-lens descriptor or split queue.
            diffuseShader=cacheMode && named_shader_marker(trace.code,trace.bytes,141,"PR_DIFFUSE_MODE",5,0);
            require(!(diffuseMode || pairedPanels) || diffuseShader,"rebuild cache shader with diffuse scheduling support");
            if(wavefront)
                require(named_shader_marker(trace.code,trace.bytes,137,"waveStage",5,0) &&
                        named_shader_marker(shaders[5].code,shaders[5].bytes,138,"PR_WAVE_ADAPTIVE",5,0),
                        "missing wavefront stage or resolution control");
            if(budget)
                require(named_shader_marker(trace.code,trace.bytes,139,"PR_LIGHTING_BUDGET",5,0),
                        "rebuild wavefront shaders with secondary lighting budgets");
            setup_trace_layout();
        }
        require(bool(c.normal_info.shader_compatible)==marker(62,"PR_NORMAL_MAPS_ABI"),
                "lighting normal shader and vertex layout mismatch");
        require(c.filtering_info.supported && marker(119,"PR_RASTER_FOOTPRINT_ABI") &&
                marker(89,"PR_TEXTURE_FOOTPRINT_ABI") && marker(121,"PR_OCCLUDED_BOUNCE_ABI") &&
                marker(115,"PR_ROUGH_REFLECTION_ABI"),"lighting texture/transport shader mismatch");
        require(marker(129,"PR_LIGHTING_REUSE_ABI")==(reuse||wavefront) &&
                (compact || named_shader_marker(shaders[2].code,shaders[2].bytes,130,"PR_LIGHTING_RESOLVE_REUSE_ABI",5)==reuse),
                "lighting reuse requires matching geometry and resolve shaders");
        if(adaptive_grid){
            require((adaptive_grid==4 || adaptive_grid==8) &&
                    named_shader_marker(trace.code,trace.bytes,127,"PR_LIGHTING_DIFFUSE_GRID",stage,adaptive_grid),
                    "adaptive lighting needs a matching unsplit 4x4 or 8x8 MRT fragment");
        }
        uint32_t families=0;
        vkGetPhysicalDeviceQueueFamilyProperties(c.physical,&families,nullptr);
        std::vector<VkQueueFamilyProperties> queues(families);
        vkGetPhysicalDeviceQueueFamilyProperties(c.physical,&families,queues.data());
        require(c.queue_family<families && (queues[c.queue_family].queueFlags&VK_QUEUE_COMPUTE_BIT),
                "lighting needs a combined graphics and compute queue");
        // Use the same specialization for raster and compute. Even a bare
        // surface can hit a coated one, so only drop visibility masks when
        // every immutable scene material is uncoated.
        const auto& instances=c.resident_state->instances;
        const bool coated=std::any_of(instances.begin(),instances.end(),
            [](const auto& instance){return instance.material[1]>0;});
        const uint32_t values[]{1,coated?1u:0u,2,budget,c.msaa_info.standard_sample_locations?1u:0u};
        VkSpecializationMapEntry entries[5]{{60,0,4},{128,4,4}};
        uint32_t optionCount=2;
        if(adaptive_grid)entries[optionCount++]={127,8,4};
        if(variance){
            entries[optionCount++]={139,12,4};
            entries[optionCount++]={146,16,4};
        }
        const VkSpecializationInfo options{optionCount,entries,sizeof(values),values};
        lighting_graphics_init(graphics,shaders[0].code,shaders[0].bytes,shaders[1].code,shaders[1].bytes,
                               options,reuse,scheduling!=0,compact);
        VkDescriptorSetLayoutBinding bindings[14]{};
        const uint32_t bindingCount=reflectionMotion?14u:compact?13u:10u;
        for(uint32_t i=0;i<bindingCount;i++)
            bindings[i]={i,(i<4||i==10)?VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                         1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo desc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        desc.bindingCount=bindingCount;desc.pBindings=bindings;
        acquire(descriptors,"lighting descriptors",[&](auto* p){return vkCreateDescriptorSetLayout(c.device,&desc,nullptr,p);});
        VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(LightingPush)};
        VkPipelineLayoutCreateInfo l{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        l.pushConstantRangeCount=1;l.pPushConstantRanges=&push;l.setLayoutCount=1;l.pSetLayouts=&descriptors;
        acquire(layout,"lighting compute layout",[&](auto* p){return vkCreatePipelineLayout(c.device,&l,nullptr,p);});
        VkDescriptorPoolSize counts[]{{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,compact?10u:4u},
                                      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,diffuseShader?15u:cacheMode?14u:wavefront?13u:compact?12u:reuse?8u:6u}};
        if(reflectionMotion)++counts[1].descriptorCount;
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets=(reuse||compact)?2u:1u;pi.poolSizeCount=2;pi.pPoolSizes=counts;
        acquire(pool,"lighting pool",[&](auto* p){return vkCreateDescriptorPool(c.device,&pi,nullptr,p);});
        VkDescriptorSetAllocateInfo a{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        a.descriptorPool=pool;a.descriptorSetCount=1;a.pSetLayouts=&descriptors;
        check(vkAllocateDescriptorSets(c.device,&a,&set),"allocate lighting descriptors");
        if(compact){
            a.pSetLayouts=&traceDescriptors;
            check(vkAllocateDescriptorSets(c.device,&a,&traceSet),"allocate visible ray descriptors");
        }else if(reuse){
            a.pSetLayouts=&graphics.reuse_descriptors;
            check(vkAllocateDescriptorSets(c.device,&a,&graphics.reuse_set),"allocate lighting reuse descriptors");
        }
        const VkSpecializationMapEntry adaptiveEntry{138,0,4};
        const VkSpecializationInfo enqueueOptions{1,&adaptiveEntry,4,&adaptiveResolution};
        const uint32_t glossyFilter=1;
        const VkSpecializationMapEntry filterEntry{142,0,4};
        const VkSpecializationInfo filterOptions{1,&filterEntry,sizeof(glossyFilter),&glossyFilter};
        const VkSpecializationMapEntry motionEntry{139,0,4};
        const VkSpecializationInfo motionOptions{1,&motionEntry,sizeof(budget),&budget};
        const uint32_t passCount=splitBounce()?14u:cacheMode?(splitGlossy?13u:12u):splitGlossy?10u:wavefront?9u:compact?5u:3u;
        for(uint32_t i=0;i<passCount;i++){
            if((i==9 || i==12) && !splitGlossy)continue;
            VkShaderModuleCreateInfo m{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            const auto& source=i>=4?trace:shaders[i+2];
            m.codeSize=source.bytes;m.pCode=source.code;
            VkShaderModule module{};
            check(vkCreateShaderModule(c.device,&m,nullptr,&module),"lighting compute shader");
            VkComputePipelineCreateInfo pl{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pl.layout=i>=4?traceLayout:layout;pl.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pl.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;pl.stage.module=module;pl.stage.pName="main";
            // The compiler can drop every unrelated ray path per pipeline.
            const uint32_t args[]{i>=4?i-4:0u,values[0],values[1],values[2],budget,diffuseMode};
            VkSpecializationMapEntry fields[6]{{137,0,4},{60,4,4},{128,8,4}};
            // A full grid omits id 127 so its shader default is not reduced to 2.
            // Raster-only sample-location controls have no compute entry.
            uint32_t n=3;
            if(adaptive_grid)fields[n++]={127,12,4};
            if(budget)fields[n++]={139,16,4};
            if(diffuseShader)fields[n++]={141,20,4};
            const VkSpecializationInfo waveOptions{n,fields,sizeof(args),args};
            if(i>=4)pl.stage.pSpecializationInfo=wavefront?&waveOptions:&options;
            if(i==3 && wavefront)pl.stage.pSpecializationInfo=&enqueueOptions;
            if(i==1 && variance)pl.stage.pSpecializationInfo=&filterOptions;
            if(i==2 && (reflectionMotion || (budget&32u)!=0u))pl.stage.pSpecializationInfo=&motionOptions;
            VkPipeline pipeline{};
            VkResult result=vkCreateComputePipelines(c.device,VK_NULL_HANDLE,1,&pl,nullptr,&pipeline);
            vkDestroyShaderModule(c.device,module,nullptr);
            if(pipeline){passes[i]=pipeline;++live_resources;}
            check(result,"lighting compute pipeline");
        }
    }
    // Four per-tile lists, indexed by coat and MSAA coverage. A job represents
    // one distinct surface at a pixel, retaining the original sample mask.
    void setup_trace_layout() {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(c.physical,&props);
        auto& lim=props.limits;
        const uint32_t storage=(c.normal_info.shader_compatible?13u:12u)+(wavefront?1u:0u)+
                               (cacheMode?1u:0u)+(diffuseShader?1u:0u);
        static_assert(waveSide*waveSide*4*16/64<=65535,"wavefront dispatch bound");
        require(lim.maxPerStageDescriptorStorageBuffers>=storage &&
                lim.maxDescriptorSetStorageBuffers>=storage && lim.maxBoundDescriptorSets>=2 &&
                lim.maxPushConstantsSize>=sizeof(TracePush) &&
                lim.maxComputeWorkGroupCount[0]>=4*side*side/64 &&
                lim.maxPerStageDescriptorSampledImages>=9 && lim.maxPerStageDescriptorSamplers>=9 &&
                lim.maxDescriptorSetSamplers>=9 && lim.maxDescriptorSetSampledImages>=9,
                "visible ray queues exceed device layout limits");
        // Use distinct binding numbers from the resident set for ABI checking.
        VkDescriptorSetLayoutBinding b[12]{};
        const uint32_t bindings=diffuseShader?12u:cacheMode?11u:wavefront?10u:9u;
        for(uint32_t i=0;i<bindings;i++)
            b[i]={22+i,(i>=2&&i<7)?VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                  1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo d{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        d.bindingCount=bindings;d.pBindings=b;
        acquire(traceDescriptors,"visible ray descriptors",[&](auto* p){
            return vkCreateDescriptorSetLayout(c.device,&d,nullptr,p);
        });
        VkDescriptorSetLayout layouts[]{c.descriptor_layout,traceDescriptors};
        VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(TracePush)};
        VkPipelineLayoutCreateInfo l{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        l.pushConstantRangeCount=1;l.pPushConstantRanges=&push;l.setLayoutCount=2;l.pSetLayouts=layouts;
        acquire(traceLayout,"visible ray layout",[&](auto* p){
            return vkCreatePipelineLayout(c.device,&l,nullptr,p);
        });
    }

    void record_queue(VkCommandBuffer cmd,FrameResources& frame,const LightingPush& pc,const LightingReusePush& reuse) {
        // Only the counters are cleared. Submissions use disjoint ranges of
        // the image but reuse the same bounded tile scratch.
        barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT);
        const uint32_t initial[16]{0,1,1,0, 0,1,1,0, 0,1,1,0, 0,1,1,0};
        vkCmdUpdateBuffer(cmd,tasks.handle,0,sizeof(initial),initial);
        if(wavefront) {
            const uint32_t secondary[28]{0,1,1,0, 0,16,1,0, 0,1,1,0, 0,1,1,0, 0,1,1,0, 0,1,1,0, 0,1,1,0};
            vkCmdUpdateBuffer(cmd,waves.handle,0,waveHeaderBytes(),secondary);
        }
        barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,passes[3]);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set,0,nullptr);
        vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);
        vkCmdDispatch(cmd,(pc.w+7)/8,(pc.h+7)/8,1);
        // Include transfer: empty bins still read the initialized Y/Z counts.
        barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
        timer.mark(cmd,LightStage::Queue);
        const VkDescriptorSet sets[]{frame.scene_set,traceSet};
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,passes[4]);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,traceLayout,0,2,sets,0,nullptr);
        TracePush trace{reuse,pc.x,pc.y,pc.w,pc.h};
        if(!reuseLighting)trace.reuse.enabled=0;
        for(uint32_t bin=0;bin<4;bin++) {
            trace.reuse.phase=reuse.phase|(bin<<1);
            vkCmdPushConstants(cmd,traceLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(trace),&trace);
            vkCmdDispatchIndirect(cmd,tasks.handle,bin*16);
        }
        timer.mark(cmd,wavefront?LightStage::Direct:LightStage::Fused);
        if(wavefront) {
            auto publishQueues=[&](){
                barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                        VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
            };
            auto consume=[&](uint32_t pass,VkDeviceSize offset){
                vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,passes[pass]);
                vkCmdDispatchIndirect(cmd,waves.handle,offset);
            };
            for(uint32_t i=0;i<4;i++){
                // Only cached glossy borrows the diffuse hit-list scratch.
                // The two gathers must finish before diffuse intersections.
                if(i!=1 || cacheMode)publishQueues();
                consume(5+i,i*16);
                if(i==0 && splitGlossy)consume(9,64);
                if(i==0 && cacheMode){
                    publishQueues();
                    consume(10,80);
                    publishQueues();
                    consume(11,0);
                    if(splitGlossy)consume(12,64);
                }
                if(i==2 && splitBounce()){
                    // Stage 3 publishes its continuation list. Stage 4's
                    // normal entry barrier covers the stage 9 radiance writes.
                    publishQueues();
                    consume(13,96);
                }
                constexpr LightStage stages[]{LightStage::Glossy,LightStage::Intersect,
                                              LightStage::Shade,LightStage::Gather};
                timer.mark(cmd,stages[i]);
            }
        }
        // Resolve all four samples including the sky on empty tiles.
        barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
    }

    void prepare(uint32_t w,uint32_t h,uint32_t slots,VkDeviceSize requiredCacheBytes){
        // Four bins each have room for four distinct hits per tile pixel.
        const uint32_t extent=wavefront?waveSide:side;
        const VkDeviceSize pixels=VkDeviceSize(std::min(extent,w))*std::min(extent,h);
        const VkDeviceSize waveBytes=waveHeaderBytes()+waveBytesPerPixel()*pixels;
        const VkDeviceSize jobBytes=64+64*pixels,hitBytes=256*pixels;
        const VkDeviceSize size=VkDeviceSize(w)*h*64;
        const VkDeviceSize matrices=std::max<VkDeviceSize>(1,VkDeviceSize(slots)+
            (hasHistory()?motionBoxes:reflectionMotion?1u:0u))*64;
        if(width!=w || height!=h){
            clear();
            if(traceSet){
                require(hitBytes<=c.storage_buffer_limit && jobBytes<=c.storage_buffer_limit,"visible ray tile too large");
                c.make_buffer(tasks,jobBytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT|
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                c.make_buffer(hits,hitBytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if(wavefront){
                    require(waveBytes<=c.storage_buffer_limit,"wavefront scratch exceeds storage range");
                    c.make_buffer(waves,waveBytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT|
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                }
            }
            lighting_graphics_prepare(graphics,w,h);
            for(int i=0;i<5;i++)
                c.make_buffer(buffers[i],i==4?size/4:size,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    ((i==0||i==4||(i==1&&reuseLighting))?VK_BUFFER_USAGE_TRANSFER_SRC_BIT:0),VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            c.make_buffer(buffers[5],matrices,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            c.make_buffer(host,size/4+cacheReadbackBytes(),VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            width=w;height=h;
        }
        // A lens-count change alone need not rebuild the other attachments.
        if(cacheBytes!=requiredCacheBytes){
            drop(reflectionCache);
            c.make_buffer(reflectionCache,requiredCacheBytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            cacheBytes=requiredCacheBytes;
            cacheTag=0;
        }
        // The spatial output is dead at frame start. Use it as the new raw
        // target, keeping last frame's raw samples alive until spatial dispatch.
        if(reuseLighting)std::swap(buffers[0],buffers[1]);
        VkDescriptorImageInfo images[5]{};
        VkDescriptorBufferInfo storage[10]{};
        VkWriteDescriptorSet writes[26]{};
        for(uint32_t i=0;i<10;i++){
            auto& write=writes[i];write.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet=set;write.dstBinding=i;write.descriptorCount=1;
            if(i<4){
                images[i]={c.msaa_state->sampler,lighting_view(graphics,i),VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                write.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;write.pImageInfo=images+i;
            }else{
                uint32_t j=i==6?previous:i==7?5-previous:i-4;
                storage[i-4]={buffers[j].handle,0,i==9?matrices:i==8?size/4:size};
                write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;write.pBufferInfo=storage+i-4;
            }
        }
        if(traceSet){
            images[4]={c.msaa_state->sampler,lighting_view(graphics,4),VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            writes[10]=writes[0];writes[10].dstBinding=10;writes[10].pImageInfo=images+4;
            storage[6]={tasks.handle,0,jobBytes};storage[7]={hits.handle,0,hitBytes};
            for(uint32_t i=11;i<13;i++){
                writes[i]=writes[4];writes[i].dstBinding=i;writes[i].pBufferInfo=storage+(i-5);
            }
            // Scene descriptors remain set 0 while evaluating the same ray functions.
            constexpr uint32_t aliases[]{5,9,0,1,2,3,10,11,12};
            for(uint32_t i=0;i<9;i++){
                auto& write=writes[13+i];
                write=writes[aliases[i]];write.dstSet=traceSet;write.dstBinding=22+i;
            }
            if(wavefront){
                storage[8]={waves.handle,0,waveBytes};
                writes[22]=writes[21];writes[22].dstBinding=31;writes[22].pBufferInfo=storage+8;
                if(cacheMode){
                    storage[9]={reflectionCache.handle,0,cacheBytes};
                    writes[23]=writes[22];writes[23].dstBinding=32;writes[23].pBufferInfo=storage+9;
                    if(diffuseShader){
                        writes[24]=writes[4];writes[24].dstSet=traceSet;writes[24].dstBinding=33;
                    }
                }
            }
        }else if(graphics.reuse_set){
            // Bind the same storage ranges as compute bindings 5 and 9.
            writes[10]=writes[5];writes[11]=writes[9];
            for(uint32_t i=0;i<2;i++){
                writes[10+i].dstSet=graphics.reuse_set;
                writes[10+i].dstBinding=LIGHTING_REUSE_BINDING+i;
            }
        }
        uint32_t count=diffuseShader?25u:cacheMode?24u:wavefront?23u:traceSet?22u:graphics.reuse_set?12u:10u;
        if(reflectionMotion){
            auto& record=writes[count++];
            record=writes[4];record.dstBinding=13;record.pBufferInfo=storage+9;
        }
        vkUpdateDescriptorSets(c.device,count,writes,0,nullptr);
    }
    VkCommandBuffer begin(FrameResources& frame){
        timer.recording=timer.now();
        check(vkResetFences(c.device,1,&frame.fence),"lighting reset fence");
        check(vkResetCommandBuffer(frame.commands,0),"lighting reset commands");
        VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        info.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(frame.commands,&info),"begin lighting");
        timer.begin(frame.commands);
        return frame.commands;
    }
    void barrier(VkCommandBuffer cmd,VkPipelineStageFlags src,VkAccessFlags writes,
                 VkPipelineStageFlags dst,VkAccessFlags reads){
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask=writes;b.dstAccessMask=reads;
        vkCmdPipelineBarrier(cmd,src,dst,0,1,&b,0,nullptr,0,nullptr);
    }
    void reset_cache(VkCommandBuffer cmd){
        // The previous frame's last transfer read the counter header. Make
        // every cache writer visible, including fills on entirely empty tiles.
        barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdFillBuffer(cmd,reflectionCache.handle,0,cacheTag==1?cacheBytes:sizeof(cacheCounts),0);
        if(reflectionMotion){
            // Unwritten pixels (sky or partially covered jobs) must not
            // inherit guides from two frames ago. Preserve the prior bank.
            const auto offset=sizeof(cacheCounts)+(3-previous)*motionBytes();
            vkCmdFillBuffer(cmd,reflectionCache.handle,offset,motionBytes(),0);
        }
        barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
    }
    void dispatch(VkCommandBuffer cmd,int stage,const LightingPush& pc){
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,passes[stage]);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set,0,nullptr);
        vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);
        vkCmdDispatch(cmd,((stage?pc.width:pc.w)+7)/8,((stage?pc.height:pc.h)+7)/8,1);
        barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
    }
    void submit(FrameResources& frame){
        timer.mark(frame.commands,LightStage::Span);
        check(vkEndCommandBuffer(frame.commands),"end lighting");
        timer.add(timer.timing.record,timer.recording);
        timer.collect(submit_and_wait(c,frame));
    }
    bool publish(FrameResources& frame,bool layers,float* dst,size_t bytes,uint64_t errors,bool motion=false){
        auto cmd=frame.commands;
        auto& staging=layers?debug:host;
        const size_t extra=layers?0:cacheReadbackBytes();
        // Explicit motion and layer reads share one staging allocation. The
        // larger layer payload must fit even when motion was queried first.
        if(!staging.handle)c.make_buffer(staging,layers?VkDeviceSize(width)*height*64:bytes+extra,
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        VkPipelineStageFlags src=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        VkAccessFlags writes=VK_ACCESS_SHADER_WRITE_BIT;
        if(extra){src|=VK_PIPELINE_STAGE_TRANSFER_BIT;writes|=VK_ACCESS_TRANSFER_WRITE_BIT;}
        barrier(cmd,src,writes,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy copy{motion?sizeof(cacheCounts)+2*motionBytes():0,0,bytes};
        vkCmdCopyBuffer(cmd,motion?reflectionCache.handle:buffers[layers?0:4].handle,staging.handle,1,&copy);
        if(extra){
            VkBufferCopy counters{0,bytes,extra};
            vkCmdCopyBuffer(cmd,reflectionCache.handle,staging.handle,1,&counters);
        }
        barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
        timer.mark(cmd,LightStage::Copy);
        submit(frame);
        require(c.errors.load()==errors,"Vulkan validation failed during lighting capture");
        const auto copyStart=timer.now();
        void* mapped=nullptr;
        check(vkMapMemory(c.device,staging.memory,0,bytes+extra,0,&mapped),"map lighting readback");
        bool finite=true;
        if(layers)std::memcpy(dst,mapped,bytes);
        else finite=copyLightingRgba(dst,mapped,bytes/16);
        if(extra)std::memcpy(cacheCounts,static_cast<const uint8_t*>(mapped)+bytes,extra);
        vkUnmapMemory(c.device,staging.memory);
        timer.add(timer.timing.hostcopy,copyStart);
        ++c.readback_info.map_calls;++c.readback_info.unmap_calls;
        c.telemetry.readback_bytes+=bytes+extra;c.readback_info.copied_bytes+=bytes+extra;
        return finite;
    }

    // Merge both world poses of every moving instance, padding outwards
    // for FP32 transform evaluation as in the resident top-level BVH.
    static void merge_bounds(float* box,const std::array<float,6>& local,const float* world){
        constexpr double limit=std::numeric_limits<float>::max();
        for(uint32_t row=0;row<3;++row){
            double low=world[12+row],high=low,scale=std::abs(low);
            for(uint32_t col=0;col<3;++col){
                const double factor=world[4*col+row];
                const double a=factor*local[col],b=factor*local[col+3];
                low+=std::min(a,b);high+=std::max(a,b);
                scale+=std::max(std::abs(a),std::abs(b));
            }
            const double pad=32.*std::numeric_limits<float>::epsilon()*scale;
            const float lo=std::nextafter(float(std::max(-limit,low-pad)),-float(limit));
            const float hi=std::nextafter(float(std::min(limit,high+pad)),float(limit));
            box[row]=box[3]?std::min(box[row],lo):lo;
            box[4+row]=box[3]?std::max(box[4+row],hi):hi;
        }
        box[3]=1.f;
    }
    bool hasHistory() const {return cacheMode && cacheMode!=4;}
    void upload_cache_motion(const ResidentState& scene,const float* motion,const float* matrices,uint32_t slots){
        const size_t count=size_t(slots)*16;
        cacheMotion.resize(count+16*motionBoxes);
        if(slots)std::copy_n(motion,count,cacheMotion.data());
        auto* boxes=cacheMotion.data()+count;
        std::fill_n(boxes,16*motionBoxes,0.f);
        uint32_t used=0,representative[motionBoxes]{};
        // Leave the largest three receivers separate from the remaining
        // scene. Four current bounds fit in unused columns of the motion
        // upload. Rays missing all four boxes cannot have a new blocker.
        double sizes[3]{-1.,-1.,-1.};
        uint32_t regions=0;
        for(uint32_t i=0;i<slots;++i){
            const size_t offset=size_t(i)*16;
            const auto& local=scene.bounds[scene.instances[i].mesh_index];
            float current[8]{};
            merge_bounds(current,local,matrices+offset);
            const double x=current[4]-current[0],y=current[5]-current[1],z=current[6]-current[2];
            double area=x*y+x*z+y*z;
            for(unsigned j=0;j<3;++j)if(area>sizes[j]){
                std::swap(area,sizes[j]);
                std::swap_ranges(current,current+8,boxes+j*16+8);
            }
            if(current[3]){
                auto* rest=boxes+3*16+8;
                for(unsigned j=0;j<3;++j){
                    rest[j]=rest[3]?std::min(rest[j],current[j]):current[j];
                    rest[4+j]=rest[3]?std::max(rest[4+j],current[4+j]):current[4+j];
                }
                rest[3]=1.f;
            }
            if(regions<4)++regions;
            const bool moving=cacheTag>1 && std::memcmp(matrices+offset,lastInstances.data()+offset,64);
            // Reprojection consumes xyz only. The unused fourth row marks
            // stationary instances without changing the legacy host ABI.
            cacheMotion[offset+15]=moving?0.f:1.f;
            if(moving){
                // Keep disjoint movers separate. The last entry also covers
                // every overflow instance so none can silently disappear.
                // Material sections of one rigid body share both transforms.
                uint32_t k=0;
                for(;k<used;++k){
                    const size_t other=size_t(representative[k])*16;
                    if(!std::memcmp(matrices+offset,matrices+other,64) &&
                       !std::memcmp(lastInstances.data()+offset,lastInstances.data()+other,64))break;
                }
                if(k==used && used<motionBoxes)representative[used++]=i;
                auto* box=boxes+16*std::min(k,motionBoxes-1);
                merge_bounds(box,local,lastInstances.data()+offset);
                merge_bounds(box,local,matrices+offset);
                // Upper bound on the displacement of any point in this mesh.
                double squared=0;
                for(unsigned row=0;row<3;++row){
                    auto delta=[&](unsigned col){
                        const auto j=offset+4*col+row;
                        return double(matrices[j])-lastInstances[j];
                    };
                    double span=std::abs(delta(3));
                    for(unsigned col=0;col<3;++col)
                        span+=std::abs(delta(col))*std::max(std::abs(local[col]),std::abs(local[col+3]));
                    squared+=span*span;
                }
                box[7]=std::max(box[7],float(std::sqrt(squared)));
            }
        }
        boxes[3]=float(used);
        boxes[11]=float(regions);
        c.upload(buffers[5],cacheMotion.data(),cacheMotion.size()*sizeof(float));
    }

    PrLightingStats capture(const float* matrices,uint32_t slots,const PrParams* cameras,uint32_t samples,
            uint32_t w,uint32_t h,const PrLightingSettings& opt,const float* motion,float* out,size_t bytes){
        const auto captureStart=timer.mode?HostClock::now():HostClock::time_point{};
        bool finite=true;
        require(samples && samples<=256 && cameras && out && bytes==uint64_t(w)*h*16,"invalid lighting output or cameras");
        require(slots==c.resident_properties.instance_count && (!slots || (matrices && motion)),"lighting instance count mismatch");
        for(float strength:{opt.spatial,opt.temporal,opt.aa})
            require(strength>=0 && strength<=1,"lighting strength outside [0,1]");
        require(opt.reset<=1 && std::abs(opt.jitter_x)<=.5f && std::abs(opt.jitter_y)<=.5f,"invalid lighting jitter/reset");
        for(uint32_t i=0;i<slots*16;++i)require(std::isfinite(motion[i]),"invalid lighting motion");
        for(uint32_t i=0;i<samples;++i){
            validate_resident_uniforms(c,cameras[i],w,h);
            require(cameras[i].counts[2]==1,"lighting requires color cameras");
        }
        require(VkDeviceSize(w)*h*64<=c.storage_buffer_limit && w<=graphics.limit.width && h<=graphics.limit.height,
                "lighting extent exceeds MSAA or storage buffer limits");
        VkDeviceSize requiredCacheBytes=cacheReadbackBytes();
        uint32_t lenses=0;
        if(hasHistory()){
            // One 16-byte key and two lobes with up to four 16-byte entries each.
            const VkDeviceSize lensBytes=VkDeviceSize(w)*h*(16+32*c.rough_reflection_samples);
            require(lensBytes+sizeof(cacheCounts)<=c.storage_buffer_limit &&
                    (VkDeviceSize(slots)+motionBoxes)*64<=c.storage_buffer_limit,
                    "reflection cache exceeds storage buffer range for one lens");
            lenses=samples>1 && lensBytes*2+sizeof(cacheCounts)<=c.storage_buffer_limit?2u:1u;
            requiredCacheBytes=sizeof(cacheCounts)+lensBytes*lenses;
        }else if(reflectionMotion){
            requiredCacheBytes+=3*VkDeviceSize(w)*h*motionStride;
            require(requiredCacheBytes<=c.storage_buffer_limit &&
                    (VkDeviceSize(slots)+1)*64<=c.storage_buffer_limit,
                    "reflection motion exceeds storage buffer range");
        }
        auto& scene=*c.resident_state;
        auto transforms=resident_transforms(scene,matrices,slots);
        const auto errors=c.errors.load();
        try {
            timer.start();
            const auto sameLighting=[](const PrParams& a,const PrParams& b){
                const size_t n=b.counts[0]*sizeof(b.light_colors[0]);
                return a.counts[0]==b.counts[0] && a.options[1]==b.options[1] &&
                       !std::memcmp(a.light_directions,b.light_directions,n) &&
                       !std::memcmp(a.light_colors,b.light_colors,n);
            };
            bool reset=opt.reset || width!=w || height!=h;
            if(reuseLighting){
                // The C API also accepts changes between captures and lenses.
                // Direct light at a receiver cannot detect all relit bounces.
                reset|=lastCameras.size()!=samples;
                for(uint32_t i=0;!reset && i<samples;++i)
                    reset=!sameLighting(lastCameras[i],cameras[i]);
                if(reset)previous=2;
            }
            prepare(w,h,slots,requiredCacheBytes);
            LightingPush pc{w,h,uint32_t(valid && !reset && (opt.temporal>0 || opt.aa>0)),slots,opt.spatial,opt.temporal,opt.aa,0,
                            {opt.jitter_x,opt.jitter_y,jitter[0],jitter[1]}};
            LightingReusePush reuse{w,h,uint32_t(pc.history && opt.temporal>0),previous-2};
            if(hasHistory()){
                cacheLenses=lenses;
                if(!cacheTag || cacheTag==(UINT32_MAX>>10) || lastCameras.size()!=samples ||
                   lastInstances.size()!=size_t(slots)*16)reuse.enabled=0;
                // 0 bypasses cache access. Tag 1 always starts with empty data.
                cacheTag=opt.temporal==0?0u:reuse.enabled?cacheTag+1:1u;
            }
            auto& frame=resident_target(c,scene,w,h,scene.target,false);
            auto uploadStart=timer.now();
            if(hasHistory())upload_cache_motion(scene,motion,matrices,slots);
            else if(reflectionMotion){
                // Projection matrices already include both frames' intrinsics.
                // The extra column permits unprojecting in the previous eye.
                const size_t count=size_t(slots)*16;
                cacheMotion.resize(count+16);
                if(slots)std::copy_n(motion,count,cacheMotion.data());
                const auto& previousEye=pc.history?lastCameras.front():cameras[0];
                std::copy_n(previousEye.intrinsics,4,cacheMotion.data()+count);
                c.upload(buffers[5],cacheMotion.data(),cacheMotion.size()*sizeof(float));
            }
            else if(slots)c.upload(buffers[5],motion,slots*64);
            if(slots)c.upload(scene.transforms,transforms.data(),slots*sizeof(GpuTransform));
            upload_ray_instances(c,scene,transforms);
            auto& info=c.resident_properties;
            if(hasHistory())info.parameter_upload_bytes+=motionBoxes*64;
            if(reflectionMotion)info.parameter_upload_bytes+=64;
            if(!info.captures){
                c.upload(scene.studio,&c.studio,c.studio_bytes);
                info.parameter_upload_bytes+=c.studio_bytes;
            }
            timer.add(timer.timing.upload,uploadStart);
            info.host_transform_input_bytes+=slots*64;
            info.transform_upload_bytes+=slots*sizeof(GpuTransform);
            uint32_t fixedViews=0;
            if(reuseLighting){
                const size_t count=size_t(slots)*16;
                if(cacheTag>1)for(uint32_t i=0;i<cacheLenses;++i)
                    if(!std::memcmp(&lastCameras[i],&cameras[i],sizeof(PrParams)))fixedViews|=1u<<i;
                if(reuse.enabled && lastCameras.size()==samples && lastInstances.size()==count &&
                   !std::memcmp(lastCameras.data(),cameras,samples*sizeof(PrParams)) &&
                   (!count || !std::memcmp(lastInstances.data(),matrices,count*sizeof(float))))
                    // On the first static frame, don't recycle a lens average
                    // that already contains approximated reflection lighting.
                    reuse.enabled=hasHistory() && cacheCounts[7]?3u:2u;
                lastCameras.assign(cameras,cameras+samples);
                if(count)lastInstances.assign(matrices,matrices+count);
                std::copy_n(pc.jitter,4,reuse.jitter);
                std::copy_n(cameras[0].view,16,reuse.view);
                std::copy_n(cameras[0].intrinsics,4,reuse.intrinsics);
            }
            PrLightingStats stats{samples,0,pc.history,static_cast<uint32_t>(bytes)};
            // Bound a submission's ray-query work. The viewport is invariant.
            // Fit small non-square images into one submission per lens too.
            const auto tilesX=(w+waveSide-1)/waveSide,tilesY=(h+waveSide-1)/waveSide;
            const uint32_t span=!batchWaves?side:
                uint64_t(tilesX)*tilesY<=maxWaveTiles?std::max(w,h):batchSide;
            const bool sharedLighting=((diffuseMode&2u) || pairedPanels) && samples>=2 && opt.temporal>0 &&
                                      sameLighting(cameras[0],cameras[1]);
            const bool paired=sharedLighting && ((diffuseMode&8u) || pairedPanels) &&
                              samples==2 && reuse.enabled==1;
            for(uint32_t i=0;i<samples;i++){
                const auto& params=cameras[i];
                uploadStart=timer.now();
                upload_camera_params(c,frame,params,false,0);
                timer.add(timer.timing.upload,uploadStart);
                pc.lens=float(i);
                // Only the second lens sees unaveraged current-frame samples.
                // Bit 31 is independent of the reflection history allocation.
                const bool secondLens=sharedLighting && i==1;
                const bool reuseLens=secondLens && (diffuseMode&2u);
                reuse.phase=(previous-2)|(uint32_t(paired)<<30)|(uint32_t(secondLens)<<31);
                if(reflectionMotion && i)reuse.phase|=1u<<29;
                if(cacheTag){
                    // Low bits 0..2 retain phase and the four visibility bins.
                    const uint32_t lens=i<cacheLenses?i+1:0;
                    const bool fixed=lens && (fixedViews&(1u<<i));
                    reuse.phase|=(cacheMode<<3)|(lens<<5)|(uint32_t(fixed)<<7)|(cacheTag<<8);
                }
                for(pc.y=0;pc.y<h;pc.y+=span)for(pc.x=0;pc.x<w;pc.x+=span){
                    pc.w=std::min(span,w-pc.x);pc.h=std::min(span,h-pc.y);
                    auto cmd=begin(frame);
                    if(!pc.x && !pc.y){
                        if(reuseLens){
                            // Publish all first-lens resolves before any raw
                            // read. A tile consumes its samples before resolve.
                            barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT);
                        }
                        if(!i && reuseLighting){
                            if(cacheMode)reset_cache(cmd);
                            // Publish the old raw buffer to fragment readers, and
                            // finish old spatial reads before writing the new raw target.
                            barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
                        }
                        if(!i){
                            record_ray_update(c,scene,cmd,traceSet!=VK_NULL_HANDLE);
                            // Textures and static tables are uploaded before
                            // scheduling is chosen. Publish them to compute too.
                            if(traceSet)barrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_WRITE_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_UNIFORM_READ_BIT);
                        }
                        barrier(cmd,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_WRITE_BIT,
                            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT|VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_UNIFORM_READ_BIT);
                    }
                    timer.mark(cmd,LightStage::Scene);
                    lighting_graphics_record(graphics,frame,params,{{int32_t(pc.x),int32_t(pc.y)},{pc.w,pc.h}},reuse,timer);
                    timer.mark(cmd,traceSet?LightStage::Surface:LightStage::Fused);
                    // Subdivide only compute scratch. Keep raster submissions and
                    // temporal coordinates identical to the compact renderer.
                    const uint32_t block=wavefront?waveSide:side;
                    for(uint32_t y=0;y<pc.h;y+=block)for(uint32_t x=0;x<pc.w;x+=block){
                        LightingPush part=pc;
                        part.x+=x;part.y+=y;
                        part.w=std::min(block,pc.w-x);part.h=std::min(block,pc.h-y);
                        if(traceSet)record_queue(cmd,frame,part,reuse);
                        dispatch(cmd,0,part);
                        timer.mark(cmd,LightStage::Resolve);
                    }
                    ++stats.tiles;
                    if(i+1==samples && pc.x+pc.w==w && pc.y+pc.h==h){
                        // The two full-image kernels can see neighbors across all tile seams.
                        // Spatial dispatch reclaims the previous raw samples only
                        // after every fragment of every tile/lens has read them.
                        if(graphics.reuse_set)
                            barrier(cmd,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT);
                        dispatch(cmd,1,pc);
                        timer.mark(cmd,LightStage::Spatial);
                        auto temporal=pc;
                        if(reflectionMotion)temporal.x=previous-2;
                        dispatch(cmd,2,temporal);
                        timer.mark(cmd,LightStage::Temporal);
                        finite=publish(frame,false,out,bytes,errors);
                    }else submit(frame);
                }
            }
            require(finite,"nonfinite lighting result, history discarded");
            count_camera(c,cameras[0],true,false);
            c.msaa_info.color_passes+=samples-1;c.msaa_info.resolve_passes+=samples-1;
            ++c.indirect_info.captures;++c.indirect_info.rgb_captures;
            ++c.reflection_info.captures;++c.reflection_info.rgb_captures;
            previous=5-previous;valid=true;
            jitter[0]=opt.jitter_x;jitter[1]=opt.jitter_y;
            cacheReady=cacheMode!=0;
            timer.finish(captureStart);
            return stats;
        }catch(...){
            valid=false;
            // A numerical rejection happens after a completed readback.
            // The next frame may recover with a fresh history.
            if(finite)c.poisoned=true;
            throw;
        }
    }
};
