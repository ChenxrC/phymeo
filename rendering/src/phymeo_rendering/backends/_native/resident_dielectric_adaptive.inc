// Q04: host-visible coherent statistics, GPU-only variance/allocation/means.
struct AdaptiveHeader {uint32_t budgets[4];float errors[4];uint32_t dispatch[4],counters[4];};
static_assert(sizeof(AdaptiveHeader)==64,"adaptive GPU header");
struct DielectricAdaptiveState {
    Context& c;PrResidentDielectricAdaptiveSettings settings{};Buffer output{};void* mapping{};
    size_t bytes{};uint32_t width{},height{};bool plan_ready=false;
    explicit DielectricAdaptiveState(Context& owner):c(owner){}
    void clear(){
        if(mapping){vkUnmapMemory(c.device,output.memory);mapping=nullptr;}
        release(output.handle,[&](auto h){vkDestroyBuffer(c.device,h,nullptr);});
        c.free_memory(output.memory,output.allocation);bytes=0;width=height=0;plan_ready=false;
    }
    ~DielectricAdaptiveState(){clear();}
};
void dielectric_adaptive_invalidate(Context& c){
    if(c.dielectric_adaptive_state){c.dielectric_adaptive_state->plan_ready=false;c.dielectric_adaptive_info.valid=0;c.dielectric_adaptive_info.pilot_ready=0;}
}
void dielectric_adaptive_setup(Context& c,const PrResidentDielectricAdaptiveSettings& s,const uint32_t* code,size_t bytes){
    auto& info=c.dielectric_adaptive_info;
    require(info.supported&&c.dielectric_adaptive_fullscreen_compatible&&c.dielectric_accumulation_info.enabled&&
            !c.properties.captures&&!c.poisoned&&!info.enabled,"adaptive sampling requires uncaptured independent fullscreen dielectric accumulation ABI");
    require(s.min_batches>=4&&s.max_batches<=64&&s.min_batches<=s.max_batches&&s.pilot_batches>=2&&s.pilot_batches<=8&&
            s.exploration_interval>=1&&s.exploration_interval<=s.max_batches,"adaptive sampling budget invalid");
    require(c.dielectric_info.samples_per_pixel>=4&&c.dielectric_camera_info.camera_samples*c.dielectric_info.samples_per_pixel>=32,
            "adaptive sampling requires Fresnel>=4 and camera*Fresnel>=32");
    for(float x:{s.absolute_error,s.relative_error,s.luminance_floor})require(std::isfinite(x)&&x>=0.f&&(x==0.f||x>=std::numeric_limits<float>::min()),"adaptive threshold is not normal finite FP32");
    const float tolerance=std::max(s.absolute_error,s.relative_error*s.luminance_floor);
    require(s.reserved==0.f&&s.luminance_floor>0.f&&std::isfinite(tolerance)&&tolerance>=std::numeric_limits<float>::min(),"adaptive tolerance is not positive normal finite FP32");
    auto previous=c.progressive_state;const auto old_info=c.progressive_info;c.progressive_info.enabled=0;
    try{progressive_setup(c,1,code,bytes,false,false,true);}catch(...){c.progressive_state=previous;c.progressive_info=old_info;throw;}
    auto state=std::make_shared<DielectricAdaptiveState>(c);state->settings=s;c.dielectric_adaptive_state=state;
    info.enabled=1;info.record_bytes=32;info.min_batches=s.min_batches;info.max_batches=s.max_batches;
    info.pilot_batches=s.pilot_batches;info.exploration_interval=s.exploration_interval;
    c.progressive_info.max_batches=s.max_batches;c.progressive_info.seed=c.dielectric_info.seed;
    c.progressive_info.samples_per_batch=c.dielectric_camera_info.camera_samples*c.dielectric_info.samples_per_pixel;
    c.dielectric_accumulation_info.max_batches=s.max_batches;
    void* mapping{};check(vkMapMemory(c.device,c.dielectric_state->records.memory,0,VK_WHOLE_SIZE,0,&mapping),"adaptive enable map");
    static_cast<uint32_t*>(mapping)[7]|=4096u;vkUnmapMemory(c.device,c.dielectric_state->records.memory);
}
void dielectric_adaptive_new_exposure(Context& c){
    auto& info=c.dielectric_adaptive_info;const auto reset=info.reset_calls+1;const auto s=c.dielectric_adaptive_state->settings;
    info={};info.adaptive_abi_version=1;info.supported=1;info.enabled=1;info.record_bytes=32;info.reset_calls=reset;
    info.min_batches=s.min_batches;info.max_batches=s.max_batches;info.pilot_batches=s.pilot_batches;info.exploration_interval=s.exploration_interval;
    c.dielectric_adaptive_state->plan_ready=false;
}
void dielectric_adaptive_prepare(Context& c,uint32_t width,uint32_t height,uint32_t index){
    if(!c.dielectric_adaptive_info.enabled)return;
    auto& state=*c.dielectric_adaptive_state;auto& info=c.dielectric_adaptive_info;info.valid=0;
    require(width&&height&&width<=c.properties.max_width&&height<=c.properties.max_height,"adaptive extent invalid");
    require(c.dielectric_adaptive_pilot_phase||state.plan_ready,"adaptive production requires completed independent pilot");
    const uint64_t bytes=64ull+uint64_t(width)*height*32ull;
    require(bytes<=c.storage_buffer_limit&&bytes<=SIZE_MAX,"adaptive statistics exceed storage-buffer range");
    if(state.width!=width||state.height!=height){
        state.clear();c.make_buffer(state.output,bytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        check(vkMapMemory(c.device,state.output.memory,0,VK_WHOLE_SIZE,0,&state.mapping),"adaptive statistics map");
        state.width=width;state.height=height;state.bytes=static_cast<size_t>(bytes);
    }
    const auto s=state.settings;
    const AdaptiveHeader header{{1,s.min_batches,s.max_batches,s.pilot_batches},
        {s.absolute_error,s.relative_error,s.luminance_floor,static_cast<float>(s.exploration_interval)},
        {width,height,index,c.dielectric_adaptive_pilot_phase?1u:0u},{0,0,0,0}};
    std::memcpy(state.mapping,&header,sizeof(header));info.width=width;info.height=height;
}
void dielectric_adaptive_bind_fragment(Context& c,VkDescriptorSet set){
    if(!c.dielectric_adaptive_info.enabled)return;
    auto& s=*c.dielectric_adaptive_state;VkDescriptorBufferInfo buffer{s.output.handle,0,s.bytes};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};write.dstSet=set;write.dstBinding=18;
    write.descriptorCount=1;write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;write.pBufferInfo=&buffer;
    vkUpdateDescriptorSets(c.device,1,&write,0,nullptr);
}
void dielectric_adaptive_bind_compute(Context& c,VkDescriptorSet set){
    if(!c.dielectric_adaptive_info.enabled)return;
    auto& s=*c.dielectric_adaptive_state;VkDescriptorBufferInfo buffer{s.output.handle,0,s.bytes};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};write.dstSet=set;write.dstBinding=4;
    write.descriptorCount=1;write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;write.pBufferInfo=&buffer;
    vkUpdateDescriptorSets(c.device,1,&write,0,nullptr);
}
void dielectric_adaptive_barrier(Context& c,VkCommandBuffer command,VkAccessFlags source,VkAccessFlags target,VkPipelineStageFlags before,VkPipelineStageFlags after){
    if(!c.dielectric_adaptive_info.enabled)return;
    auto& s=*c.dielectric_adaptive_state;VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    b.buffer=s.output.handle;b.size=s.bytes;b.srcQueueFamilyIndex=b.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    b.srcAccessMask=source;b.dstAccessMask=target;vkCmdPipelineBarrier(command,before,after,0,0,nullptr,1,&b,0,nullptr);
}
void dielectric_adaptive_before_fragment(Context& c,VkCommandBuffer command){
    dielectric_adaptive_barrier(c,command,VK_ACCESS_HOST_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
}
void dielectric_adaptive_before_compute(Context& c,VkCommandBuffer command){
    dielectric_adaptive_barrier(c,command,VK_ACCESS_HOST_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
}
void dielectric_adaptive_after_compute(Context& c,VkCommandBuffer command){
    dielectric_adaptive_barrier(c,command,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT|VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
}
void dielectric_adaptive_count_draw(Context& c,uint32_t index,uint64_t wall_ns){
    if(!c.dielectric_adaptive_info.enabled)return;
    auto& state=*c.dielectric_adaptive_state;auto& info=c.dielectric_adaptive_info;
    const auto& header=*static_cast<const AdaptiveHeader*>(state.mapping);
    require(header.counters[1]==0&&header.counters[0]<=uint64_t(state.width)*state.height,"adaptive GPU statistics invalid");
    const uint64_t rays=uint64_t(header.counters[0])*c.dielectric_camera_info.camera_samples;
    const auto& d=c.dielectric_info;
    if(c.dielectric_adaptive_pilot_phase){
        ++info.pilot_subcaptures;info.pilot_camera_rays+=rays;info.pilot_nominal_fresnel_paths+=rays*d.samples_per_pixel;
        info.pilot_paths+=d.paths;info.pilot_ray_queries+=d.ray_queries;info.pilot_shadow_queries+=d.shadow_queries;info.pilot_wall_ns+=wall_ns;
    }else{
        ++info.production_subcaptures;info.production_camera_rays+=rays;info.production_nominal_fresnel_paths+=rays*d.samples_per_pixel;
        info.production_paths+=d.paths;info.production_ray_queries+=d.ray_queries;info.production_shadow_queries+=d.shadow_queries;info.production_wall_ns+=wall_ns;
        info.last_active_pixels=header.counters[0];info.production_batches=index+1;info.valid=1;
        info.flags=header.counters[0]<uint64_t(state.width)*state.height?1u:0u;
    }
}
void dielectric_adaptive_read(Context& c,void* output,size_t bytes){
    auto& info=c.dielectric_adaptive_info;
    require(output&&!c.poisoned&&info.enabled&&info.valid&&c.dielectric_adaptive_state,"sampling statistics require accepted production history");
    auto& state=*c.dielectric_adaptive_state;
    require(bytes==uint64_t(state.width)*state.height*32,"sampling statistics byte extent mismatch");
    std::memcpy(output,static_cast<const uint8_t*>(state.mapping)+64,bytes);++info.stats_readbacks;info.stats_readback_bytes+=bytes;
    c.telemetry.readback_bytes+=bytes;
}
