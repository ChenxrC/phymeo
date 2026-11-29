// Include after resident_dielectric.inc; Context owns a shared_ptr to this state.
struct DielectricGuidesState {
    Context& c;Buffer output{};size_t bytes{};uint32_t prepared_batch{};bool prepared=false;
    PrResidentDielectricGuidesInfo info{1,1,1,0,0,0,48,0,0,0,0,0};
    explicit DielectricGuidesState(Context& owner):c(owner){info.guides_abi_version=c.dielectric_guides_layout;info.record_bytes=info.guides_abi_version==2?64u:48u;}
    ~DielectricGuidesState(){
        release(output.handle,[&](auto h){vkDestroyBuffer(c.device,h,nullptr);});
        c.free_memory(output.memory,output.allocation);
    }
};
void dielectric_guides_setup(Context& c,uint32_t enabled,bool unique_fullscreen) {
    require(enabled==1,"dielectric guides setup requires enabled=1");
    require(c.resident_state&&c.linear_output&&c.dielectric_info.enabled&&!c.poisoned,
            "dielectric guides require configured resident smooth RGB transport");
    require(!c.properties.captures&&!c.dielectric_guides_state,
            "dielectric guides must be enabled once before capture");
    require(c.dielectric_guides_compatible&&c.dielectric_guides_fullscreen_compatible,
            "dielectric guides main/fullscreen shader ABI unavailable; no fallback");
    require(unique_fullscreen&&c.dielectric_state->camera&&c.dielectric_state->camera->pipeline,
            "dielectric guides require a unique fullscreen RGB invocation per pixel");
    auto state=std::make_shared<DielectricGuidesState>(c);
    state->info.camera_samples=c.dielectric_camera_info.camera_samples;
    state->info.fresnel_samples=c.dielectric_info.samples_per_pixel;
    void* mapping{};
    check(vkMapMemory(c.device,c.dielectric_state->records.memory,0,VK_WHOLE_SIZE,0,&mapping),"guides enable map");
    static_cast<uint32_t*>(mapping)[7]|=2048u;
    vkUnmapMemory(c.device,c.dielectric_state->records.memory);
    c.dielectric_guides_state=std::move(state);
}
void dielectric_guides_prepare(Context& c,uint32_t width,uint32_t height,uint32_t batch,bool reset) {
    if(!c.dielectric_guides_state)return;
    auto& state=*c.dielectric_guides_state;
    require(width&&height&&width<=c.properties.max_width&&height<=c.properties.max_height&&batch<4096,
            "invalid dielectric guides extent/batch");
    require((reset&&batch==0)||(!reset&&batch==state.info.batches),"dielectric guides/RGB history mismatch");
    const uint64_t bytes=uint64_t(width)*height*2ull*state.info.record_bytes;
    require(bytes<=c.storage_buffer_limit&&bytes<=SIZE_MAX,"dielectric guide output exceeds storage-buffer range");
    state.info.valid=0;
    if(state.info.width!=width||state.info.height!=height){
        require(reset,"dielectric guides resize must reset matching RGB history");
        // Allocation is owned immediately; partial failures are reclaimed by RAII.
        auto replacement=std::make_shared<DielectricGuidesState>(c);
        replacement->info=state.info;replacement->info.width=width;replacement->info.height=height;
        replacement->bytes=static_cast<size_t>(bytes);
        c.make_buffer(replacement->output,bytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        c.dielectric_guides_state=std::move(replacement);
    }
    auto& current=*c.dielectric_guides_state;
    current.prepared_batch=batch;current.prepared=true;
}
void dielectric_guides_barrier(Context& c,VkCommandBuffer command) {
    if(!c.dielectric_guides_state)return;
    auto& state=*c.dielectric_guides_state;
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.buffer=state.output.handle;barrier.size=state.bytes;
    barrier.srcQueueFamilyIndex=barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT|VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0,0,nullptr,1,&barrier,0,nullptr);
}
void dielectric_guides_publish(Context& c,uint32_t batch) {
    if(!c.dielectric_guides_state)return;
    auto& state=*c.dielectric_guides_state;auto& info=state.info;
    require(state.prepared&&state.prepared_batch==batch,"dielectric guides publish has no matching prepared RGB batch");
    require(!c.poisoned&&c.dielectric_info.fatal_flags==0,"failed RGB cannot publish dielectric guides");
    info.batches=uint64_t(batch)+1;info.valid=1;++info.rgb_captures;state.prepared=false;
}
void dielectric_guides_invalidate(Context& c) {
    if(c.dielectric_guides_state){c.dielectric_guides_state->info.valid=0;c.dielectric_guides_state->prepared=false;}
}
void dielectric_guides_query(Context& c,PrResidentDielectricGuidesInfo* output) {
    require(output,"null dielectric guides info");
    *output=c.dielectric_guides_state?c.dielectric_guides_state->info:
        PrResidentDielectricGuidesInfo{c.dielectric_guides_layout,uint32_t(c.dielectric_guides_compatible&&c.dielectric_guides_fullscreen_compatible),0,0,0,0,c.dielectric_guides_layout==2?64u:48u,0,0,0,0,0};
    if(c.poisoned)output->valid=0;
}
void dielectric_guides_read(Context& c,uint32_t accumulated,void* output,size_t bytes) {
    require(accumulated<=1&&output&&!c.poisoned&&c.dielectric_guides_state,
            "dielectric guides read requires open configured session");
    auto& state=*c.dielectric_guides_state;
    require(state.info.valid&&state.info.batches,"dielectric guides require matching accepted RGB exposure");
    require(bytes==uint64_t(state.info.width)*state.info.height*state.info.record_bytes,
            "dielectric guides read size mismatch");
    void* mapping{};
    check(vkMapMemory(c.device,state.output.memory,0,state.bytes,0,&mapping),"dielectric guides read map");
    const auto* source=static_cast<const uint8_t*>(mapping);auto* target=static_cast<uint8_t*>(output);
    const size_t stride=state.info.record_bytes,pixels=bytes/stride;
    for(size_t i=0;i<pixels;++i)std::memcpy(target+i*stride,source+(2*i+accumulated)*stride,stride);
    vkUnmapMemory(c.device,state.output.memory);
    c.telemetry.readback_bytes+=bytes;
}
