constexpr size_t DIELECTRIC_STATUS_COPY_BYTES=144,DIELECTRIC_STATUS_STORAGE_BYTES=144+16*64*32;
size_t dielectric_status_copy_bytes(const Context& c){return c.dielectric_status_layout>=5?192:DIELECTRIC_STATUS_COPY_BYTES;}
size_t dielectric_status_storage_bytes(const Context& c){return dielectric_status_copy_bytes(c)+16*64*32;}

// Optional smooth-dielectric transport resources, separate from opaque ABI.
struct DielectricCameraState {
    Context& c;VkShaderModule vertex{},fragment{};VkPipeline pipeline{};VkPipelineLayout sliced_layout{};
    explicit DielectricCameraState(Context& owner):c(owner){}
    ~DielectricCameraState(){
        release(pipeline,[&](auto h){vkDestroyPipeline(c.device,h,nullptr);});
        release(sliced_layout,[&](auto h){vkDestroyPipelineLayout(c.device,h,nullptr);});
        release(fragment,[&](auto h){vkDestroyShaderModule(c.device,h,nullptr);});
        release(vertex,[&](auto h){vkDestroyShaderModule(c.device,h,nullptr);});
    }
};
struct DielectricState {
    Context& c;Buffer records{},status{};size_t bytes{};
    std::unique_ptr<DielectricCameraState> camera;
    explicit DielectricState(Context& owner):c(owner){}
    ~DielectricState(){camera.reset();for(auto* buffer:{&records,&status}){
        release(buffer->handle,[&](auto h){vkDestroyBuffer(c.device,h,nullptr);});
        c.free_memory(buffer->memory,buffer->allocation);
    }}
};
void dielectric_setup(Context& c,const PrResidentDielectric* records,size_t count,
                      uint32_t max_events,uint32_t samples,uint32_t seed,const uint32_t* camera,size_t depth) {
    require(c.dielectric_info.supported&&c.dielectric_info.shader_compatible&&c.linear_output&&c.ray_query,
            "dielectric hardware shader ABI unavailable");
    require(c.resident_state&&!c.poisoned&&!c.properties.captures&&!c.dielectric_info.enabled,
            "dielectric setup requires an uploaded uncaptured scene");
    require(count==c.resident_state->instances.size()&&(!count||records),"dielectric records must match instance slots");
    require(max_events>=2&&max_events<=32&&samples>=1&&samples<=64&&depth<=8&&(!depth||camera),"dielectric budget or camera stack invalid");
    const size_t bytes=64+count*sizeof(PrResidentDielectric);
    require(bytes<=c.storage_buffer_limit,"dielectric records exceed storage-buffer range");
    for(size_t i=0;i<count;++i){const auto& r=records[i];
        for(float v:r.optical)require(std::isfinite(v),"dielectric optical coefficient nonfinite");
        for(float v:r.attenuation)require(std::isfinite(v),"dielectric attenuation coefficient nonfinite");
        require(r.optical[3]==0.f||r.optical[3]==1.f,"dielectric enable flag must be zero/one");
        if(r.optical[3]==0.f){for(float v:r.optical)require(v==0.f,"disabled dielectric record must be zero");
            for(float v:r.attenuation)require(v==0.f,"disabled dielectric attenuation must be zero");continue;}
        require(r.optical[0]>=1.f&&r.optical[1]>=1.f&&r.optical[2]==1.f,"smooth dielectric requires physical IOR and full transmission");
        for(uint32_t k=0;k<3;++k)require(r.attenuation[k]>=0.f&&r.attenuation[k]<=1.f,"dielectric attenuation color outside [0,1]");
        require(r.attenuation[3]>=0.f,"dielectric attenuation reference distance negative");
    }
    float previous=1.f;
    for(size_t i=0;i<depth;++i){require(camera[i]<count&&records[camera[i]].optical[3]==1.f,"camera medium slot invalid");
        for(size_t j=0;j<i;++j)require(camera[j]!=camera[i],"camera medium stack repeats boundary");
        const auto& r=records[camera[i]];
        require(std::abs(previous-r.optical[1])<=1e-5f*std::max(previous,r.optical[1]),"camera medium exterior IOR does not match enclosing medium");
        previous=r.optical[0];
    }
    std::vector<uint8_t> payload(bytes);auto* header=reinterpret_cast<uint32_t*>(payload.data());
    header[0]=1;header[1]=static_cast<uint32_t>(count);header[2]=max_events;header[3]=samples;
    header[4]=static_cast<uint32_t>(depth);header[5]=seed;header[6]=64;header[7]=1;
    for(uint32_t i=0;i<8;++i)header[8+i]=i<depth?camera[i]:UINT32_MAX;
    if(count)std::memcpy(payload.data()+64,records,count*sizeof(*records));
    auto state=std::make_shared<DielectricState>(c);state->bytes=bytes;
    c.make_buffer(state->records,bytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    c.upload(state->records,payload.data(),bytes);
    c.make_buffer(state->status,dielectric_status_storage_bytes(c),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    c.dielectric_state=std::move(state);
    auto& info=c.dielectric_info;info.enabled=1;info.record_count=static_cast<uint32_t>(count);
    info.max_events=max_events;info.samples_per_pixel=samples;info.seed=seed;info.camera_depth=static_cast<uint32_t>(depth);
}
void dielectric_record_begin(Context& c,VkCommandBuffer command){
    auto& state=*c.dielectric_state;
    // A previous frame's fragment/transfer accesses complete before reuse.
    VkBufferMemoryBarrier before{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    before.buffer=state.status.handle;before.size=dielectric_status_storage_bytes(c);
    before.srcQueueFamilyIndex=before.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    before.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_READ_BIT;
    before.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,1,&before,0,nullptr);
    vkCmdFillBuffer(command,state.status.handle,0,dielectric_status_storage_bytes(c),0);
    before.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;before.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,0,0,nullptr,1,&before,0,nullptr);
}
void dielectric_record_finish(Context& c,FrameResources& frame,size_t offset){
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.buffer=c.dielectric_state->status.handle;barrier.size=dielectric_status_storage_bytes(c);
    barrier.srcQueueFamilyIndex=barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(frame.commands,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,1,&barrier,0,nullptr);
    VkBufferCopy copy{0,offset,dielectric_status_copy_bytes(c)};
    vkCmdCopyBuffer(frame.commands,c.dielectric_state->status.handle,frame.readback.handle,1,&copy);
}

void resident_set_footprint_options(Context& c,uint32_t samples,uint32_t aniso){
    require(c.footprint_info.supported&&c.dielectric_state&&!c.poisoned&&!c.properties.captures,"full footprint options require uncaptured configured transport");
    require(samples==4||samples==16||samples==64,"field node count must be4/16/64");
    require(aniso==1||aniso==2||aniso==4||aniso==8||aniso==16,"footprint anisotropy invalid");
    require(c.filtering_field_samples==0||c.filtering_field_samples==samples,"full field options differ from immutable maps");
    require(!c.filtering_info.enabled||c.filtering_info.max_anisotropy==aniso,"full field options differ from immutable color/normal anisotropy");
    require(!c.pixel_environment_info.loaded||c.pixel_environment_info.max_anisotropy==aniso,"full field options differ from immutable pixel environment");
    require(!c.panorama_info.loaded||c.panorama_info.max_anisotropy==aniso,"full field options differ from immutable source panorama");
    void* mapped=nullptr;check(vkMapMemory(c.device,c.dielectric_state->records.memory,0,c.dielectric_state->bytes,0,&mapped),"footprint option map");
    auto* words=static_cast<uint32_t*>(mapped);words[7]=(words[7]&~0x00ff0000u)|(samples<<16);
    vkUnmapMemory(c.device,c.dielectric_state->records.memory);
    c.filtering_field_samples=samples;c.footprint_info.field_samples=samples;c.footprint_info.max_anisotropy=aniso;
}
