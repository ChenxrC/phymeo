// Optional independent dielectric resampling; configured after linear output.
void dielectric_accumulation_setup(Context& c){
    auto& info=c.dielectric_accumulation_info;
    require(info.supported&&c.dielectric_camera_accumulation_compatible,
            "dielectric independent-batch main/fullscreen shader ABI unavailable");
    require(c.linear_output&&c.dielectric_info.enabled&&c.progressive_info.enabled&&
            c.progressive_state&&c.dielectric_state->camera&&c.dielectric_state->camera->pipeline&&
            !c.properties.captures&&!c.poisoned&&!info.enabled,"dielectric accumulation requires configured uncaptured fullscreen HDR session");
    void* mapping{};check(vkMapMemory(c.device,c.dielectric_state->records.memory,0,VK_WHOLE_SIZE,0,&mapping),"dielectric accumulation map");
    auto* word=reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(mapping)+28);*word|=1024u;
    vkUnmapMemory(c.device,c.dielectric_state->records.memory);
    info.enabled=1;info.max_batches=4096;info.camera_samples=c.dielectric_camera_info.camera_samples;
    info.fresnel_samples=c.dielectric_info.samples_per_pixel;
    c.progressive_info.max_batches=4096;c.progressive_info.seed=c.dielectric_info.seed;
    c.progressive_info.samples_per_batch=info.camera_samples*info.fresnel_samples;
}
