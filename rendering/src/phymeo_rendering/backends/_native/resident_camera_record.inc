// Shared recording and result accounting for single-camera and batched captures.
void upload_camera_params(Context& c,FrameResources& frame,const PrParams& params,
                          bool progressive_rgb,uint32_t progressive_batch) {
    const bool shared=c.shared_input;
    auto& info=c.resident_properties;
    PrParams submitted=params;
    // Reserved caller words never opt into a display change; only the checked setter does.
    submitted.options[2]=static_cast<float>(c.display_transform);
    // The w lane of camera position is reserved. Only an opted-in ABI may enable lobe rays.
    if(c.reflection_info.shader_compatible) submitted.camera[3]=c.rough_reflection_samples ? float(32+c.rough_reflection_samples) : 0.0f;
    if (c.shared_blas_compatible) submitted.options[3]=shared ? -1.0f : 0.0f;
    // Resident shaders do not use the legacy triangle-count word. The caller
    // still supplies/validates it; only explicit indirect variants read a seed.
    if(c.indirect_info.enabled) submitted.counts[1]=c.indirect_info.seed;
    if(progressive_rgb&&!c.linear_output)submitted.options[3]=static_cast<float>(2*progressive_batch+c.progressive_info.bounces-1);
    if(progressive_rgb&&c.dielectric_accumulation_info.enabled)submitted.options[3]=static_cast<float>(progressive_batch);
    c.upload(frame.uniform, &submitted, sizeof(submitted));
    info.parameter_upload_bytes += sizeof(params);
}
struct DeviceOutputSlice { VkDeviceSize offset; bool acquire,release; };
enum class CameraRecordPhase {whole,setup,tile,finish};
void record_camera(Context& c,FrameResources& frame,const PrParams& params,uint32_t channel_mask,
                   uint32_t camera_index,uint32_t progressive_batch,size_t output_bytes,
                   const DeviceOutputSlice* device_slice=nullptr,CameraRecordPhase phase=CameraRecordPhase::whole,
                   VkRect2D tile={{0,0},{0,0}},uint32_t sample_begin=0,uint32_t sample_end=0) {
    auto& state=*c.resident_state;
    const auto& info=c.resident_properties;
    const uint32_t instance_count=info.instance_count,width=frame.width,height=frame.height;
    const bool first=phase==CameraRecordPhase::whole||phase==CameraRecordPhase::setup;
    const bool final=phase==CameraRecordPhase::whole||phase==CameraRecordPhase::finish;
    const bool tiled=phase==CameraRecordPhase::tile;
    const bool shared=c.shared_input,progressive_rgb=c.progressive_info.enabled && params.counts[2]!=0;
    const bool msaa_color=c.msaa_info.requested_samples==4 && params.counts[2]!=0;
    const bool center_pass=!msaa_color || (channel_mask&14u)!=0;
    const size_t progressive_status_offset=(output_bytes+3)&~size_t(3);
    if (frame.fence) check(vkResetFences(c.device,1,&frame.fence),"resident reset fence");
    check(vkResetCommandBuffer(frame.commands, 0), "resident reset command");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(frame.commands, &begin), "resident begin frame");
    if (device_slice && device_slice->acquire) device_output_ownership(c,frame.commands,true);
    if (frame.timestamps) {
        vkCmdResetQueryPool(frame.commands,frame.timestamps,0,3);
        vkCmdWriteTimestamp(frame.commands,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,frame.timestamps,0);
    }
    if(!first)work_schedule_dependency(c,frame,frame.commands,tiled);
    if(first){
    if (c.ray_query && !shared) record_ray_update(c,state,frame.commands);
    if(progressive_rgb&&c.dielectric_info.enabled)dielectric_record_begin(c,frame.commands);
    if(progressive_rgb)dielectric_adaptive_before_fragment(c,frame.commands);
    const VkBuffer input_buffers[]{state.transforms.handle,frame.uniform.handle,state.tlas.handle,state.studio.handle};
    std::array<VkBufferMemoryBarrier, 4> inputs{};
    uint32_t input_count=0;
    for (uint32_t i = 0; i < inputs.size(); ++i) {
        if (shared && (i==0 || i==2)) continue; // ownership barrier covers transforms; shared fragment bypasses TLAS
        auto& barrier = inputs[input_count++];
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        barrier.dstAccessMask = (i == 1 || i == 3) ? VK_ACCESS_UNIFORM_READ_BIT : VK_ACCESS_SHADER_READ_BIT;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = input_buffers[i]; barrier.size = VK_WHOLE_SIZE;
    }
    vkCmdPipelineBarrier(frame.commands, VK_PIPELINE_STAGE_HOST_BIT,
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
        0, nullptr, input_count, inputs.data(), 0, nullptr);
    if (camera_index!=UINT32_MAX) {
        const VkDeviceSize base=(VkDeviceSize(info.instance_count)+camera_index)*sizeof(GpuTransform);
        const VkBufferCopy fields[]={
            {base+offsetof(GpuTransform,local),offsetof(PrParams,view),16*sizeof(float)},
            {base+12*sizeof(float),offsetof(PrParams,camera),3*sizeof(float)}
        };
        VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        barrier.srcQueueFamilyIndex=barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer=frame.uniform.handle;
        barrier.size=sizeof(PrParams);
        barrier.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(frame.commands,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0,0,nullptr,1,&barrier,0,nullptr);
        vkCmdCopyBuffer(frame.commands,state.transforms.handle,frame.uniform.handle,2,fields);
        barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_UNIFORM_READ_BIT;
        vkCmdPipelineBarrier(frame.commands,VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT|VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,0,0,nullptr,1,&barrier,0,nullptr);
    }
    } // one exposure input/status initialization
    VkDeviceSize offset=0;
    if (center_pass&&phase!=CameraRecordPhase::finish) {
    std::array<VkClearValue, 6> clear{};
    clear[0].color.float32[3] = 1;
    if (c.studio.environment[3] != 0 && params.counts[2] != 0) {
        const auto mapped=c.display_transform==1 ? neutral_clear(c.studio.environment,params.options[0]) : std::array<double,3>{};
        for (uint32_t k=0; k<3; ++k) {
            double linear=c.display_transform==1 ? std::clamp(mapped[k],0.0,1.0) :
                std::clamp(static_cast<double>(c.studio.environment[k])*params.options[0],0.0,1.0);
            clear[0].color.float32[k]=static_cast<float>(linear<=0.0031308 ? 12.92*linear :
                1.055*std::pow(linear,1.0/2.4)-0.055);
        }
    }
    if(c.progressive_info.shader_compatible) {
        for(uint32_t k=0;k<3;++k)clear[0].color.float32[k]=c.studio.environment[3]!=0&&params.counts[2]?c.studio.environment[k]:0.f;
    }
    clear[1].color.float32[0] = std::numeric_limits<float>::infinity();
    clear[4].depthStencil.depth = 1;
    VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    pass.renderPass = tiled?c.work_schedule_pass:c.render_pass; pass.framebuffer = frame.framebuffer;
    pass.renderArea.extent = {width, height}; pass.clearValueCount = 5; pass.pClearValues = clear.data();
    vkCmdBeginRenderPass(frame.commands, &pass, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(frame.commands, VK_PIPELINE_BIND_POINT_GRAPHICS, c.pipeline);
    VkViewport viewport{0,0,static_cast<float>(width),static_cast<float>(height),0,1};
    VkRect2D scissor=tiled?tile:VkRect2D{{0,0},{width,height}};
    vkCmdSetViewport(frame.commands, 0, 1, &viewport);
    vkCmdSetScissor(frame.commands, 0, 1, &scissor);
    offset = 0;
    vkCmdBindVertexBuffers(frame.commands, 0, 1, &state.vertices.handle, &offset);
    vkCmdBindIndexBuffer(frame.commands, state.indices.handle, 0, VK_INDEX_TYPE_UINT32);
    vkCmdBindDescriptorSets(frame.commands, VK_PIPELINE_BIND_POINT_GRAPHICS, c.pipeline_layout,
                           0, 1, &frame.scene_set, 0, nullptr);
    if (first&&c.environment_info.loaded && params.counts[2] && !msaa_color) {
        vkCmdBindPipeline(frame.commands,VK_PIPELINE_BIND_POINT_GRAPHICS,state.environment->sky_pipeline);
        vkCmdDraw(frame.commands,3,1,0,0);
        vkCmdBindPipeline(frame.commands,VK_PIPELINE_BIND_POINT_GRAPHICS,c.pipeline);
    }
    if(first)for (uint32_t slot = 0; slot < instance_count; ++slot) {
        const auto& mesh = state.meshes[state.instances[slot].mesh_index];
        vkCmdDrawIndexed(frame.commands, mesh.index_count, 1, mesh.first_index,
                         static_cast<int32_t>(mesh.first_vertex), slot);
    }
    if(phase!=CameraRecordPhase::setup&&progressive_rgb&&c.dielectric_state&&c.dielectric_state->camera&&c.dielectric_state->camera->pipeline){
        require(c.dielectric_state->camera&&c.dielectric_state->camera->pipeline,"camera reconstruction pipeline missing");
        vkCmdBindPipeline(frame.commands,VK_PIPELINE_BIND_POINT_GRAPHICS,c.dielectric_state->camera->pipeline);
        if(c.camera_samples_per_submit){
            require(tiled&&sample_begin<sample_end&&sample_end<=c.dielectric_camera_info.camera_samples,
                    "sliced camera draw requires an explicit valid sample range");
            const uint32_t range[]={sample_begin,sample_end};
            const VkPipelineLayout layout=c.dielectric_state->camera->sliced_layout;
            vkCmdBindDescriptorSets(frame.commands,VK_PIPELINE_BIND_POINT_GRAPHICS,layout,0,1,&frame.scene_set,0,nullptr);
            vkCmdPushConstants(frame.commands,layout,VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(range),range);
        }
        vkCmdDraw(frame.commands,3,1,0,0);
    }
    vkCmdEndRenderPass(frame.commands);
    }
    if(!final){
        if(frame.timestamps){vkCmdWriteTimestamp(frame.commands,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,frame.timestamps,1);
            vkCmdWriteTimestamp(frame.commands,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,frame.timestamps,2);}
        check(vkEndCommandBuffer(frame.commands),"resident end work chunk");return;
    }
    if(progressive_rgb&&!c.dielectric_adaptive_pilot_phase)dielectric_guides_barrier(c,frame.commands);
    if (msaa_color) msaa_record(c,frame,params);
    if(progressive_rgb && c.spatial_info.enabled && progressive_batch==0)spatial_record_guide(c,frame,width,height);
    if(progressive_rgb)progressive_record(c,frame,params,progressive_batch,progressive_status_offset);
    if (frame.timestamps)
        vkCmdWriteTimestamp(frame.commands,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,frame.timestamps,1);
    const size_t bytes_per_pixel[]{4,4,4,1};
    const size_t pixels = static_cast<size_t>(width)*height;
    offset = 0;
    for (uint32_t i = 0; i < 4; ++i) {
        if (!(channel_mask & (1u<<i))) continue;
        // All preceding formats are four bytes; VALID (one byte) is last.
        // Thus odd width/height and VALID-only still satisfy copy alignment.
        VkBufferImageCopy copy{};
        copy.bufferOffset = offset+(device_slice ? device_slice->offset : 0);
        copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copy.imageSubresource.layerCount = 1;
        copy.imageExtent = {width,height,1};
        vkCmdCopyImageToBuffer(frame.commands, i==0&&progressive_rgb?c.progressive_state->display.handle:frame.images[i].handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              device_slice ? c.device_output.buffer.handle : frame.readback.handle, 1, &copy);
        offset += pixels*bytes_per_pixel[i];
    }
    if(progressive_rgb&&c.dielectric_info.enabled)dielectric_record_finish(c,frame,progressive_status_offset+4);
    if (device_slice) {
        if (device_slice->release) device_output_ownership(c,frame.commands,false);
    } else {
        VkBufferMemoryBarrier host{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        host.srcQueueFamilyIndex = host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        host.buffer = frame.readback.handle; host.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(frame.commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 0, nullptr, 1, &host, 0, nullptr);
    }
    if (frame.timestamps)
        vkCmdWriteTimestamp(frame.commands,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,frame.timestamps,2);
    check(vkEndCommandBuffer(frame.commands), "resident end frame");
}
struct CameraGpuTiming { uint64_t render{},copy{},total{},samples{}; };
CameraGpuTiming camera_gpu_timing(Context& c,FrameResources& frame,const SubmitTiming& timing,
                                  PrResidentStageTraceRecord* stage=nullptr) {
    CameraGpuTiming result;
    if (frame.timestamps) {
        uint64_t ticks[3]{};
        auto queried_at=stage?HostClock::now():HostClock::time_point{};if(stage)stage->flags|=ST_QUERY_ENTERED;
        const auto query_result=vkGetQueryPoolResults(c.device,frame.timestamps,0,3,sizeof(ticks),ticks,sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT);
        if(stage){stage->query_result=static_cast<int32_t>(query_result);stage->query_ns=elapsed_ns(queried_at);
            if(query_result==VK_SUCCESS){stage->flags|=ST_QUERY_DONE;std::memcpy(stage->ticks,ticks,sizeof(ticks));}}
        check(query_result,"resident timestamp read");
        uint32_t bits=c.profile.timestamp_valid_bits;
        uint64_t mask=bits==64 ? UINT64_MAX : ((1ull<<bits)-1);
        double period=c.profile.timestamp_period_ns;
        // A possible multiple counter wrap cannot be reconstructed honestly.
        // Keep the capture, omit that sample instead of reporting a false time.
        double wrap_ns=std::ldexp(period,static_cast<int>(bits));
        if (static_cast<double>(timing.submit)+timing.wait < wrap_ns) {
            double render_ns=static_cast<double>((ticks[1]-ticks[0])&mask)*period;
            double copy_ns=static_cast<double>((ticks[2]-ticks[1])&mask)*period;
            double total_ns=static_cast<double>((ticks[2]-ticks[0])&mask)*period;
            if (std::isfinite(total_ns) && total_ns < static_cast<double>(UINT64_MAX)) {
                result.render=static_cast<uint64_t>(render_ns); result.copy=static_cast<uint64_t>(copy_ns);
                result.total=static_cast<uint64_t>(total_ns); result.samples=1;
            }
        }
    }
    if(stage&&result.samples){stage->gpu_render_ns=result.render;stage->gpu_copy_ns=result.copy;
        stage->gpu_total_ns=result.total;stage->flags|=ST_GPU_TIME_VALID;}
    return result;
}
struct ScheduledTiming { SubmitTiming host{};CameraGpuTiming gpu{};uint64_t record{}; };
ScheduledTiming record_submit_camera(Context& c,FrameResources& frame,const PrParams& params,uint32_t mask,
    uint32_t camera_index,uint32_t batch,size_t bytes){
    ScheduledTiming result;
    const bool active=c.work_schedule_info.enabled&&params.counts[2]!=0;
    if(c.camera_samples_per_submit&&params.counts[2]!=0)
        require(active&&c.dielectric_guides_state&&c.dielectric_accumulation_info.enabled&&!c.dielectric_adaptive_info.enabled,
                "camera slices require tiled RGB, guides and non-adaptive accumulation");
    StageTraceState* trace=params.counts[2]?c.stage_trace.get():nullptr;
    if(trace)trace->begin(batch,frame.width,frame.height);
    auto run=[&](CameraRecordPhase phase,VkRect2D rect=VkRect2D{{0,0},{0,0}},uint32_t sample_begin=0,uint32_t sample_end=0){
        if(active)c.work_schedule_info.last_phase=phase==CameraRecordPhase::setup?1u:(phase==CameraRecordPhase::tile?2u:3u);
        const bool is_tile=phase==CameraRecordPhase::tile,is_finish=phase==CameraRecordPhase::finish;
        auto* stage=trace?trace->append((is_tile&&c.camera_samples_per_submit)?4u:static_cast<uint32_t>(phase),is_tile?c.work_schedule_info.tiles_completed:UINT32_MAX,
            is_tile?static_cast<uint32_t>(rect.offset.x):0,is_tile?static_cast<uint32_t>(rect.offset.y):0,
            is_finish?0:(is_tile?rect.extent.width:frame.width),is_finish?0:(is_tile?rect.extent.height:frame.height)):nullptr;
        if(stage&&is_tile&&c.camera_samples_per_submit){stage->flags|=ST_SAMPLE_RANGE_VALID;
            stage->reserved=sample_begin;stage->reserved_result=static_cast<int32_t>(sample_end);}
        auto start=HostClock::now();
        try{record_camera(c,frame,params,mask,camera_index,batch,bytes,nullptr,phase,rect,sample_begin,sample_end);}
        catch(...){if(stage)stage->record_ns=elapsed_ns(start);throw;}
        if(stage){stage->record_ns=elapsed_ns(start);stage->flags|=ST_RECORD_DONE;}
        result.record=work_sum(result.record,elapsed_ns(start));
        const uint64_t before=c.telemetry.submissions;
        SubmitTiming submitted{};
        try{submitted=submit_and_wait(c,frame,nullptr,1,nullptr,stage);}
        catch(...){if(active){auto& q=c.work_schedule_info;const auto n=c.telemetry.submissions-before;
            q.submissions_last=work_sum(q.submissions_last,n);q.submissions_total=work_sum(q.submissions_total,n);}throw;}
        if(active){auto& q=c.work_schedule_info;const auto n=c.telemetry.submissions-before;
            q.submissions_last=work_sum(q.submissions_last,n);q.submissions_total=work_sum(q.submissions_total,n);}
        const auto gpu=camera_gpu_timing(c,frame,submitted,stage);
        if(stage)stage->flags|=ST_STAGE_DONE;
        result.host.submit=work_sum(result.host.submit,submitted.submit);result.host.wait=work_sum(result.host.wait,submitted.wait);
        result.gpu.render=work_sum(result.gpu.render,gpu.render);result.gpu.copy=work_sum(result.gpu.copy,gpu.copy);
        result.gpu.total=work_sum(result.gpu.total,gpu.total);result.gpu.samples=work_sum(result.gpu.samples,gpu.samples);
        if(active){auto& q=c.work_schedule_info;q.gpu_max_chunk_ns_last=std::max(q.gpu_max_chunk_ns_last,gpu.total);
            q.gpu_total_ns_last=result.gpu.total;q.timestamp_samples_last=result.gpu.samples;}
    };
    if(!active){run(CameraRecordPhase::whole);if(trace)trace->info.attempt_completed=1;return result;}
    auto& q=c.work_schedule_info;q.valid=0;q.tiles_completed=0;q.submissions_last=0;q.gpu_max_chunk_ns_last=0;
    q.gpu_total_ns_last=q.timestamp_samples_last=0;q.last_failed_tile=UINT64_MAX;q.rgb_attempts=work_sum(q.rgb_attempts,1);
    const uint32_t size=q.tile_size;
    q.tiles_planned=((frame.width+size-1)/size)*((frame.height+size-1)/size);
    run(CameraRecordPhase::setup);
    for(uint32_t y=0;y<frame.height;y+=size)for(uint32_t x=0;x<frame.width;x+=size){
        q.last_failed_tile=q.tiles_completed;
        const VkRect2D rect{{static_cast<int32_t>(x),static_cast<int32_t>(y)},{std::min(size,frame.width-x),std::min(size,frame.height-y)}};
        if(c.camera_samples_per_submit){
            const uint32_t samples=c.dielectric_camera_info.camera_samples;
            for(uint32_t begin=0;begin<samples;begin+=c.camera_samples_per_submit)
                run(CameraRecordPhase::tile,rect,begin,std::min(samples,begin+c.camera_samples_per_submit));
        }else run(CameraRecordPhase::tile,rect);
        ++q.tiles_completed;
    }
    q.last_failed_tile=UINT64_MAX;run(CameraRecordPhase::finish);if(trace)trace->info.attempt_completed=1;return result;
}
void count_camera(Context& c,const PrParams& params,bool msaa_color,bool center_pass) {
    const bool shared=c.shared_input;
    auto& state=*c.resident_state;
    auto& info=c.resident_properties;
    if (c.normal_info.loaded && params.counts[2]) ++c.normal_info.rgb_captures_with_normals;
    if (c.texture_info.loaded && params.counts[2]) ++c.texture_info.rgb_captures_with_textures;
    if (c.environment_info.loaded && params.counts[2]) {
        ++c.environment_info.rgb_captures_with_environment;
        ++c.environment_info.sky_draws;
    }
    if (c.ray_query) {
        if (!shared) {
            if (state.acceleration->built) ++c.ray_info.tlas_updates;
            else ++c.ray_info.tlas_builds;
            state.acceleration->built=true;
        }
        if (params.counts[2]) ++c.ray_info.shadow_captures;
    }
    if (msaa_color) { ++c.msaa_info.color_passes; ++c.msaa_info.resolve_passes; }
    if (center_pass) ++c.msaa_info.center_passes;
    ++c.properties.captures; ++info.captures;
}
