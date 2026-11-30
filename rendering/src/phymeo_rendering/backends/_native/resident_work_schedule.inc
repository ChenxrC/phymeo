// Scheduling changes no shaders, random streams or per-exposure recovery budgets.
// LOAD render pass is compatible with the original: dependencies/subpass/formats
// are identical; only attachment initial layout/load operation differ (Vulkan
// Render Pass Compatibility). Full renderArea preserves every sensor attachment.
void work_schedule_setup(Context& c,uint32_t size){
    require(c.resident_state&&!c.poisoned&&!c.properties.captures,"work schedule requires uncaptured resident scene");
    require(size==0||size==16||size==32||size==64||size==128||size==256,"work tile size must be 0/16/32/64/128/256");
    require(c.microfacet_info.supported&&c.linear_output&&c.ray_query&&!c.shared_input&&
        c.progressive_info.enabled&&!c.spatial_info.enabled&&!c.indirect_info.enabled&&
        c.msaa_info.requested_samples==1&&!c.dielectric_adaptive_info.enabled,
        "work schedule requires independent GGX linear MSAA1 direct transport");
    require(!size||(c.dielectric_state&&c.dielectric_state->camera&&c.dielectric_state->camera->pipeline),
        "work tiles require existing unique fullscreen camera; sampling cannot be changed");
    require(!c.work_schedule_info.enabled,"work schedule already configured");
    if(size&&!c.work_schedule_pass){
        std::array<VkAttachmentDescription,5> a{};std::array<VkAttachmentReference,4> color{};
        for(uint32_t i=0;i<5;++i){a[i].format=c.attachment_format(i);a[i].samples=VK_SAMPLE_COUNT_1_BIT;
            a[i].loadOp=VK_ATTACHMENT_LOAD_OP_LOAD;a[i].storeOp=VK_ATTACHMENT_STORE_OP_STORE;
            a[i].stencilLoadOp=VK_ATTACHMENT_LOAD_OP_DONT_CARE;a[i].stencilStoreOp=VK_ATTACHMENT_STORE_OP_DONT_CARE;
            a[i].initialLayout=i==4?VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            a[i].finalLayout=i==4?VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            if(i<4)color[i]={i,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};}
        VkAttachmentReference depth{4,VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};sub.pipelineBindPoint=VK_PIPELINE_BIND_POINT_GRAPHICS;sub.colorAttachmentCount=4;
        sub.pColorAttachments=color.data();sub.pDepthStencilAttachment=&depth;
        std::array<VkSubpassDependency,2> d{};
        d[0].srcSubpass=VK_SUBPASS_EXTERNAL;d[0].dstSubpass=0;d[0].srcStageMask=VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        d[0].dstStageMask=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT|VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        d[0].dstAccessMask=VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT|VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        d[1].srcSubpass=0;d[1].dstSubpass=VK_SUBPASS_EXTERNAL;d[1].srcStageMask=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        d[1].dstStageMask=VK_PIPELINE_STAGE_TRANSFER_BIT;d[1].srcAccessMask=VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;d[1].dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
        VkRenderPassCreateInfo p{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};p.attachmentCount=5;p.pAttachments=a.data();
        p.subpassCount=1;p.pSubpasses=&sub;p.dependencyCount=2;p.pDependencies=d.data();
        acquire(c.work_schedule_pass,"work schedule load render pass",[&](auto* out){return vkCreateRenderPass(c.device,&p,nullptr,out);});
    }
    auto& q=c.work_schedule_info;q.supported=1;q.enabled=size!=0;q.tile_size=size;q.last_failed_tile=UINT64_MAX;
}
void work_schedule_dependency(Context& c,FrameResources& f,VkCommandBuffer cmd,bool tile){
    // Fence completion alone is not a device memory dependency. Global status
    // atomics, guide mean reads and all attachment writes remain one exposure.
    VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    m.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;m.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,1,&m,0,nullptr,0,nullptr);
    if(tile){
        std::array<VkImageMemoryBarrier,4> images{};
        for(uint32_t i=0;i<4;++i){auto& b=images[i];b.sType=VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT|VK_ACCESS_MEMORY_READ_BIT;
            b.dstAccessMask=VK_ACCESS_COLOR_ATTACHMENT_READ_BIT|VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            b.oldLayout=VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;b.newLayout=VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            b.srcQueueFamilyIndex=b.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;b.image=f.images[i].handle;
            b.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};}
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            0,0,nullptr,0,nullptr,4,images.data());
    }
}
uint64_t work_sum(uint64_t a,uint64_t b){require(a<=UINT64_MAX-b,"work scheduling counter overflow");return a+b;}
