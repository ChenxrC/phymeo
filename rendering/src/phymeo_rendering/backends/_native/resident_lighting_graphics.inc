// The compute resolve reads the original four samples of every MRT. A hardware
// resolve would blend surface identity and depth across silhouette edges.
constexpr VkFormat LIGHTING_MRT_FORMAT=VK_FORMAT_R32G32B32A32_SFLOAT;

struct LightingTarget {
    Context& c;
    VkExtent2D extent{};
    std::array<Image,MSAA_MAX_MRT+1> images{}; // sampled MRTs, then private depth
    VkFramebuffer framebuffer{};
    explicit LightingTarget(Context& context):c(context) {}
    ~LightingTarget() {
        release(framebuffer,[&](auto h){vkDestroyFramebuffer(c.device,h,nullptr);});
        for(auto& image:images) {
            release(image.view,[&](auto h){vkDestroyImageView(c.device,h,nullptr);});
            release(image.handle,[&](auto h){vkDestroyImage(c.device,h,nullptr);});
            c.free_memory(image.memory,image.allocation);
        }
    }
};

// Every lens projects into the first lens's guide space before applying
// the same per-instance motion used by the temporal compute pass.
struct LightingReusePush {
    uint32_t width,height,enabled,phase;
    float jitter[4],view[16],intrinsics[4];
};
static_assert(sizeof(LightingReusePush)==112,"lighting reuse push layout");

// Keep binding numbers unique across descriptor sets for the SPIR-V guard.
// The scene set occupies 0..21.
constexpr uint32_t LIGHTING_REUSE_BINDING=22;
struct LightingGraphics {
    Context& c;
    VkExtent2D limit{};
    VkRenderPass pass{};
    VkPipeline visibility{},geometry{},sky{};
    VkFormat depth_format=MSAA_DEPTH;
    uint32_t colors=4;
    VkDescriptorSetLayout reuse_descriptors{};
    VkPipelineLayout reuse_layout{};
    VkDescriptorSet reuse_set{}; // allocated from LightingState's descriptor pool
    VkPipelineLayout layout() const {return reuse_layout?reuse_layout:c.pipeline_layout;}
    std::unique_ptr<LightingTarget> target;
    explicit LightingGraphics(Context& context):c(context) {}
    ~LightingGraphics() {
        target.reset();
        release(visibility,[&](auto h){vkDestroyPipeline(c.device,h,nullptr);});
        release(geometry,[&](auto h){vkDestroyPipeline(c.device,h,nullptr);});
        release(sky,[&](auto h){vkDestroyPipeline(c.device,h,nullptr);});
        release(reuse_layout,[&](auto h){vkDestroyPipelineLayout(c.device,h,nullptr);});
        release(reuse_descriptors,[&](auto h){vkDestroyDescriptorSetLayout(c.device,h,nullptr);});
        release(pass,[&](auto h){vkDestroyRenderPass(c.device,h,nullptr);});
    }
};

void lighting_graphics_init(LightingGraphics& g,const uint32_t* frag,size_t frag_bytes,
                            const uint32_t* sky_frag,size_t sky_frag_bytes,const VkSpecializationInfo& options,bool reuse,
                            bool prepass,bool compact) {
    auto& c=g.c;
    require(!g.pass && c.resident_state && c.msaa_info.requested_samples==4,
            "lighting MRT requires an initialized 4x MSAA scene");
    const auto errors=c.errors.load();
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(c.physical,&props);
    require(!compact || prepass,"compact lighting requires a visibility pass");
    g.colors=compact ? 5u : 4u;
    if(compact) {
        // Identical masks on all color outputs require no independent blend.
        const auto& limits=props.limits;
        const uint32_t buffers=c.normal_info.shader_compatible?9u:8u;
        require(limits.maxColorAttachments>=g.colors && limits.maxFragmentOutputAttachments>=g.colors &&
                limits.maxFragmentCombinedOutputResources>=g.colors+buffers,
                "compact lighting needs five color outputs and resident fragment storage");
    }
    if(reuse && !compact) {
        // Resident opaque set 0 uses eight SSBOs, plus one for normal maps.
        const uint32_t storage=c.normal_info.shader_compatible?11u:10u;
        require(props.limits.maxPerStageDescriptorStorageBuffers>=storage &&
                props.limits.maxDescriptorSetStorageBuffers>=storage &&
                props.limits.maxBoundDescriptorSets>=2 &&
                props.limits.maxPushConstantsSize>=sizeof(LightingReusePush),
                "lighting reuse needs two additional fragment storage buffers and 112 bytes of push constants");
        const VkDescriptorSetLayoutBinding reads[]{
            {LIGHTING_REUSE_BINDING,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
            {LIGHTING_REUSE_BINDING+1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr}};
        VkDescriptorSetLayoutCreateInfo d{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        d.bindingCount=2;d.pBindings=reads;
        acquire(g.reuse_descriptors,"lighting reuse descriptors",[&](auto* out){
            return vkCreateDescriptorSetLayout(c.device,&d,nullptr,out);
        });
        const VkDescriptorSetLayout layouts[]{c.descriptor_layout,g.reuse_descriptors};
        const VkPushConstantRange push{VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(LightingReusePush)};
        VkPipelineLayoutCreateInfo l{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        l.setLayoutCount=2;l.pSetLayouts=layouts;l.pushConstantRangeCount=1;l.pPushConstantRanges=&push;
        acquire(g.reuse_layout,"lighting reuse layout",[&](auto* out){
            return vkCreatePipelineLayout(c.device,&l,nullptr,out);
        });
    }
    // Match make_image's actual color usage. The existing strict 4x setup
    // already checks the device, framebuffer, viewport and D32 depth limits.
    VkImageFormatProperties format{};
    check(vkGetPhysicalDeviceImageFormatProperties(c.physical,LIGHTING_MRT_FORMAT,VK_IMAGE_TYPE_2D,
        VK_IMAGE_TILING_OPTIMAL,VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT,0,&format),"lighting sampled RGBA32F format");
    require(format.sampleCounts&VK_SAMPLE_COUNT_4_BIT,"lighting requires sampled RGBA32F at 4x MSAA");
    g.limit={std::min(c.msaa_info.max_width,format.maxExtent.width),
             std::min(c.msaa_info.max_height,format.maxExtent.height)};

    if(prepass) {
        g.depth_format=VK_FORMAT_D32_SFLOAT_S8_UINT;
        VkImageFormatProperties depth{};
        require(vkGetPhysicalDeviceImageFormatProperties(c.physical,g.depth_format,VK_IMAGE_TYPE_2D,
                    VK_IMAGE_TILING_OPTIMAL,VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,0,&depth)==VK_SUCCESS &&
                (depth.sampleCounts & props.limits.framebufferDepthSampleCounts &
                 props.limits.framebufferStencilSampleCounts & VK_SAMPLE_COUNT_4_BIT),
                "lighting visibility pass requires 4x MSAA D32_SFLOAT_S8_UINT");
        g.limit.width=std::min(g.limit.width,depth.maxExtent.width);
        g.limit.height=std::min(g.limit.height,depth.maxExtent.height);
    }

    std::array<VkAttachmentDescription,MSAA_MAX_MRT+1> attachments{};
    std::array<VkAttachmentReference,MSAA_MAX_MRT> colors{};
    for(uint32_t i=0;i<=g.colors;++i) {
        auto& a=attachments[i];
        const bool is_depth=i==g.colors;
        a.format=is_depth ? g.depth_format : LIGHTING_MRT_FORMAT;
        a.samples=VK_SAMPLE_COUNT_4_BIT;
        a.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR;
        a.storeOp=is_depth ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp=is_depth && prepass ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp=VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;
        a.finalLayout=is_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL :
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        if(!is_depth) colors[i]={i,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    }
    VkAttachmentReference depth{g.colors,VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint=VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount=g.colors; subpass.pColorAttachments=colors.data();
    subpass.pDepthStencilAttachment=&depth;
    // Each tile is consumed before reusing the attachments. Only the resolve's
    // output survives the next render pass, whose initial layout discards all MRTs.
    std::array<VkSubpassDependency,2> deps{};
    deps[0].srcSubpass=VK_SUBPASS_EXTERNAL; deps[0].dstSubpass=0;
    deps[0].srcStageMask=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    deps[0].srcAccessMask=VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[0].dstStageMask=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    deps[0].dstAccessMask=VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[1].srcSubpass=0; deps[1].dstSubpass=VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[1].srcAccessMask=VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps[1].dstStageMask=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    deps[1].dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
    VkRenderPassCreateInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    pass.attachmentCount=g.colors+1; pass.pAttachments=attachments.data();
    pass.subpassCount=1; pass.pSubpasses=&subpass;
    pass.dependencyCount=2; pass.pDependencies=deps.data();
    acquire(g.pass,"lighting MRT render pass",[&](auto* out){return vkCreateRenderPass(c.device,&pass,nullptr,out);});

    auto pipeline=[&](VkPipeline& output,VkShaderModule vertex,const uint32_t* code,size_t bytes,uint32_t kind) {
        struct Fragment {
            Context& c;
            VkShaderModule handle{};
            ~Fragment(){release(handle,[&](auto h){vkDestroyShaderModule(c.device,h,nullptr);});}
        } module{c};
        VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        info.codeSize=bytes; info.pCode=code;
        acquire(module.handle,"lighting MRT shader",[&](auto* out){return vkCreateShaderModule(c.device,&info,nullptr,out);});
        const auto mode=prepass && kind==0 ? MsaaDepthPass::ShadeVisible : MsaaDepthPass::Standard;
        msaa_pipeline(c,output,vertex,module.handle,g.pass,g.layout(),kind,kind==0 ? &options : nullptr,mode,g.colors);
    };
    if(prepass)
        msaa_pipeline(c,g.visibility,c.vertex_shader,VK_NULL_HANDLE,g.pass,g.layout(),0,nullptr,
                      MsaaDepthPass::Visibility,g.colors);
    pipeline(g.geometry,c.vertex_shader,frag,frag_bytes,0);
    if(c.environment_info.loaded)
        pipeline(g.sky,c.resident_state->environment->sky_vertex,sky_frag,sky_frag_bytes,1);
    require(c.errors.load()==errors,"Vulkan validation failed creating lighting MRT pipelines");
}

void lighting_graphics_prepare(LightingGraphics& g,uint32_t width,uint32_t height) {
    if(g.target && g.target->extent.width==width && g.target->extent.height==height) return;
    require(width && height && width<=g.limit.width && height<=g.limit.height,
            "lighting MRT target exceeds supported extent");
    auto& c=g.c;
    const auto errors=c.errors.load();
    auto target=std::make_unique<LightingTarget>(c);
    target->extent={width,height};
    std::array<VkImageView,MSAA_MAX_MRT+1> views{};
    for(uint32_t i=0;i<g.colors;++i) {
        c.make_image(target->images[i],width,height,LIGHTING_MRT_FORMAT,false,
                     VK_SAMPLE_COUNT_4_BIT,VK_IMAGE_USAGE_SAMPLED_BIT);
        views[i]=target->images[i].view;
    }
    c.make_image(target->images[g.colors],width,height,g.depth_format,true,VK_SAMPLE_COUNT_4_BIT);
    views[g.colors]=target->images[g.colors].view;
    VkFramebufferCreateInfo framebuffer{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    framebuffer.renderPass=g.pass; framebuffer.attachmentCount=g.colors+1; framebuffer.pAttachments=views.data();
    framebuffer.width=width; framebuffer.height=height; framebuffer.layers=1;
    acquire(target->framebuffer,"lighting MRT framebuffer",[&](auto* out){
        return vkCreateFramebuffer(c.device,&framebuffer,nullptr,out);
    });
    require(c.errors.load()==errors,"Vulkan validation failed creating lighting MRT attachments");
    g.target=std::move(target);
}

VkImageView lighting_view(const LightingGraphics& g,uint32_t i) {
    require(g.target && i<g.colors,"invalid lighting MRT view");
    return g.target->images[i].view;
}

void lighting_graphics_record(LightingGraphics& g,FrameResources& frame,const PrParams& params,VkRect2D area,
                              const LightingReusePush& reuse,LightingTimer& timer) {
    auto& c=g.c;
    require(g.target && (!c.environment_info.loaded || g.sky),"lighting MRT or sky not prepared");
    const auto extent=g.target->extent;
    require(params.clipping[0]==extent.width && params.clipping[1]==extent.height &&
            area.extent.width && area.extent.height && area.offset.x>=0 && area.offset.y>=0 &&
            static_cast<uint64_t>(area.offset.x)+area.extent.width<=extent.width &&
            static_cast<uint64_t>(area.offset.y)+area.extent.height<=extent.height,
            "lighting MRT projection or tile outside target");
    std::array<VkClearValue,MSAA_MAX_MRT+1> clear{};
    // Scene-linear radiance, no display transform or exposure. Background ID is zero.
    std::copy_n(c.studio.environment,3,clear[0].color.float32);
    clear[g.colors].depthStencil={1.f,0};
    VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    pass.renderPass=g.pass; pass.framebuffer=g.target->framebuffer;
    pass.renderArea=area; pass.clearValueCount=g.colors+1; pass.pClearValues=clear.data();
    const auto cmd=frame.commands;
    vkCmdBeginRenderPass(cmd,&pass,VK_SUBPASS_CONTENTS_INLINE);
    VkViewport viewport{0,0,static_cast<float>(extent.width),static_cast<float>(extent.height),0,1};
    vkCmdSetViewport(cmd,0,1,&viewport); vkCmdSetScissor(cmd,0,1,&area);
    const VkDescriptorSet sets[]{frame.scene_set,g.reuse_set};
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g.layout(),0,g.reuse_set?2u:1u,sets,0,nullptr);
    if(g.reuse_set)
        vkCmdPushConstants(cmd,g.layout(),VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(reuse),&reuse);
    if(c.environment_info.loaded) {
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g.sky);
        vkCmdDraw(cmd,3,1,0,0);
    }
    timer.mark(cmd,LightStage::Sky);
    const auto& scene=*c.resident_state;
    VkDeviceSize offset=0;
    vkCmdBindVertexBuffers(cmd,0,1,&scene.vertices.handle,&offset);
    vkCmdBindIndexBuffer(cmd,scene.indices.handle,0,VK_INDEX_TYPE_UINT32);
    auto draw=[&](VkPipeline pipeline) {
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline);
        for(uint32_t slot=0;slot<scene.instances.size();++slot) {
            const auto& mesh=scene.meshes[scene.instances[slot].mesh_index];
            vkCmdDrawIndexed(cmd,mesh.index_count,1,mesh.first_index,static_cast<int32_t>(mesh.first_vertex),slot);
        }
    };
    // Fixed-function depth/stencil operations are raster-ordered within
    // this subpass. Both draws use the same vertex program and sample grid.
    if(g.visibility){
        draw(g.visibility);
        timer.mark(cmd,LightStage::Depth);
    }
    draw(g.geometry);
    vkCmdEndRenderPass(cmd);
}
