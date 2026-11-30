void dielectric_camera_setup(Context& c,uint32_t samples,uint32_t normals,
                             const uint32_t* vertex,size_t vertex_bytes,
                             const uint32_t* fragment,size_t fragment_bytes) {
    require(c.resident_state&&c.dielectric_info.enabled&&!c.properties.captures&&!c.poisoned,
            "dielectric camera quality requires configured uncaptured session");
    require(c.dielectric_camera_info.supported&&!c.dielectric_camera_info.enabled,
            "dielectric camera quality shader ABI unavailable or already configured");
    require((samples==1||samples==4||samples==16||samples==64)&&normals<=1,
            "camera samples must be 1/4/16/64; smooth normals must be zero/one");
    require(samples*c.dielectric_info.samples_per_pixel<=256,"camera times Fresnel samples exceeds 256 paths/pixel");
    require(!normals||c.dielectric_normal_compatible,"smooth optical normal shader ABI unavailable");
    std::unique_ptr<DielectricCameraState> camera;
    const bool fullscreen=samples>1||fragment_bytes>0;
    if(fullscreen){
        const bool sliced=named_shader_marker(fragment,fragment_bytes,110,"PR_CAMERA_SAMPLE_SLICES_ABI");
        require(sliced==(c.camera_samples_per_submit!=0),"camera slicing shader and requested mode differ");
        require(!sliced||c.camera_samples_per_submit<samples,"camera slice must be shorter than the exposure");
        VkPhysicalDeviceFeatures features{};vkGetPhysicalDeviceFeatures(c.physical,&features);
        require(features.independentBlend,"camera reconstruction requires independent RGB/sensor writes");
        require((named_shader_marker(fragment,fragment_bytes,86,"PR_DIELECTRIC_CANDIDATE_ABI")?1u:0u)==c.dielectric_info.reserved[0],"main/fullscreen dielectric candidate certification ABI mismatch");
        require((named_shader_marker(fragment,fragment_bytes,87,"PR_DIELECTRIC_SHADOW_PRECISION_ABI",4,2)?2u:(named_shader_marker(fragment,fragment_bytes,87,"PR_DIELECTRIC_SHADOW_PRECISION_ABI")?1u:0u))==c.dielectric_shadow_precision_marker,"main/fullscreen whole-shadow precision ABI mismatch");
        require(named_shader_marker(fragment,fragment_bytes,88,"PR_DIELECTRIC_MAIN_PRECISION_ABI")==c.dielectric_main_precision_compatible,"main/fullscreen main precision ABI mismatch");
        require(named_shader_marker(fragment,fragment_bytes,77,"PR_DIELECTRIC_ABI",4,c.dielectric_shader_abi),"main/fullscreen dielectric status layout ABI mismatch");
        require(!c.microfacet_info.supported||named_shader_marker(fragment,fragment_bytes,90,"PR_DIELECTRIC_MICROFACET_ABI",4,2),"fullscreen shader lacks sampling ABI2");
        require(!c.filtering_info.supported||named_shader_marker(fragment,fragment_bytes,89,"PR_TEXTURE_FOOTPRINT_ABI",4,c.filtering_info.filtering_abi_version),"fullscreen shader lacks footprint ABI1");
        auto vs=spirv_interface(vertex,vertex_bytes,0),fs=spirv_interface(fragment,fragment_bytes,4);
        if(c.footprint_info.supported){
            require(named_shader_marker(fragment,fragment_bytes,91,"PR_FOOTPRINT_ABI",4,c.panorama_footprint?2u:1u)&&
                named_shader_marker(fragment,fragment_bytes,92,"PR_ROUGH_DIFFERENTIAL_METHOD",4,c.footprint_info.flags>>24),"fullscreen full-footprint arithmetic/method ABI mismatch");
            require((fs.bindings&((1ull<<20)|(1ull<<21)))==((1ull<<20)|(1ull<<21)),"fullscreen full-footprint environment bindings unavailable");
        }
        require(vs.valid&&vs.main&&vs.bindings==0&&vs.locations==0,"camera fullscreen vertex ABI unavailable");
        require(fs.valid&&fs.main&&fs.locations==0xfull&&
                named_shader_marker(fragment,fragment_bytes,80,"PR_DIELECTRIC_CAMERA_ABI"),"camera fullscreen fragment ABI unavailable");
        require(bool(c.normal_info.shader_compatible)==named_shader_marker(fragment,fragment_bytes,62,"PR_NORMAL_MAPS_ABI"),
                "camera fullscreen normal-map bundle mismatch");
        require(bool(c.dielectric_info.spawn_abi_version)==named_shader_marker(fragment,fragment_bytes,81,"PR_DIELECTRIC_SPAWN_ABI"),
                "camera fullscreen reflection-origin bundle mismatch");
        require(!normals||named_shader_marker(fragment,fragment_bytes,78,"PR_DIELECTRIC_NORMAL_ABI"),
                "camera fullscreen optical-normal ABI unavailable");
        require(bool(c.dielectric_adaptive_info.supported)==named_shader_marker(fragment,fragment_bytes,84,"PR_DIELECTRIC_ADAPTIVE_ABI"),
                "camera fullscreen adaptive bundle mismatch");
        require(c.dielectric_guides_compatible==named_shader_marker(fragment,fragment_bytes,83,"PR_DIELECTRIC_GUIDES_ABI",4,c.dielectric_guides_layout),
                "camera fullscreen guide bundle mismatch");
        camera=std::make_unique<DielectricCameraState>(c);
        VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module.codeSize=vertex_bytes;module.pCode=vertex;
        acquire(camera->vertex,"camera fullscreen vertex",[&](auto* out){return vkCreateShaderModule(c.device,&module,nullptr,out);});
        module.codeSize=fragment_bytes;module.pCode=fragment;
        acquire(camera->fragment,"camera fullscreen fragment",[&](auto* out){return vkCreateShaderModule(c.device,&module,nullptr,out);});
        std::array<VkPipelineShaderStageCreateInfo,2> stages{};
        for(auto& stage:stages){stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;stage.pName="main";}
        stages[0].stage=VK_SHADER_STAGE_VERTEX_BIT;stages[0].module=camera->vertex;
        stages[1].stage=VK_SHADER_STAGE_FRAGMENT_BIT;stages[1].module=camera->fragment;
        VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};assembly.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};viewport.viewportCount=viewport.scissorCount=1;
        VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        raster.polygonMode=VK_POLYGON_MODE_FILL;raster.cullMode=VK_CULL_MODE_NONE;raster.frontFace=VK_FRONT_FACE_COUNTER_CLOCKWISE;raster.lineWidth=1.f;
        VkPipelineMultisampleStateCreateInfo msaa{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};msaa.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth.depthTestEnable=depth.depthWriteEnable=VK_FALSE;depth.depthCompareOp=VK_COMPARE_OP_ALWAYS;
        std::array<VkPipelineColorBlendAttachmentState,4> blends{};blends[0].colorWriteMask=0xf;
        VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};blend.attachmentCount=4;blend.pAttachments=blends.data();
        const VkDynamicState modes[]={VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};dynamic.dynamicStateCount=2;dynamic.pDynamicStates=modes;
        VkGraphicsPipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pipeline.stageCount=2;pipeline.pStages=stages.data();pipeline.pVertexInputState=&input;pipeline.pInputAssemblyState=&assembly;
        pipeline.pViewportState=&viewport;pipeline.pRasterizationState=&raster;pipeline.pMultisampleState=&msaa;
        pipeline.pDepthStencilState=&depth;pipeline.pColorBlendState=&blend;pipeline.pDynamicState=&dynamic;
        pipeline.layout=c.pipeline_layout;pipeline.renderPass=c.render_pass;
        if(sliced){
            VkPushConstantRange range{VK_SHADER_STAGE_FRAGMENT_BIT,0,2*sizeof(uint32_t)};
            VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            layout.setLayoutCount=1;layout.pSetLayouts=&c.descriptor_layout;
            layout.pushConstantRangeCount=1;layout.pPushConstantRanges=&range;
            acquire(camera->sliced_layout,"sliced camera layout",[&](auto* out){
                return vkCreatePipelineLayout(c.device,&layout,nullptr,out);
            });
            pipeline.layout=camera->sliced_layout;
        }
        VkPipeline temporary{};auto result=vkCreateGraphicsPipelines(c.device,VK_NULL_HANDLE,1,&pipeline,nullptr,&temporary);
        if(temporary){camera->pipeline=temporary;++live_resources;}check(result,"dielectric camera fullscreen pipeline");
    } else require(vertex_bytes==0&&fragment_bytes==0,"single camera sample must not upload a fullscreen shader");
    c.dielectric_camera_accumulation_compatible=fullscreen&&named_shader_marker(fragment,fragment_bytes,82,"PR_DIELECTRIC_ACCUMULATION_ABI");
    c.dielectric_guides_fullscreen_compatible=fullscreen&&named_shader_marker(fragment,fragment_bytes,83,"PR_DIELECTRIC_GUIDES_ABI",4,c.dielectric_guides_layout);
    c.dielectric_adaptive_fullscreen_compatible=fullscreen&&named_shader_marker(fragment,fragment_bytes,84,"PR_DIELECTRIC_ADAPTIVE_ABI");
    const uint32_t word=samples|(normals<<8)|(fullscreen?512u:0u)|(c.footprint_info.supported?(c.footprint_info.field_samples<<16):0u);
    void* mapping{};check(vkMapMemory(c.device,c.dielectric_state->records.memory,0,VK_WHOLE_SIZE,0,&mapping),"camera quality map");
    std::memcpy(static_cast<uint8_t*>(mapping)+28,&word,4);vkUnmapMemory(c.device,c.dielectric_state->records.memory);
    c.dielectric_state->camera=std::move(camera);
    auto& info=c.dielectric_camera_info;info.enabled=1;info.camera_samples=samples;
    info.fresnel_samples=c.dielectric_info.samples_per_pixel;info.paths_per_pixel=samples*info.fresnel_samples;
    info.smooth_normals=normals;info.filter_mode=fullscreen?1u:0u;
}
void dielectric_camera_admit(Context& c,uint32_t width,uint32_t height){
    auto& info=c.dielectric_camera_info;
    if(info.camera_samples<=1&&!c.dielectric_accumulation_info.enabled)return;
    const uint64_t pixels=uint64_t(width)*height;
    const uint64_t queries=pixels*info.camera_samples*(1ull+uint64_t(info.fresnel_samples)*(c.dielectric_info.max_events+1ull));
    require(queries<=UINT32_MAX,"camera/Fresnel/events/resolution exceed 32-bit optical counter budget");
    info.maximum_ray_query_bound=queries;
}
