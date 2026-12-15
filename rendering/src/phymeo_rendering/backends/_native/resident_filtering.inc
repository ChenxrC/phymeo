// Included after resident_textures.inc / resident_normal.inc. No decoder or
// generation is hidden here: every logical level and periodic guard is owned
// by the caller's FP32 atlas, validated before immutable resource publication.
void resident_set_filtered_maps(Context& c,const PrResidentFilteredMapConfig& config,
    const PrResidentFilteredTexture* textures,const PrResidentFilteredMip* mips,
    const float* rgba,size_t bytes,const PrResidentUV* uv,uint32_t uv_count,
    const uint32_t* slots,uint32_t instance_count) {
    require(c.resident&&c.resident_state&&!c.poisoned,"filtered maps require live resident geometry");
    require(c.filtering_info.supported,"resident shader lacks footprint-filtering ABI1");
    require(config.abi_version==c.filtering_info.filtering_abi_version&&config.kind<=1&&
        (config.abi_version==1?config.reserved==0:(config.reserved==4||config.reserved==16||config.reserved==64)),
        "filtered map ABI/config unsupported");
    require(config.max_anisotropy==1||config.max_anisotropy==2||config.max_anisotropy==4||
            config.max_anisotropy==8||config.max_anisotropy==16,"filtered anisotropy must be 1/2/4/8/16");
    require(config.abi_version<2||c.filtering_field_samples==0||c.filtering_field_samples==config.reserved,"color/normal field quadrature budgets must match");
    auto& state=*c.resident_state;
    const bool normals=config.kind==1;
    require(config.abi_version<2||!c.filtering_info.enabled||c.filtering_info.max_anisotropy==config.max_anisotropy,"color/normal anisotropy budgets must match");
    require(!c.footprint_info.supported||c.footprint_info.field_samples==0||c.footprint_info.max_anisotropy==config.max_anisotropy,"filtered map anisotropy differs from full footprint options");
    require(!normals||c.normal_info.shader_compatible,"filtered normals need normal-map shader ABI");
    require(c.properties.captures==0&&!(normals?c.normal_info.loaded:c.texture_info.loaded),
            "filtered maps are immutable after upload or capture");
    require(config.texture_count>0&&config.texture_count<=64&&textures&&mips,
            "filtered texture count exceeds capacity");
    require(config.mip_count>0&&config.mip_count<=12*config.texture_count,"filtered mip table exceeds capacity");
    require(instance_count==state.instances.size()&&slots&&uv_count==c.resident_properties.vertex_count&&uv,
            "filtered maps require complete instance/UV tables");
    uint32_t cursor=0,width=0,height=0,bound=0;
    for(uint32_t i=0;i<config.texture_count;++i) {
        const auto& t=textures[i];
        require(t.width>0&&t.height>0&&t.width<=2048&&t.height<=2048&&t.first_mip==cursor,
                "filtered source size/range invalid; no resizing");
        uint32_t w=t.width,h=t.height,count=0,y=0,right=t.width+2,layer_width=right;
        for(;;) {
            require(cursor<config.mip_count,"filtered mip chain is incomplete");
            const auto& m=mips[cursor++];
            uint32_t x=count==0?1:right+1,inner_y=count==0?1:y+1;
            require(m.x==x&&m.y==inner_y&&m.width==w&&m.height==h,
                    "filtered mip rectangle/NPOT chain/periodic guard layout mismatch");
            if(count!=0){y+=h+2;layer_width=std::max(layer_width,right+w+2);}
            ++count;
            if(w==1&&h==1)break;
            w=std::max(1u,w/2);h=std::max(1u,h/2);
        }
        require((config.abi_version>=2?(t.mip_count&65535u):t.mip_count)==count&&
                (config.abi_version==1||(normals?(t.mip_count>>16)==0u:(t.mip_count>>16)<=1u)),"filtered source mip count mismatch");
        width=std::max(width,layer_width);height=std::max(height,std::max(t.height+2,y));
    }
    require(cursor==config.mip_count&&width==config.array_width&&height==config.array_height,
            "filtered atlas dimensions or unused mip records mismatch");
    VkPhysicalDeviceProperties device_properties{};vkGetPhysicalDeviceProperties(c.physical,&device_properties);
    require(width<=device_properties.limits.maxImageDimension2D&&height<=device_properties.limits.maxImageDimension2D&&
            config.texture_count<=device_properties.limits.maxImageArrayLayers,"filtered atlas exceeds device image limits");
    const uint64_t expected=16ull*width*height*config.texture_count;
    // Opaque scenes may bind multiple full-size PBR maps and their mips.
    const uint64_t atlas_limit = c.dielectric_info.shader_compatible ? 128ull : 256ull;
    require(rgba&&expected==bytes&&bytes<=atlas_limit*1024*1024,"filtered FP32 atlas byte range/capacity mismatch");
    for(size_t i=0;i<bytes/sizeof(float);++i) {
        const float value=rgba[i];
        require(std::isfinite(value)&&value<=1.f&&(normals&&i%4!=3?value>=-1.f:value>=0.f),
                "filtered atlas contains invalid semantic FP32 data");
    }
    // Validate periodic guards as data, not only rectangle allocation. A bad
    // client upload cannot silently turn repeat into cross-level bleed.
    for(uint32_t layer=0;layer<config.texture_count;++layer){const auto& t=textures[layer];
        for(uint32_t level=0;level<(t.mip_count&65535u);++level){const auto& m=mips[t.first_mip+level];
            for(uint32_t y=0;y<m.height+2;++y)for(uint32_t x=0;x<m.width+2;++x){
                if(x!=0&&x!=m.width+1&&y!=0&&y!=m.height+1)continue;
                const size_t dst=((size_t(layer)*height+m.y+y-1)*width+m.x+x-1)*4;
                const size_t src=((size_t(layer)*height+m.y+(y+m.height-1)%m.height)*width+m.x+(x+m.width-1)%m.width)*4;
                require(std::memcmp(rgba+dst,rgba+src,16)==0,"filtered periodic guard does not match wrapped interior");
            }
        }
    }
    for(uint32_t i=0;i<uv_count;++i)require(std::isfinite(uv[i].u)&&std::isfinite(uv[i].v),"filtered UV must be finite");
    for(uint32_t i=0;i<instance_count;++i){require(slots[i]==UINT32_MAX||slots[i]<config.texture_count,"filtered slot out of range");if(slots[i]!=UINT32_MAX)++bound;}
    require(bound>0,"filtered atlas has no bound instance");
    VkFormatProperties format{};vkGetPhysicalDeviceFormatProperties(c.physical,VK_FORMAT_R32G32B32A32_SFLOAT,&format);
    require((format.optimalTilingFeatures&(VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT|VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT))==
            (VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT|VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT),
            "device lacks linear-sampled RGBA32F atlas; no lower precision fallback");
    // Retain the original four-word header, instance slots, source dimensions
    // and UV offset contract. Extra tables are before UV, addressed explicitly.
    const uint64_t rect_base=4ull+instance_count+4ull*config.texture_count;
    const uint64_t uv_offset=rect_base+4ull*config.mip_count+2;
    const uint64_t word_count=uv_offset+2ull*uv_count;
    require(word_count*4<=c.storage_buffer_limit&&uv_offset<=UINT32_MAX,"filtered metadata exceeds device capacity");
    std::vector<uint32_t> words(static_cast<size_t>(word_count));
    words[0]=config.texture_count;words[1]=instance_count;words[2]=uv_count;words[3]=static_cast<uint32_t>(uv_offset);
    for(uint32_t i=0;i<instance_count;++i)words[4+i]=slots[i];
    for(uint32_t i=0;i<config.texture_count;++i){
        const auto& t=textures[i];const size_t d=4+instance_count+2*i,p=4+instance_count+2*config.texture_count+2*i;
        words[d]=t.width;words[d+1]=t.height;words[p]=t.first_mip;words[p+1]=t.mip_count;
    }
    for(uint32_t i=0;i<config.mip_count;++i)std::memcpy(words.data()+rect_base+4*i,&mips[i],16);
    words[uv_offset-2]=config.max_anisotropy;words[uv_offset-1]=config.abi_version>=2?config.reserved:config.mip_count;
    for(uint32_t i=0;i<uv_count;++i)std::memcpy(words.data()+uv_offset+2*i,&uv[i],8);
    std::vector<uint8_t> pixels(bytes);std::memcpy(pixels.data(),rgba,bytes);
    const auto errors=c.errors.load();
    try {
        auto uploaded=upload_texture_resource(c,width,height,config.texture_count,pixels,words,VK_FORMAT_R32G32B32A32_SFLOAT);
        require(c.errors.load()==errors,"Vulkan validation failed during filtered map upload");
        if(normals)state.normal_maps=std::move(uploaded);else state.textures=std::move(uploaded);
    }catch(...){c.poisoned=true;throw;}
    if(config.abi_version>=2)c.filtering_field_samples=config.reserved;
    auto& out=c.filtering_info;out.enabled=1;out.max_anisotropy=config.max_anisotropy;out.mip_records+=config.mip_count;
    out.metadata_bytes+=words.size()*4;++out.upload_calls;
    if(normals){out.normal_loaded=1;out.normal_bytes=bytes;}else{out.color_loaded=1;out.color_bytes=bytes;}
    if(normals){auto& i=c.normal_info;i.loaded=1;i.texture_count=config.texture_count;i.array_width=width;i.array_height=height;i.array_layers=config.texture_count;i.uv_count=uv_count;i.bound_instances=bound;i.format=VK_FORMAT_R32G32B32A32_SFLOAT;i.padded_rgba_bytes=bytes;i.image_upload_bytes+=bytes;i.metadata_upload_bytes+=words.size()*4;++i.upload_calls;}
    else{auto& i=c.texture_info;i.loaded=1;i.texture_count=config.texture_count;i.array_width=width;i.array_height=height;i.array_layers=config.texture_count;i.uv_count=uv_count;i.bound_instances=bound;i.format=VK_FORMAT_R32G32B32A32_SFLOAT;i.padded_rgba_bytes=bytes;i.image_upload_bytes+=bytes;i.metadata_upload_bytes+=words.size()*4;++i.upload_calls;}
}
