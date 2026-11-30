void resident_set_environment_footprint(Context& c,uint32_t side,uint32_t levels,uint32_t aniso,const float* rgba,size_t bytes){
    require(c.resident_state&&!c.poisoned&&c.footprint_info.supported&&!c.panorama_footprint,"cube footprint context required; source panorama is a different ABI");
    auto& info=c.pixel_environment_info;
    require(c.properties.captures==0&&!info.loaded,"pixel environment is immutable after upload or capture");
    require(c.environment_info.supported&&c.environment_info.loaded,"public material environment must precede pixel cube");
    require(side==c.environment_info.side&&levels==c.environment_info.mip_levels,"pixel/material environment extent mismatch");
    require(aniso==1||aniso==2||aniso==4||aniso==8||aniso==16,"pixel environment anisotropy invalid");
    uint64_t expected=0;for(uint32_t d=side;d;d>>=1)expected+=uint64_t(d)*d*6*16;
    require(rgba&&expected==bytes&&bytes<=128ull*1024*1024,"pixel environment byte capacity mismatch");
    for(size_t i=0;i<bytes/4;++i)require(std::isfinite(rgba[i])&&(i%4==3?rgba[i]==1.f:rgba[i]>=0.f&&rgba[i]<=100.f),"pixel environment requires finite RGB[0,100], alpha1");
    require(!c.footprint_info.field_samples||c.footprint_info.max_anisotropy==aniso,"pixel environment anisotropy differs from full footprint options");
    PrResidentEnvironment config{};config.side=side;config.mip_levels=levels;
    const auto errors=c.errors.load();
    try{
        auto resource=upload_environment_resource(c,config,rgba,bytes,VK_FORMAT_R32G32B32A32_SFLOAT,true,nullptr,false,aniso);
        require(c.errors.load()==errors,"Vulkan validation failed during pixel environment upload");
        c.resident_state->pixel_environment=std::move(resource);
    }catch(...){c.poisoned=true;throw;}
    info.supported=1;info.loaded=1;info.side=side;info.mip_levels=levels;info.max_anisotropy=aniso;
    info.format=VK_FORMAT_R32G32B32A32_SFLOAT;info.flags=1;info.rgba_bytes=bytes;info.image_upload_bytes+=bytes;++info.upload_calls;
}

void resident_set_panorama(Context& c,uint32_t width,uint32_t height,uint32_t levels,uint32_t aniso,float yaw,const float* rgba,size_t bytes){
    require(c.resident_state&&!c.poisoned&&c.panorama_footprint&&c.panorama_info.supported,"source panorama context required");
    auto& info=c.panorama_info;
    require(c.properties.captures==0&&!info.loaded,"source panorama is immutable after upload or capture");
    require(c.environment_info.loaded,"original material environment must precede source panorama");
    VkPhysicalDeviceProperties device_properties{};vkGetPhysicalDeviceProperties(c.physical,&device_properties);
    require(height>=2&&height<=1024&&width==2*height&&width<=device_properties.limits.maxImageDimension2D,"source panorama requires supported original 2:1 extent");
    uint32_t expected_levels=0;for(uint32_t d=width;d;d>>=1)++expected_levels;
    require(levels==expected_levels,"source panorama needs complete floor-div2 mip chain");
    require((aniso==1||aniso==2||aniso==4||aniso==8||aniso==16)&&(!c.footprint_info.field_samples||c.footprint_info.max_anisotropy==aniso),"source panorama anisotropy mismatch");
    require(std::isfinite(yaw)&&yaw>=0.f&&yaw<360.f,"source panorama yaw must be finite canonical degrees");
    uint64_t expected=0;for(uint32_t l=0;l<levels;++l)expected+=uint64_t(std::max(1u,width>>l))*std::max(1u,height>>l)*16u;
    require(rgba&&bytes==expected&&bytes<=128ull*1024*1024,"source panorama bytes/capacity mismatch");
    for(size_t i=0;i<bytes/4;++i)require(std::isfinite(rgba[i])&&(i%4==3?rgba[i]==1.f:rgba[i]>=0.f&&rgba[i]<=100.f),"source panorama requires linear finite RGB[0,100], alpha1");
    PrResidentPanoramaUniform config{};config.width=width;config.height=height;config.mip_levels=levels;config.max_anisotropy=aniso;
    config.yaw_radians=static_cast<float>(double(yaw)*(3.14159265358979323846/180.));config.enabled=1.f;
    PrResidentEnvironment unused{};const auto errors=c.errors.load();
    try{
        auto resource=upload_environment_resource(c,unused,rgba,bytes,VK_FORMAT_R32G32B32A32_SFLOAT,true,nullptr,false,aniso,&config);
        require(c.errors.load()==errors,"Vulkan validation failed during source panorama upload");c.resident_state->pixel_environment=std::move(resource);
    }catch(...){c.poisoned=true;throw;}
    info.loaded=1;info.width=width;info.height=height;info.mip_levels=levels;info.format=VK_FORMAT_R32G32B32A32_SFLOAT;
    info.max_anisotropy=aniso;info.yaw_degrees=yaw;info.wrap_u=VK_SAMPLER_ADDRESS_MODE_REPEAT;info.wrap_v=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;info.flags=1;
    info.rgba_bytes=bytes;info.image_upload_bytes+=bytes;++info.upload_calls;
}
