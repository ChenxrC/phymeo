void resident_set_environment_footprint(Context& c,uint32_t side,uint32_t levels,uint32_t aniso,const float* rgba,size_t bytes){
    require(c.resident_state&&!c.poisoned&&c.footprint_info.supported,"full footprint context required");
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
