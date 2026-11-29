// Optional full-footprint ABI. Old status layouts and opaque API are unchanged.
struct PrResidentFootprintInfo {
    uint32_t abi_version,supported,enabled,valid,status_layout_abi,field_samples,max_anisotropy,flags;
    uint64_t rough_interfaces,rough_latent_evaluations,rough_fallbacks;
    uint64_t field_k4,field_k16,field_k64,field_full_period;
    uint64_t environment_calls,environment_taps,environment_fallbacks,max_environment_lod_bits,rough_jvp_evaluations;
};
struct PrResidentEnvironmentFootprintInfo {
    uint32_t abi_version,supported,loaded,side,mip_levels,format,flags,max_anisotropy;
    uint64_t rgba_bytes,image_upload_bytes,upload_calls,reserved;
};

static_assert(sizeof(PrResidentFootprintInfo)==128,"footprint info ABI size");
static_assert(sizeof(PrResidentEnvironmentFootprintInfo)==64,"pixel environment ABI size");
