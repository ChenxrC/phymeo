#pragma once
// Optional adaptive ABI1; independent fixed pilot and frozen production schedule.
struct PrResidentDielectricAdaptiveSettings {
    uint32_t min_batches,max_batches,pilot_batches,exploration_interval;
    float absolute_error,relative_error,luminance_floor,reserved;
};
struct PrResidentDielectricAdaptiveInfo {
    uint32_t adaptive_abi_version,supported,enabled,valid,width,height,last_active_pixels,production_batches;
    uint32_t min_batches,max_batches,pilot_batches,exploration_interval,pilot_ready,record_bytes,flags,reset_calls;
    uint64_t pilot_subcaptures,production_subcaptures,pilot_camera_rays,production_camera_rays;
    uint64_t pilot_nominal_fresnel_paths,production_nominal_fresnel_paths,pilot_paths,production_paths;
    uint64_t pilot_ray_queries,production_ray_queries,pilot_shadow_queries,production_shadow_queries;
    uint64_t pilot_wall_ns,production_wall_ns,stats_readbacks,stats_readback_bytes;
};
static_assert(sizeof(PrResidentDielectricAdaptiveSettings)==32,"adaptive settings ABI");
static_assert(sizeof(PrResidentDielectricAdaptiveInfo)==192,"adaptive info ABI");
PR_API uint32_t pr_resident_dielectric_adaptive_abi_version();
PR_API int pr_resident_set_dielectric_adaptive(void*,const PrResidentDielectricAdaptiveSettings*,const uint32_t*,size_t);
PR_API int pr_resident_dielectric_adaptive_info(void*,PrResidentDielectricAdaptiveInfo*);
PR_API int pr_resident_read_dielectric_sampling(void*,void*,size_t);
