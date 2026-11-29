#pragma once
#include <cstddef>
#include <cstdint>
// Included by renderer.h after PR_API. Optional ABI; legacy ABI remains intact.
struct PrResidentDielectricGuidesRecord {
    float albedo_coverage[4], normal_distance[4], outcomes[4];
};
struct PrResidentDielectricGuidesRecord64 {float albedo_coverage[4],normal_distance[4],outcomes[4],rough_events[4];};
static_assert(sizeof(PrResidentDielectricGuidesRecord64)==64,"GGX guides record ABI2");
struct PrResidentDielectricGuidesInfo {
    uint32_t guides_abi_version, supported, enabled, valid;
    uint32_t width, height, record_bytes, flags;
    uint64_t batches, camera_samples, fresnel_samples, rgb_captures;
};
static_assert(sizeof(PrResidentDielectricGuidesRecord)==48,"dielectric guide record ABI");
static_assert(sizeof(PrResidentDielectricGuidesInfo)==64,"dielectric guide info ABI");
static_assert(offsetof(PrResidentDielectricGuidesInfo,batches)==32,"dielectric guide alignment");
PR_API uint32_t pr_resident_dielectric_guides_abi_version();
PR_API int pr_resident_set_dielectric_guides(void* context,uint32_t enabled);
PR_API int pr_resident_dielectric_guides_info(void* context,PrResidentDielectricGuidesInfo* output);
// accumulated=0 reads raw matching RGB batch, =1 the matching RGB mean.
// Tightly packed info.record_bytes pixels:48 legacy/64 GGX, row-major top-left.
PR_API int pr_resident_read_dielectric_guides(void* context,uint32_t accumulated,void* output,size_t bytes);
