#pragma once
#include <cstdint>
// Diagnostic-only CPU receipts. No GPU command, status or optical ABI changes.
struct PrResidentStageTraceInfo {
    // reserved counts attempted stage records; storage retains prefix + latest on truncation.
    uint32_t abi_version,enabled,attempt_completed,truncated,record_bytes,record_count,max_records,reserved;
    uint64_t attempts,batch_index,width,height;
};
struct PrResidentStageTraceRecord {
    // phase4 is a camera-sample submission, never an extra spatial tile.
    // With flags&1024, reserved/reserved_result carry sample_begin/sample_end.
    uint32_t phase,tile_index,x,y,width,height,flags,reserved;
    int32_t submit_result,wait_result,query_result,reserved_result;
    uint64_t record_ns,submit_ns,wait_ns,query_ns;
    uint64_t ticks[3];
    uint64_t gpu_render_ns,gpu_copy_ns,gpu_total_ns;
};
static_assert(sizeof(PrResidentStageTraceInfo)==64,"stage trace info ABI");
static_assert(sizeof(PrResidentStageTraceRecord)==128,"stage trace record ABI");
