// CPU-only bounded journal; no GPU resources or optical/publication decisions.
constexpr uint32_t ST_RECORD_ENTERED=1u,ST_RECORD_DONE=2u,ST_SUBMIT_ENTERED=4u,ST_SUBMIT_DONE=8u,
    ST_WAIT_ENTERED=16u,ST_WAIT_DONE=32u,ST_QUERY_ENTERED=64u,ST_QUERY_DONE=128u,
    ST_GPU_TIME_VALID=256u,ST_STAGE_DONE=512u,ST_SAMPLE_RANGE_VALID=1024u;
struct StageTraceState {
    static constexpr uint32_t capacity=4098;
    static constexpr int32_t not_called=INT32_MAX;
    PrResidentStageTraceInfo info{1,1,0,0,sizeof(PrResidentStageTraceRecord),0,capacity,0,0,0,0,0};
    std::vector<PrResidentStageTraceRecord> records;
    StageTraceState(){records.reserve(capacity);}
    void begin(uint64_t batch,uint32_t width,uint32_t height) noexcept {
        records.clear();info.attempt_completed=0;info.truncated=0;info.record_count=0;info.reserved=0;
        if(info.attempts!=UINT64_MAX)++info.attempts;else info.truncated=1;
        info.batch_index=batch;info.width=width;info.height=height;
    }
    PrResidentStageTraceRecord* append(uint32_t phase,uint32_t tile,uint32_t x,uint32_t y,uint32_t w,uint32_t h) noexcept {
        if(info.reserved!=UINT32_MAX)++info.reserved;else info.truncated=1;
        PrResidentStageTraceRecord r{};r.phase=phase;r.tile_index=tile;r.x=x;r.y=y;r.width=w;r.height=h;
        r.flags=ST_RECORD_ENTERED;r.submit_result=r.wait_result=r.query_result=not_called;
        if(records.size()==capacity){info.truncated=1;records.back()=r;return &records.back();}
        records.push_back(r);info.record_count=static_cast<uint32_t>(records.size());return &records.back();
    }
};
