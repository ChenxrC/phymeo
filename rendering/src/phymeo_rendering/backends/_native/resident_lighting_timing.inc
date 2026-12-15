// One pool per opt-in lighting session. Submissions already wait on the
// per-tile fence, so all slots can be reused across tiles and lens samples.
enum class LightStage : uint8_t {
    Scene, Sky, Depth, Surface, Queue, Direct, Glossy, Intersect, Shade, Gather,
    Resolve, Spatial, Temporal, Copy, Fused, Span
};
struct LightingTimer {
    Context& c;
    VkQueryPool pool{};
    static constexpr uint32_t capacity=512;
    LightStage ends[capacity]{};
    uint32_t count{},mode{};
    bool running=false,ready=false;
    const char* invalid=nullptr;
    HostClock::time_point recording{};
    PrLightingTiming timing{};

    explicit LightingTimer(Context& owner):c(owner){}
    void drop(){release(pool,[&](auto h){vkDestroyQueryPool(c.device,h,nullptr);});}
    ~LightingTimer(){drop();}
    LightingTimer(const LightingTimer&)=delete;
    LightingTimer& operator=(const LightingTimer&)=delete;

    void configure(uint32_t value){
        require(value<=2,"invalid lighting timing mode");
        if(!value)drop();
        else if(!pool){
            auto& p=c.profile;
            require(p.timestamp_supported && p.timestamp_valid_bits && p.timestamp_valid_bits<=64 &&
                    p.timestamp_period_ns>0 && std::isfinite(p.timestamp_period_ns),
                    "lighting queue does not support valid GPU timestamps");
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType=VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount=capacity;
            acquire(pool,"lighting timestamp pool",[&](auto* out){
                return vkCreateQueryPool(c.device,&info,nullptr,out);
            });
        }
        mode=value;
        ready=false;
    }
    void start(){
        if(!mode)return;
        running=true;
        invalid=nullptr;
        timing={};
        timing.mode=mode;
        timing.bits=c.profile.timestamp_valid_bits;
        timing.period=c.profile.timestamp_period_ns;
    }
    HostClock::time_point now() const {return running?HostClock::now():HostClock::time_point{};}
    void add(double& field,HostClock::time_point from){
        if(running)field+=double(elapsed_ns(from));
    }
    void finish(HostClock::time_point from){
        add(timing.capture,from);
        ready=running;
        running=false;
    }
    void begin(VkCommandBuffer cmd){
        if(!running)return;
        vkCmdResetQueryPool(cmd,pool,0,mode==1?2u:capacity);
        vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,pool,0);
        count=1;
    }
    void mark(VkCommandBuffer cmd,LightStage stage){
        if(!running || ((mode==1)!=(stage==LightStage::Span)))return;
        require(count<capacity,"lighting timestamp capacity exceeded");
        ends[count]=stage;
        vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,pool,count++);
    }
    void collect(SubmitTiming host){
        if(!running || invalid)return;
        const auto from=HostClock::now();
        require(count>=2,"incomplete lighting timestamp range");
        uint64_t ticks[capacity];
        check(vkGetQueryPoolResults(c.device,pool,0,count,count*sizeof(uint64_t),ticks,
                                    sizeof(uint64_t),VK_QUERY_RESULT_64_BIT),"read lighting timestamps");
        // Do not publish a partial frame or fail rendering when the counter
        // could have wrapped more than once or intervals cannot be ordered.
        const auto bits=timing.bits;
        const double period=timing.period;
        if(double(host.submit)+double(host.wait)>=std::ldexp(period,int(bits))){
            invalid="ambiguous lighting timestamp wrap";
            return;
        }
        const uint64_t mask=bits==64?UINT64_MAX:((uint64_t(1)<<bits)-1);
        const uint64_t total=(ticks[count-1]-ticks[0])&mask;
        uint64_t remaining=total;
        for(uint32_t k=1;k<count;++k){
            const uint64_t delta=(ticks[k]-ticks[k-1])&mask;
            if(delta>remaining){
                invalid="unordered lighting timestamps";
                return;
            }
            remaining-=delta;
            const auto stage=static_cast<uint32_t>(ends[k]);
            timing.ns[stage]+=double(delta)*period;
            ++timing.calls[stage];
        }
        timing.gpu+=double(total)*period;
        timing.submit+=double(host.submit);
        timing.wait+=double(host.wait);
        ++timing.submissions;
        timing.stamps+=count;
        add(timing.query,from);
    }
};
