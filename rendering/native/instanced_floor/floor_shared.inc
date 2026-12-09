// The graphics queue reads a device-local instance buffer after the CUDA
// producer signals ready. It returns ownership before CUDA reuses the slot.
struct FloorExport {
    uint64_t memory{}, writable{}, ready{}, allocation_bytes{}, buffer_bytes{};
};
struct FloorSharedTimeout : std::runtime_error { using std::runtime_error::runtime_error; };
struct FloorShared {
    bool enabled{};
    enum class Phase { fresh, releasing, external, acquiring, reading };
    Phase phase = Phase::fresh;
    bool exported{};
#ifdef _WIN32
    static constexpr auto memory_type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    static constexpr auto semaphore_type = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    static constexpr VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkSemaphore writable{}, ready{};
    uint64_t allocation_bytes{};
    std::array<HANDLE,3> handles{};

    void check_support(VkPhysicalDevice gpu) {
        VkPhysicalDeviceExternalBufferInfo bi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
        bi.usage=usage; bi.handleType=memory_type;
        VkExternalBufferProperties bp{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
        vkGetPhysicalDeviceExternalBufferProperties(gpu,&bi,&bp);
        require(bp.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT,
                "the selected Vulkan GPU cannot export the instance buffer");
        VkPhysicalDeviceExternalSemaphoreInfo si{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO};
        si.handleType=semaphore_type;
        VkExternalSemaphoreProperties sp{VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
        vkGetPhysicalDeviceExternalSemaphoreProperties(gpu,&si,&sp);
        require(sp.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT,
                "the selected Vulkan GPU cannot export binary semaphores");
    }
    template<class Owner>
    void allocate(Owner& c, Buffer& buffer, VkDeviceSize bytes) {
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes=memory_type;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.pNext=&ext;
        bi.size=bytes; bi.usage=usage; bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        acquire(buffer.handle,[&](auto h){return vkCreateBuffer(c.device,&bi,nullptr,h);},"create shared instance buffer");
        buffer.bytes=bytes;
        VkMemoryRequirements req{}; vkGetBufferMemoryRequirements(c.device,buffer.handle,&req);
        VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        dedicated.buffer=buffer.handle;
        VkExportMemoryWin32HandleInfoKHR win{VK_STRUCTURE_TYPE_EXPORT_MEMORY_WIN32_HANDLE_INFO_KHR};
        win.dwAccess=GENERIC_ALL; win.pNext=&dedicated;
        VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
        exp.handleTypes=memory_type; exp.pNext=&win;
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; alloc.pNext=&exp;
        alloc.allocationSize=req.size; alloc.memoryTypeIndex=c.memory_type(req.memoryTypeBits,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        acquire(buffer.memory,[&](auto h){return vkAllocateMemory(c.device,&alloc,nullptr,h);},"allocate shared instance memory");
        check(vkBindBufferMemory(c.device,buffer.handle,buffer.memory,0),"bind shared instance memory");
        allocation_bytes=req.size;
    }
    void drop_handles() noexcept {
        for(auto& h:handles) if(h){ CloseHandle(h); h=nullptr; }
    }
    void close(VkDevice device) noexcept {
        drop_handles();
        if(ready) vkDestroySemaphore(device,ready,nullptr);
        if(writable) vkDestroySemaphore(device,writable,nullptr);
        ready={}; writable={};
    }
    template<class Owner>
    void create_exports(Owner& c) {
        auto get_memory=reinterpret_cast<PFN_vkGetMemoryWin32HandleKHR>(vkGetDeviceProcAddr(c.device,"vkGetMemoryWin32HandleKHR"));
        auto get_sem=reinterpret_cast<PFN_vkGetSemaphoreWin32HandleKHR>(vkGetDeviceProcAddr(c.device,"vkGetSemaphoreWin32HandleKHR"));
        require(get_memory&&get_sem,"Win32 external handle functions unavailable");
        VkExportSemaphoreWin32HandleInfoKHR win{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR};
        win.dwAccess=GENERIC_ALL;
        VkExportSemaphoreCreateInfo ext{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        ext.handleTypes=semaphore_type; ext.pNext=&win;
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}; si.pNext=&ext;
        for(auto* target:{&writable,&ready})
            acquire(*target,[&](auto h){return vkCreateSemaphore(c.device,&si,nullptr,h);},"create shared instance semaphore");
        VkMemoryGetWin32HandleInfoKHR mi{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
        mi.memory=c.models.memory; mi.handleType=memory_type;
        check(get_memory(c.device,&mi,&handles[0]),"export shared instance memory");
        VkSemaphoreGetWin32HandleInfoKHR get{VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR}; get.handleType=semaphore_type;
        get.semaphore=writable; check(get_sem(c.device,&get,&handles[1]),"export writable semaphore");
        get.semaphore=ready; check(get_sem(c.device,&get,&handles[2]),"export ready semaphore");
    }
    template<class Owner>
    void submit_transfer(Owner& c,bool take,bool initial=false) {
        if(c.pending){
            auto rc=vkWaitForFences(c.device,1,&c.fence,VK_TRUE,1000000000ull);
            if(rc==VK_TIMEOUT) throw FloorSharedTimeout("shared draw still executing; retain the owner to retry");
            check(rc,"wait for shared draw before ownership transfer");
            c.pending=false;
        }
        check(vkResetCommandBuffer(c.commands,0),"reset ownership command");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(c.commands,&begin),"begin ownership command");
        if(initial) vkCmdFillBuffer(c.commands,c.models.handle,0,VK_WHOLE_SIZE,0);
        VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER}; barrier.buffer=c.models.handle; barrier.size=VK_WHOLE_SIZE;
        barrier.srcQueueFamilyIndex=take?VK_QUEUE_FAMILY_EXTERNAL:c.queue_family;
        barrier.dstQueueFamilyIndex=take?c.queue_family:VK_QUEUE_FAMILY_EXTERNAL;
        barrier.srcAccessMask=take?0:(initial?VK_ACCESS_TRANSFER_WRITE_BIT:VK_ACCESS_SHADER_READ_BIT);
        barrier.dstAccessMask=take?VK_ACCESS_SHADER_READ_BIT:0;
        vkCmdPipelineBarrier(c.commands,take?VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT:
                            (initial?VK_PIPELINE_STAGE_TRANSFER_BIT:VK_PIPELINE_STAGE_VERTEX_SHADER_BIT),
                            take?VK_PIPELINE_STAGE_VERTEX_SHADER_BIT:VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                            0,0,nullptr,1,&barrier,0,nullptr);
        check(vkEndCommandBuffer(c.commands),"end ownership command");
        VkPipelineStageFlags wait=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO}; submit.commandBufferCount=1; submit.pCommandBuffers=&c.commands;
        if(take){submit.waitSemaphoreCount=1; submit.pWaitSemaphores=&ready; submit.pWaitDstStageMask=&wait;}
        else{submit.signalSemaphoreCount=1; submit.pSignalSemaphores=&writable;}
        check(vkResetFences(c.device,1,&c.fence),"reset ownership fence");
        check(vkQueueSubmit(c.queue,1,&submit,c.fence),"submit instance ownership");
        phase=take?Phase::acquiring:Phase::releasing;
    }
    template<class Owner>
    void finish(Owner& c) {
        if(phase!=Phase::acquiring && phase!=Phase::releasing) return;
        auto rc=vkWaitForFences(c.device,1,&c.fence,VK_TRUE,1000000000ull);
        if(rc==VK_TIMEOUT) throw FloorSharedTimeout("shared instance ownership timed out; retain the owner to retry");
        check(rc,"wait for instance ownership");
        phase=phase==Phase::acquiring?Phase::reading:Phase::external;
    }
    template<class Owner>
    void export_once(Owner& c,FloorExport& e) {
        require(enabled && !exported && c.loaded && !c.poisoned,"shared instance export requires a newly uploaded device owner");
        if(phase==Phase::fresh) {
            try { create_exports(c); submit_transfer(c,false,true); }
            catch(...){close(c.device); throw;}
        }
        finish(c);
        require(phase==Phase::external,"invalid initial shared ownership");
        e={reinterpret_cast<uintptr_t>(handles[0]),reinterpret_cast<uintptr_t>(handles[1]),
           reinterpret_cast<uintptr_t>(handles[2]),allocation_bytes,c.models.bytes}; exported=true;
    }
    template<class Owner>
    void begin(Owner& c) {
        require(exported && !c.poisoned && (phase==Phase::external || phase==Phase::acquiring),
                "shared instance publication is unavailable");
        if(phase==Phase::external) submit_transfer(c,true);
        finish(c);
    }
    template<class Owner>
    void end(Owner& c) {
        require(exported && (phase==Phase::acquiring||phase==Phase::reading||phase==Phase::releasing),
                "shared instance publication is not active");
        if(phase==Phase::acquiring) finish(c);
        if(phase==Phase::reading) submit_transfer(c,false);
        finish(c);
    }
#else
    static void unsupported(){throw std::runtime_error("shared CUDA instance buffers require Win32");}
    void check_support(VkPhysicalDevice){unsupported();}
    template<class Owner> void allocate(Owner&,Buffer&,VkDeviceSize){unsupported();}
    template<class Owner> void export_once(Owner&,FloorExport&){unsupported();}
    template<class Owner> void begin(Owner&){unsupported();}
    template<class Owner> void end(Owner&){unsupported();}
    void close(VkDevice) noexcept {}
    void drop_handles() noexcept {}
#endif
};
