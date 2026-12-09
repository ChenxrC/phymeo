// One render owner and one graphics/present queue. The color attachment is
// resolved once, then blitted to the window image without a host pixel copy.
struct FloorPresenter {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkSurfaceKHR surface{};
    void* window{};
    VkSwapchainKHR swapchain{};
    VkSemaphore acquired{};
    std::vector<VkSemaphore> ready;  // one per image, reused only after reacquisition
    std::vector<VkImage> images;
    VkExtent2D extent{};
    uint32_t index{};
    bool resized{};
    uint64_t frames{};
    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

    void configure_instance(VkInstanceCreateInfo& create, void* handle) {
        if (!handle) return;
#ifdef _WIN32
        static const char* extensions[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME};
        create.enabledExtensionCount = 2;
        create.ppEnabledExtensionNames = extensions;
#else
        throw std::runtime_error("native window presentation requires Win32");
#endif
    }
    void create_surface(VkInstance owner, VkPhysicalDevice gpu, void* handle) {
        if (!handle) return;
        instance = owner;
        physical = gpu;
        window = handle;
#ifdef _WIN32
        VkWin32SurfaceCreateInfoKHR info{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
        info.hwnd = static_cast<HWND>(handle);
        info.hinstance = reinterpret_cast<HINSTANCE>(GetWindowLongPtrW(info.hwnd, GWLP_HINSTANCE));
        check(vkCreateWin32SurfaceKHR(instance, &info, nullptr, &surface), "create Vulkan viewport surface");
#endif
    }
    bool queue_supported(uint32_t family) const {
        if (!surface) return true;
        VkBool32 supported{};
        check(vkGetPhysicalDeviceSurfaceSupportKHR(physical, family, surface, &supported), "query present queue");
        return supported;
    }
    void configure_device(VkDeviceCreateInfo& create) const {
        if (!surface) return;
        static const char* extension = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
        create.enabledExtensionCount = 1;
        create.ppEnabledExtensionNames = &extension;
    }
    void release_chain() noexcept {
        for (VkSemaphore semaphore : ready) if (semaphore) vkDestroySemaphore(device, semaphore, nullptr);
        ready.clear();
        images.clear();
        if (acquired) vkDestroySemaphore(device, acquired, nullptr);
        if (swapchain) vkDestroySwapchainKHR(device, swapchain, nullptr);
        acquired = {};
        swapchain = {};
    }
    void close() noexcept {
        if (device && surface) {
            vkDeviceWaitIdle(device);
            release_chain();
        }
        if (surface) vkDestroySurfaceKHR(instance, surface, nullptr);
        surface = {};
    }
    VkSurfaceFormatKHR select_format() const {
        uint32_t count{};
        check(vkGetPhysicalDeviceSurfaceFormatsKHR(physical, surface, &count, nullptr), "count surface formats");
        std::vector<VkSurfaceFormatKHR> formats(count);
        check(vkGetPhysicalDeviceSurfaceFormatsKHR(physical, surface, &count, formats.data()), "read surface formats");
        for (auto format : formats) {
            if (format.format == VK_FORMAT_UNDEFINED) format.format = VK_FORMAT_B8G8R8A8_SRGB;
            if ((format.format == VK_FORMAT_B8G8R8A8_SRGB || format.format == VK_FORMAT_R8G8B8A8_SRGB)
                && format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                VkFormatProperties props{};
                vkGetPhysicalDeviceFormatProperties(physical, format.format, &props);
                if (props.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) return format;
            }
        }
        throw std::runtime_error("window requires an sRGB Vulkan blit destination");
    }
    void recreate(const VkSurfaceCapabilitiesKHR& caps, VkExtent2D size) {
        if (swapchain) check(vkDeviceWaitIdle(device), "retire resized swapchain");
        release_chain();
        require(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT, "surface cannot receive blits");
        auto format = select_format();
        VkFormatProperties source{};
        vkGetPhysicalDeviceFormatProperties(physical, VK_FORMAT_R8G8B8A8_SRGB, &source);
        require((source.optimalTilingFeatures & (VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT))
                == (VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT),
                "resolved color does not support a linear Vulkan blit");
        VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        info.surface = surface;
        info.minImageCount = caps.minImageCount + 1;
        if (caps.maxImageCount) info.minImageCount = std::min(info.minImageCount, caps.maxImageCount);
        info.imageFormat = format.format;
        info.imageColorSpace = format.colorSpace;
        info.imageExtent = size;
        info.imageArrayLayers = 1;
        info.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        info.preTransform = caps.currentTransform;
        info.compositeAlpha = static_cast<VkCompositeAlphaFlagBitsKHR>(
            caps.supportedCompositeAlpha & (~caps.supportedCompositeAlpha + 1u));
        info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
        info.clipped = VK_TRUE;
        check(vkCreateSwapchainKHR(device, &info, nullptr, &swapchain), "create viewport swapchain");
        uint32_t count{};
        check(vkGetSwapchainImagesKHR(device, swapchain, &count, nullptr), "count viewport images");
        images.resize(count);
        check(vkGetSwapchainImagesKHR(device, swapchain, &count, images.data()), "get viewport images");
        VkSemaphoreCreateInfo sem{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        check(vkCreateSemaphore(device, &sem, nullptr, &acquired), "create acquire semaphore");
        ready.resize(count);
        for (auto& semaphore : ready)
            check(vkCreateSemaphore(device, &sem, nullptr, &semaphore), "create present semaphore");
        extent = size;
        resized = false;
    }
    bool acquire() {
        require(surface != VK_NULL_HANDLE, "frame presentation requires a window");
        for (int attempt = 0; attempt < 2; ++attempt) {
            VkSurfaceCapabilitiesKHR caps{};
            check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps), "query viewport extent");
            VkExtent2D size = caps.currentExtent;
#ifdef _WIN32
            RECT client{};
            if (!GetClientRect(static_cast<HWND>(window), &client) || client.right <= 0 || client.bottom <= 0)
                return false;
            if (size.width == UINT32_MAX) {
                size.width = std::clamp(uint32_t(client.right), caps.minImageExtent.width, caps.maxImageExtent.width);
                size.height = std::clamp(uint32_t(client.bottom), caps.minImageExtent.height, caps.maxImageExtent.height);
            }
#endif
            if (!size.width || !size.height) return false;
            if (!swapchain || resized || size.width != extent.width || size.height != extent.height)
                recreate(caps, size);
            VkResult result = vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, acquired, VK_NULL_HANDLE, &index);
            resized = (result == VK_SUBOPTIMAL_KHR || result == VK_ERROR_OUT_OF_DATE_KHR);
            if (result == VK_ERROR_OUT_OF_DATE_KHR) continue;
            if (result != VK_SUBOPTIMAL_KHR) check(result, "acquire viewport image");
            return true;
        }
        return false;
    }
    void record(VkCommandBuffer commands, VkImage src, uint32_t width, uint32_t height) {
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = images[index];
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &barrier);
        VkImageBlit blit{};
        blit.srcSubresource = blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {int32_t(width), int32_t(height), 1};
        blit.dstOffsets[1] = {int32_t(extent.width), int32_t(extent.height), 1};
        vkCmdBlitImage(commands, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       images[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = 0;
        vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &barrier);
    }
    void prepare_submit(VkSubmitInfo& submit) const {
        submit.waitSemaphoreCount = submit.signalSemaphoreCount = 1;
        submit.pWaitSemaphores = &acquired;
        submit.pWaitDstStageMask = &wait_stage;
        submit.pSignalSemaphores = &ready[index];
    }
    void present(VkQueue queue) {
        VkPresentInfoKHR info{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        info.waitSemaphoreCount = info.swapchainCount = 1;
        info.pWaitSemaphores = &ready[index];
        info.pSwapchains = &swapchain;
        info.pImageIndices = &index;
        VkResult result = vkQueuePresentKHR(queue, &info);
        if (result == VK_ERROR_OUT_OF_DATE_KHR) { resized = true; return; }
        if (result == VK_SUBOPTIMAL_KHR) resized = true;
        else check(result, "present viewport image");
        ++frames;
    }
};
