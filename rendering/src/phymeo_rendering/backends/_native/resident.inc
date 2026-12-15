// Included inside renderer.cpp's private namespace. The ABI2 renderer is kept
// separate; only explicitly resident contexts use these persistent resources.
// Aggregate status bits identify failure categories, not the first faulty ray.
std::string dielectric_transport_failure_message(uint32_t flags) {
    struct FlagName { uint32_t bit; const char* name; };
    static constexpr FlagName names[] = {
        {1u, "medium stack membership/order mismatch"},
        {2u, "medium stack capacity exceeded"},
        {4u, "IOR continuity mismatch"},
        {8u, "invalid numerical/invariant/ABI state"},
        {16u, "environment miss with nonempty medium stack"},
        {32u, "uint32 counter overflow"},
        {64u, "clipped dielectric interface"},
        {128u, "shadow precision budget exhausted"},
        {256u, "shadow precision unresolved/unsupported input"},
        {512u, "main precision budget exhausted"},
        {1024u, "main precision unresolved/unsupported input or side mismatch"},
        {2048u, "unsupported or invalid microfacet sampling"},
    };
    std::string message = "dielectric transport failed: invalid medium stack, clipped interface, nonfinite coefficient, counter overflow or bounded precision failure; no publication";
    message += "; fatal_flags=" + std::to_string(flags) + "; set_bits=[";
    uint32_t known = 0u;
    bool first = true;
    for (const auto& entry : names) {
        known |= entry.bit;
        if ((flags & entry.bit) == 0u) continue;
        if (!first) message += ", ";
        message += std::to_string(entry.bit) + ":" + entry.name;
        first = false;
    }
    if (first) message += "none";
    message += "]; unknown_bits=" + std::to_string(flags & ~known);
    return message;
}

struct GpuResidentMesh {
    uint32_t first_vertex, vertex_count, first_index, index_count;
    uint32_t root, node_count, reserved[2];
};
struct GpuBvhNode {
    float minimum[4], maximum[4];
    uint32_t data[4]; // first global triangle, leaf count (0 = branch), escape, 0
};
struct GpuTransform { float world[16], local[16]; };
static_assert(sizeof(GpuResidentMesh) == 32, "resident mesh shader layout");
static_assert(sizeof(GpuBvhNode) == 48, "resident BVH shader layout");
static_assert(sizeof(GpuTransform) == 128, "resident transform shader layout");

struct ResidentTextures {
    Context& c;
    Image image{};
    Buffer metadata{};
    VkSampler sampler{};
    size_t metadata_bytes{};
    explicit ResidentTextures(Context& context):c(context) {}
    ~ResidentTextures() {
        release(sampler,[&](auto h){vkDestroySampler(c.device,h,nullptr);});
        release(image.view,[&](auto h){vkDestroyImageView(c.device,h,nullptr);});
        release(image.handle,[&](auto h){vkDestroyImage(c.device,h,nullptr);});
        c.free_memory(image.memory,image.allocation);
        release(metadata.handle,[&](auto h){vkDestroyBuffer(c.device,h,nullptr);});
        c.free_memory(metadata.memory,metadata.allocation);
    }
};
struct ResidentEnvironment {
    Context& c;
    Image image{};
    Buffer uniform{};
    VkSampler sampler{};
    VkPipeline sky_pipeline{};
    VkShaderModule sky_vertex{},sky_fragment{};
    bool display_compatible=false;
    bool msaa_compatible=false;
    explicit ResidentEnvironment(Context& context):c(context) {}
    ~ResidentEnvironment() {
        release(sky_pipeline,[&](auto h){vkDestroyPipeline(c.device,h,nullptr);});
        release(sky_vertex,[&](auto h){vkDestroyShaderModule(c.device,h,nullptr);});
        release(sky_fragment,[&](auto h){vkDestroyShaderModule(c.device,h,nullptr);});
        release(sampler,[&](auto h){vkDestroySampler(c.device,h,nullptr);});
        release(image.view,[&](auto h){vkDestroyImageView(c.device,h,nullptr);});
        release(image.handle,[&](auto h){vkDestroyImage(c.device,h,nullptr);});
        c.free_memory(image.memory,image.allocation);
        release(uniform.handle,[&](auto h){vkDestroyBuffer(c.device,h,nullptr);});
        c.free_memory(uniform.memory,uniform.allocation);
    }
};
struct AccelerationObject {
    Context& c;
    Buffer storage{};
    VkAccelerationStructureKHR handle{};
    VkDeviceAddress address{};
    explicit AccelerationObject(Context& context):c(context) {}
    ~AccelerationObject() {
        release(handle,[&](auto h){c.ray.destroy(c.device,h,nullptr);});
        release(storage.handle,[&](auto h){vkDestroyBuffer(c.device,h,nullptr);});
        c.free_memory(storage.memory,storage.allocation);
    }
};
struct ResidentAcceleration {
    Context& c;
    std::vector<std::unique_ptr<AccelerationObject>> bottom;
    std::unique_ptr<AccelerationObject> top;
    Buffer scratch{},instances{};
    VkDescriptorSetLayout pack_bindings{};
    VkPipelineLayout pack_layout{};
    VkPipeline pack_pipeline{};
    VkDescriptorPool pack_pool{};
    VkDescriptorSet pack_set{}; // owned by pack_pool
    VkDeviceAddress scratch_address{},instances_address{};
    bool built=false;
    explicit ResidentAcceleration(Context& context):c(context) {}
    ~ResidentAcceleration() {
        release(pack_pool,[&](auto h){vkDestroyDescriptorPool(c.device,h,nullptr);});
        release(pack_pipeline,[&](auto h){vkDestroyPipeline(c.device,h,nullptr);});
        release(pack_layout,[&](auto h){vkDestroyPipelineLayout(c.device,h,nullptr);});
        release(pack_bindings,[&](auto h){vkDestroyDescriptorSetLayout(c.device,h,nullptr);});
        top.reset(); bottom.clear();
        for (auto* buffer:{&scratch,&instances}) {
            release(buffer->handle,[&](auto h){vkDestroyBuffer(c.device,h,nullptr);});
            c.free_memory(buffer->memory,buffer->allocation);
        }
    }
};
struct LightingState;
struct ResidentState {
    Context& c;
    Buffer vertices{}, indices{}, meshes_buffer{}, instances_buffer{}, nodes{}, transforms{}, tlas{}, studio{};
    std::vector<GpuResidentMesh> meshes;
    std::vector<PrResidentInstance> instances;
    std::vector<std::array<float, 6>> bounds;
    std::shared_ptr<LightingState> lighting;
    std::unique_ptr<FrameResources> target;
    std::vector<std::unique_ptr<FrameResources>> additional_targets;
    // The primary target is also exposed to the existing optional resident extensions.
    VkDescriptorSet descriptor_set{};
    uint32_t width{},height{};
    std::unique_ptr<ResidentTextures> textures;
    std::unique_ptr<ResidentTextures> normal_maps;
    std::vector<uint32_t> normal_validation_indices;
    std::unique_ptr<ResidentEnvironment> environment,pixel_environment;
    std::unique_ptr<ResidentAcceleration> acceleration;
    explicit ResidentState(Context& context) : c(context) {}
    ~ResidentState() {
        lighting.reset();
        target.reset();
        additional_targets.clear();
        textures.reset();
        normal_maps.reset();
        pixel_environment.reset();environment.reset();
        acceleration.reset();
        for (auto* buffer : {&vertices, &indices, &meshes_buffer, &instances_buffer, &nodes, &transforms, &tlas, &studio}) {
            release(buffer->handle, [&](auto h) { vkDestroyBuffer(c.device, h, nullptr); });
            c.free_memory(buffer->memory, buffer->allocation);
        }
    }
};

#include "resident_dielectric.inc"
#include "resident_dielectric_guides.inc"
#include "resident_dielectric_camera.inc"

void record_shared_ray_update(Context&,ResidentState&,VkCommandBuffer);
#include "resident_shared.inc"
#include "resident_device_output.inc"

struct TriangleBounds {
    uint32_t source;
    std::array<float, 3> low, high, center;
};

uint32_t build_bvh(const PrResidentVertex* vertices, const uint32_t* indices,
                   const PrResidentMesh& mesh, std::vector<GpuBvhNode>& nodes,
                   std::vector<uint32_t>& reordered, uint32_t node_limit) {
    const uint32_t count = mesh.index_count / 3;
    std::vector<TriangleBounds> triangles(count);
    for (uint32_t t = 0; t < count; ++t) {
        auto& triangle = triangles[t];
        triangle.source = t;
        const auto* a = vertices[mesh.first_vertex + indices[mesh.first_index + 3*t]].position;
        const auto* b = vertices[mesh.first_vertex + indices[mesh.first_index + 3*t + 1]].position;
        const auto* d = vertices[mesh.first_vertex + indices[mesh.first_index + 3*t + 2]].position;
        double u[3], v[3];
        for (uint32_t k = 0; k < 3; ++k) {
            triangle.low[k] = std::min({a[k], b[k], d[k]});
            triangle.high[k] = std::max({a[k], b[k], d[k]});
            triangle.center[k] = static_cast<float>(
                (static_cast<double>(triangle.low[k]) + triangle.high[k]) * 0.5);
            u[k] = static_cast<double>(b[k]) - a[k];
            v[k] = static_cast<double>(d[k]) - a[k];
        }
        double area = std::hypot(u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]);
        require(std::isfinite(area) && area > 0, "resident triangle is degenerate");
    }
    std::function<uint32_t(uint32_t,uint32_t,uint32_t)> build;
    build = [&](uint32_t begin, uint32_t end, uint32_t depth) -> uint32_t {
        require(depth <= 32 && nodes.size() < node_limit, "resident BVH capacity exceeded");
        uint32_t index = static_cast<uint32_t>(nodes.size());
        nodes.emplace_back();
        GpuBvhNode node{};
        std::array<float, 3> center_low = triangles[begin].center;
        std::array<float, 3> center_high = center_low;
        for (uint32_t k = 0; k < 3; ++k) {
            node.minimum[k] = triangles[begin].low[k];
            node.maximum[k] = triangles[begin].high[k];
        }
        for (uint32_t t = begin + 1; t < end; ++t)
            for (uint32_t k = 0; k < 3; ++k) {
                node.minimum[k] = std::min(node.minimum[k], triangles[t].low[k]);
                node.maximum[k] = std::max(node.maximum[k], triangles[t].high[k]);
                center_low[k] = std::min(center_low[k], triangles[t].center[k]);
                center_high[k] = std::max(center_high[k], triangles[t].center[k]);
            }
        if (end - begin <= 8) {
            node.data[0] = mesh.first_index / 3 + begin;
            node.data[1] = end - begin;
        } else {
            uint32_t axis = 0;
            for (uint32_t k = 1; k < 3; ++k)
                if (static_cast<double>(center_high[k]) - center_low[k] >
                    static_cast<double>(center_high[axis]) - center_low[axis]) axis = k;
            uint32_t middle = begin + (end - begin) / 2;
            std::nth_element(triangles.begin()+begin, triangles.begin()+middle, triangles.begin()+end,
                [axis](const auto& a, const auto& b) {
                    return a.center[axis] < b.center[axis] ||
                           (a.center[axis] == b.center[axis] && a.source < b.source);
                });
            build(begin, middle, depth+1);
            build(middle, end, depth+1);
        }
        node.data[2] = static_cast<uint32_t>(nodes.size());
        nodes[index] = node; // recursive vector growth must not invalidate an owner reference
        return index;
    };
    uint32_t root = build(0, count, 0);
    for (uint32_t t = 0; t < count; ++t)
        for (uint32_t k = 0; k < 3; ++k)
            reordered[mesh.first_index + 3*t + k] =
                indices[mesh.first_index + 3*triangles[t].source + k];
    return root;
}

struct StaticUpload {
    Buffer* destination;
    const void* data;
    size_t bytes;
    VkBufferUsageFlags usage;
};

using HostClock = std::chrono::steady_clock;
uint64_t elapsed_ns(HostClock::time_point begin, HostClock::time_point end = HostClock::now()) {
    return static_cast<uint64_t>(std::max<int64_t>(0,
        std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count()));
}
struct SubmitTiming { uint64_t submit, wait; };
SubmitTiming submit_and_wait(Context& c, FrameResources& frame,
                             const VkCommandBuffer* commands=nullptr,uint32_t count=1,DeviceOutput* output=nullptr,
                             PrResidentStageTraceRecord* stage=nullptr) {
    auto submitted_at = HostClock::now();
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = count; submit.pCommandBuffers = commands ? commands : &frame.commands;
    VkPipelineStageFlags wait_stage=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    if (output) {
        if (output->returned) {
            submit.waitSemaphoreCount=1; submit.pWaitSemaphores=&output->writable;
            submit.pWaitDstStageMask=&wait_stage;
        }
        submit.signalSemaphoreCount=1; submit.pSignalSemaphores=&output->ready;
    }
    if(stage)stage->flags|=ST_SUBMIT_ENTERED;
    VkResult result = vkQueueSubmit(c.queue, 1, &submit, frame.fence);
    if(stage){stage->submit_result=static_cast<int32_t>(result);stage->submit_ns=elapsed_ns(submitted_at);
        if(result==VK_SUCCESS)stage->flags|=ST_SUBMIT_DONE;}
    frame.submitted = result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST;
    if (result != VK_SUCCESS) { c.poisoned = true; check(result, "resident vkQueueSubmit"); }
    if (output) {
        output->info.phase=2; output->pending_fence=frame.fence; output->returned=false;
    }
    uint64_t submit_ns = elapsed_ns(submitted_at);
    ++c.telemetry.submissions; // only successful vkQueueSubmit calls
    auto before = std::chrono::steady_clock::now();
    if(stage)stage->flags|=ST_WAIT_ENTERED;
    result = vkWaitForFences(c.device, 1, &frame.fence, VK_TRUE, output ? 30000000000ull : UINT64_MAX);
    if(stage){stage->wait_result=static_cast<int32_t>(result);stage->wait_ns=elapsed_ns(before);
        if(result==VK_SUCCESS)stage->flags|=ST_WAIT_DONE;}
    auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - before).count();
    c.telemetry.fence_wait_wall_ns += static_cast<uint64_t>(std::max<int64_t>(0, elapsed));
    ++c.telemetry.fence_wait_calls;
    if (output && result==VK_ERROR_DEVICE_LOST) { output->info.phase=1; output->pending_fence={}; }
    if (output && result==VK_TIMEOUT) {
        c.poisoned=true;
        throw SharedTimeout("device output submission timed out; outstanding CUDA lease and fence retained");
    }
    if (result != VK_SUCCESS) { c.poisoned = true; check(result, "resident vkWaitForFences"); }
    frame.submitted = false;
    if (output) output->pending_fence={};
    return {submit_ns, static_cast<uint64_t>(std::max<int64_t>(0, elapsed))};
}

void make_commands(Context& c, FrameResources& frame,bool owns_fence=true) {
    VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocate.commandPool = c.command_pool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1;
    acquire(frame.commands, "resident command allocation", [&](auto* out) {
        return vkAllocateCommandBuffers(c.device, &allocate, out);
    });
    if (owns_fence) {
        VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        acquire(frame.fence, "resident fence", [&](auto* out) {
            return vkCreateFence(c.device, &fence, nullptr, out);
        });
    }
}

uint64_t upload_static(Context& c, const std::vector<StaticUpload>& uploads) {
    size_t total = 0;
    for (const auto& upload : uploads) {
        require(upload.bytes > 0 && upload.bytes % 4 == 0, "resident static buffer alignment");
        c.make_buffer(*upload.destination, upload.bytes,
            upload.usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        total += upload.bytes;
    }
    FrameResources staging(c);
    c.make_buffer(staging.vertices, total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    void* mapped{};
    check(vkMapMemory(c.device, staging.vertices.memory, 0, total, 0, &mapped), "resident stage map");
    size_t offset = 0;
    for (const auto& upload : uploads) {
        std::memcpy(static_cast<uint8_t*>(mapped)+offset, upload.data, upload.bytes);
        offset += upload.bytes;
    }
    vkUnmapMemory(c.device, staging.vertices.memory);
    make_commands(c, staging);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(staging.commands, &begin), "resident stage begin");
    std::vector<VkBufferMemoryBarrier> barriers;
    offset = 0;
    for (const auto& upload : uploads) {
        VkBufferCopy copy{offset, 0, upload.bytes};
        vkCmdCopyBuffer(staging.commands, staging.vertices.handle, upload.destination->handle, 1, &copy);
        VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        if (upload.usage & VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) barrier.dstAccessMask |= VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
        if (upload.usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT) barrier.dstAccessMask |= VK_ACCESS_INDEX_READ_BIT;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = upload.destination->handle; barrier.size = VK_WHOLE_SIZE;
        barriers.push_back(barrier);
        offset += upload.bytes;
    }
    vkCmdPipelineBarrier(staging.commands, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr,
        static_cast<uint32_t>(barriers.size()), barriers.data(), 0, nullptr);
    check(vkEndCommandBuffer(staging.commands), "resident stage end");
    submit_and_wait(c, staging);
    return total;
}

#include "resident_textures.inc"
#include "resident_normal.inc"
#include "resident_filtering.inc"
#include "resident_environment.inc"
#include "resident_environment_footprint.inc"
#include "resident_rayquery.inc"
#include "resident_shared_ray.inc"
#include "resident_msaa.inc"
#include "resident_progressive.inc"
#include "resident_dielectric_accumulation.inc"
#include "resident_dielectric_adaptive.inc"
#include "resident_spatial.inc"

void resident_upload(Context& c, const PrResidentVertex* vertices, uint32_t vertex_count,
                     const uint32_t* indices, uint32_t index_count,
                     const PrResidentMesh* meshes, uint32_t mesh_count,
                     const PrResidentInstance* instances, uint32_t instance_count) {
    require(c.resident, "resident upload requires an explicit resident context");
    require(!c.poisoned && !c.resident_state, "resident scene already loaded or context poisoned");
    auto& info = c.resident_properties;
    require(vertex_count <= info.max_vertices && index_count <= info.max_indices &&
            mesh_count <= info.max_meshes && instance_count <= info.max_instances,
            "resident scene capacity exceeded");
    require((vertex_count == 0 || vertices) && (index_count == 0 || indices) &&
            (mesh_count == 0 || meshes) && (instance_count == 0 || instances),
            "null resident static data");
    require(index_count % 3 == 0, "resident triangle index count mismatch");
    if (c.ray_query) require(mesh_count<=c.ray_info.max_meshes && instance_count<=c.ray_info.max_instances &&
        index_count/3<=c.ray_info.max_triangles,"ray-query scene capacity exceeded");
    require(mesh_count != 0 || (vertex_count == 0 && index_count == 0 && instance_count == 0),
            "empty resident scene has orphan data");
    for (uint32_t i = 0; i < vertex_count; ++i) {
        const auto& vertex = vertices[i];
        for (uint32_t k = 0; k < 4; ++k)
            require(std::isfinite(vertex.position[k]) && std::isfinite(vertex.normal[k]),
                    "resident vertex FP32 conversion is nonfinite");
        require(vertex.position[3] == 1 && vertex.normal[3] == 0, "resident homogeneous vertex layout");
        double length = std::hypot(static_cast<double>(vertex.normal[0]),
            static_cast<double>(vertex.normal[1]), static_cast<double>(vertex.normal[2]));
        require(length >= 0.999 && length <= 1.001, "resident vertex normal must be unit length");
    }
    auto state = std::make_shared<ResidentState>(c);
    uint32_t next_vertex = 0, next_index = 0;
    for (uint32_t i = 0; i < mesh_count; ++i) {
        const auto& mesh = meshes[i];
        require(mesh.first_vertex == next_vertex && mesh.first_index == next_index &&
                mesh.vertex_count >= 3 && mesh.index_count >= 3 && mesh.index_count % 3 == 0 &&
                mesh.vertex_count <= vertex_count - next_vertex &&
                mesh.index_count <= index_count - next_index, "resident mesh ranges are not tightly packed");
        for (uint32_t j = 0; j < mesh.index_count; ++j)
            require(indices[mesh.first_index+j] < mesh.vertex_count, "resident mesh-local index out of range");
        next_vertex += mesh.vertex_count;
        next_index += mesh.index_count;
    }
    require(next_vertex == vertex_count && next_index == index_count, "resident unused vertex/index tail");
    std::unordered_set<uint32_t> identifiers;
    uint64_t instanced_triangles = 0;
    for (uint32_t i = 0; i < instance_count; ++i) {
        const auto& instance = instances[i];
        require(instance.mesh_index < mesh_count && instance.instance_id > 0 &&
                identifiers.insert(instance.instance_id).second &&
                instance.reserved[0] == 0 && instance.reserved[1] == 0, "resident instance identity mismatch");
        for (uint32_t k = 0; k < 4; ++k)
            require(std::isfinite(instance.color_roughness[k]) && instance.color_roughness[k] >= 0 &&
                    instance.color_roughness[k] <= 1 && std::isfinite(instance.material[k]),
                    "resident material must be finite in its declared range");
        require(instance.material[0] >= 0 && instance.material[0] <= 1 &&
                std::isfinite(instance.material[1]) && instance.material[1]>=0 && instance.material[1]<=1 &&
                std::isfinite(instance.material[2]) && instance.material[2]>=0 && instance.material[2]<=1 &&
                (instance.material[1]==0 ? instance.material[2]==0 : c.clearcoat_compatible) &&
                instance.material[3] == 0,
                "resident metallic/reserved material mismatch");
        instanced_triangles += meshes[instance.mesh_index].index_count / 3;
    }
    require(instanced_triangles <= info.max_instanced_triangles, "resident instanced triangle budget exceeded");
    std::vector<GpuBvhNode> nodes;
    std::vector<uint32_t> reordered(index_count);
    for (uint32_t i = 0; i < mesh_count; ++i) {
        const auto& mesh = meshes[i];
        uint32_t root = build_bvh(vertices, indices, mesh, nodes, reordered, info.max_bvh_nodes);
        uint32_t node_count = static_cast<uint32_t>(nodes.size()) - root;
        state->meshes.push_back({mesh.first_vertex, mesh.vertex_count, mesh.first_index, mesh.index_count,
                                 root, node_count, {0, 0}});
        const auto& box = nodes[root];
        state->bounds.push_back({box.minimum[0], box.minimum[1], box.minimum[2],
                                 box.maximum[0], box.maximum[1], box.maximum[2]});
    }
    if (instance_count) state->instances.assign(instances, instances+instance_count);
    if (c.normal_info.shader_compatible) state->normal_validation_indices=reordered;
    uint64_t node_budget = 0;
    for (const auto& instance : state->instances)
        node_budget += state->meshes[instance.mesh_index].node_count;
    PrResidentVertex empty_vertex{};
    uint32_t empty_index{};
    PrResidentInstance empty_instance{};
    GpuResidentMesh empty_mesh{};
    GpuBvhNode empty_node{};
    uint64_t errors_before = c.errors.load();
    std::vector<StaticUpload> uploads{
        {&state->vertices, vertex_count ? static_cast<const void*>(vertices) : &empty_vertex,
         std::max<size_t>(1, vertex_count)*sizeof(PrResidentVertex),
         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
        {&state->indices, index_count ? static_cast<const void*>(reordered.data()) : &empty_index,
         std::max<size_t>(1, index_count)*sizeof(uint32_t),
         VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
        {&state->meshes_buffer, mesh_count ? static_cast<const void*>(state->meshes.data()) : &empty_mesh,
         std::max<size_t>(1, mesh_count)*sizeof(GpuResidentMesh), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
        {&state->instances_buffer, instance_count ? static_cast<const void*>(instances) : &empty_instance,
         std::max<size_t>(1, instance_count)*sizeof(PrResidentInstance), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
        {&state->nodes, nodes.empty() ? static_cast<const void*>(&empty_node) : nodes.data(),
         std::max<size_t>(1, nodes.size())*sizeof(GpuBvhNode), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT}
    };
    if (c.ray_query)
        for (uint32_t i=0;i<2;++i) uploads[i].usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    uint64_t bytes = 0;
    try {
    bytes = upload_static(c, uploads);
    c.make_buffer(state->tlas, std::max<size_t>(1, !c.shared_input && instance_count ? 2ull*instance_count-1 : 0)*sizeof(GpuBvhNode),
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    c.make_buffer(state->studio, sizeof(PrStudioRig), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    std::vector<uint32_t> plain_metadata(4ull+instance_count,UINT32_MAX);
    plain_metadata[0]=0; plain_metadata[1]=instance_count; plain_metadata[2]=vertex_count;
    plain_metadata[3]=static_cast<uint32_t>(plain_metadata.size());
    state->textures=upload_texture_resource(c,1,1,1,std::vector<uint8_t>{255,255,255,255},plain_metadata);
    auto& texture_info=c.texture_info;
    texture_info.array_width=texture_info.array_height=texture_info.array_layers=1;
    texture_info.padded_rgba_bytes=4; texture_info.image_upload_bytes+=4;
    texture_info.metadata_upload_bytes+=plain_metadata.size()*sizeof(uint32_t);
    if (c.normal_info.shader_compatible) {
        state->normal_maps=upload_texture_resource(c,1,1,1,std::vector<uint8_t>{128,128,255,255},plain_metadata,VK_FORMAT_R8G8B8A8_UNORM);
        c.normal_info.array_width=c.normal_info.array_height=c.normal_info.array_layers=1;
        c.normal_info.padded_rgba_bytes=4; c.normal_info.image_upload_bytes+=4;
        c.normal_info.metadata_upload_bytes+=plain_metadata.size()*sizeof(uint32_t);
    }
    PrResidentEnvironment default_environment{};
    default_environment.side=1; default_environment.mip_levels=1;
    const std::array<uint8_t,24> black_cube{0,0,0,255,0,0,0,255,0,0,0,255,
                                          0,0,0,255,0,0,0,255,0,0,0,255};
    state->environment=upload_environment_resource(c,default_environment,black_cube.data(),
        black_cube.size(),VK_FORMAT_R8G8B8A8_SRGB,false);
    if(c.footprint_info.supported){
        if(c.panorama_footprint){
            PrResidentPanoramaUniform config{};config.width=config.height=config.mip_levels=1;config.max_anisotropy=8;
            state->pixel_environment=upload_environment_resource(c,default_environment,black_cube.data(),4,VK_FORMAT_R8G8B8A8_UNORM,false,nullptr,false,8,&config);
            c.panorama_info.supported=c.environment_info.supported;c.panorama_info.image_upload_bytes+=4;
        }else{
            state->pixel_environment=upload_environment_resource(c,default_environment,black_cube.data(),black_cube.size(),VK_FORMAT_R8G8B8A8_UNORM,false,nullptr,false,8);
            c.pixel_environment_info.supported=c.environment_info.supported;
            c.pixel_environment_info.image_upload_bytes+=black_cube.size();
        }
    }
    c.environment_info.image_upload_bytes+=black_cube.size();
    c.environment_info.parameter_upload_bytes+=sizeof(default_environment);
    if (c.ray_query) {
        state->acceleration=build_ray_geometry(c,*state,index_count/3);
        if (c.shared_input) bytes+=static_cast<uint64_t>(instance_count)*
            (sizeof(VkAccelerationStructureInstanceKHR)-sizeof(VkTransformMatrixKHR));
    }
    auto transform_bytes=std::max<size_t>(1, instance_count)*sizeof(GpuTransform);
    if (c.shared_input) {
        require(instance_count!=0,"shared resident matrices require at least one instance");
        create_shared_buffer(c,state->transforms,transform_bytes+c.shared_camera_capacity*sizeof(GpuTransform));
    } else c.make_buffer(state->transforms,transform_bytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    if (c.shared_input && c.ray_query) prepare_shared_ray_pipeline(c,*state);
    if (c.errors.load() != errors_before) {
        c.poisoned = true;
        throw std::runtime_error("Vulkan validation failed during resident upload: "+c.validation_message);
    }
    } catch (...) { c.poisoned = true; throw; }
    info.vertex_count = vertex_count; info.index_count = index_count;
    info.mesh_count = mesh_count; info.instance_count = instance_count;
    info.bvh_nodes = static_cast<uint32_t>(nodes.size());
    info.instanced_triangles = static_cast<uint32_t>(instanced_triangles);
    info.loaded = 1; ++info.upload_calls; info.geometry_upload_bytes += bytes;
    if (c.ray_query) c.ray_info.loaded=1;
    c.profile.tlas_node_count = !c.ray_query && !c.shared_input && instance_count ? 2*instance_count-1 : 0;
    info.shadow_node_budget = c.ray_query ? 0 : node_budget + c.profile.tlas_node_count;
    c.resident_state = std::move(state);
}

std::vector<GpuTransform> resident_transforms(const ResidentState& state, const float* matrices,
                                             uint32_t count) {
    require(count == state.instances.size() && (count == 0 || matrices),
            "resident transform count mismatch");
    std::vector<GpuTransform> output(count);
    for (uint32_t i = 0; i < count; ++i) {
        auto& transform = output[i];
        const float* source = matrices + 16ull*i;
        for (uint32_t k = 0; k < 16; ++k)
            require(std::isfinite(source[k]), "resident transform FP32 conversion is nonfinite");
        require(source[3] == 0 && source[7] == 0 && source[11] == 0 && source[15] == 1,
                "resident matrices must be affine rigid transforms");
        for (uint32_t column = 0; column < 3; ++column)
            for (uint32_t other = 0; other < 3; ++other) {
                double dot = 0;
                for (uint32_t row = 0; row < 3; ++row)
                    dot += static_cast<double>(source[4*column+row])*source[4*other+row];
                require(std::abs(dot - (column == other ? 1.0 : 0.0)) <= 1e-4,
                        "resident matrix scale/shear is unsupported");
            }
        double determinant =
            source[0]*(static_cast<double>(source[5])*source[10]-static_cast<double>(source[9])*source[6]) -
            source[4]*(static_cast<double>(source[1])*source[10]-static_cast<double>(source[9])*source[2]) +
            source[8]*(static_cast<double>(source[1])*source[6]-static_cast<double>(source[5])*source[2]);
        require(determinant > 0, "resident reflected transforms are unsupported");
        std::memcpy(transform.world, source, 64);
        // Invert the admitted FP32 matrix itself instead of assuming that its
        // rounded rotation is exactly orthogonal. Primary/shadow geometry then
        // agrees on the same transform, including the final FP32 rounding.
        double columns[3][3]{};
        for (uint32_t column = 0; column < 3; ++column)
            for (uint32_t row = 0; row < 3; ++row)
                columns[column][row] = source[4*column+row];
        for (uint32_t row = 0; row < 3; ++row) {
            const auto& a = columns[(row+1)%3];
            const auto& b = columns[(row+2)%3];
            const double cross[3]{a[1]*b[2]-a[2]*b[1],
                                  a[2]*b[0]-a[0]*b[2],
                                  a[0]*b[1]-a[1]*b[0]};
            for (uint32_t column = 0; column < 3; ++column)
                transform.local[4*column+row] = static_cast<float>(cross[column]/determinant);
        }
        transform.local[15] = 1;
        for (uint32_t row = 0; row < 3; ++row) {
            double translation = 0;
            for (uint32_t k = 0; k < 3; ++k)
                translation -= static_cast<double>(transform.local[4*k+row])*source[12+k];
            transform.local[12+row] = static_cast<float>(translation);
            require(std::isfinite(transform.local[12+row]), "resident inverse translation overflow");
        }
        const auto& bound = state.bounds[state.instances[i].mesh_index];
        for (uint32_t corner = 0; corner < 8; ++corner)
            for (uint32_t row = 0; row < 3; ++row) {
                double point = source[12+row];
                for (uint32_t column = 0; column < 3; ++column)
                    point += static_cast<double>(source[4*column+row]) *
                             bound[column+((corner & (1u<<column)) ? 3u : 0u)];
                require(std::isfinite(static_cast<float>(point)), "resident transformed bounds overflow");
            }
    }
    return output;
}



// A small balanced top-level tree over the *current* instance boxes. Leaves
// retain upload-order instance indices. No triangle is dropped or simplified.
// Boxes include both forward raster and the inverse-matrix shadow geometry.
std::vector<GpuBvhNode> resident_tlas(const ResidentState& state,
                                    const std::vector<GpuTransform>& transforms) {
    std::vector<TriangleBounds> boxes(transforms.size());
    for (uint32_t slot = 0; slot < transforms.size(); ++slot) {
        auto& box = boxes[slot]; box.source = slot;
        const auto& transform = transforms[slot];
        const auto& bounds = state.bounds[state.instances[slot].mesh_index];
        // Invert the actual rounded inverse used by the shadow shader. This
        // also encloses its represented surface when inverse(round(M)) != M.
        const float* local = transform.local;
        double columns[3][3]{};
        for (uint32_t col=0; col<3; ++col)
            for (uint32_t row=0; row<3; ++row) columns[col][row] = local[4*col+row];
        double determinant = columns[0][0]*(columns[1][1]*columns[2][2]-columns[2][1]*columns[1][2]) -
            columns[1][0]*(columns[0][1]*columns[2][2]-columns[2][1]*columns[0][2]) +
            columns[2][0]*(columns[0][1]*columns[1][2]-columns[1][1]*columns[0][2]);
        require(std::isfinite(determinant) && determinant > 0, "resident shadow inverse is singular");
        double inverse[3][3]{}, translation[3]{};
        for (uint32_t row=0; row<3; ++row) {
            const auto& a = columns[(row+1)%3]; const auto& b = columns[(row+2)%3];
            const double cross[3]{a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
            for (uint32_t col=0; col<3; ++col) {
                inverse[row][col] = cross[col]/determinant;
                translation[row] -= inverse[row][col]*local[12+col];
            }
        }
        for (uint32_t row=0; row<3; ++row) {
            double low = std::numeric_limits<double>::infinity(), high = -low, magnitude = 0;
            for (uint32_t corner=0; corner<8; ++corner) {
                double a = transform.world[12+row], b = translation[row];
                double scale_a = std::abs(a), scale_b = std::abs(b);
                for (uint32_t col=0; col<3; ++col) {
                    double point = bounds[col+((corner & (1u<<col)) ? 3u : 0u)];
                    double term_a = static_cast<double>(transform.world[4*col+row])*point;
                    double term_b = inverse[row][col]*point;
                    a += term_a; b += term_b;
                    scale_a += std::abs(term_a); scale_b += std::abs(term_b);
                }
                low = std::min({low,a,b}); high = std::max({high,a,b});
                magnitude = std::max({magnitude,scale_a,scale_b});
            }
            // Culling-only outward padding for finite FP32 affine evaluation.
            // It never moves vertices, changes t, or produces a shadow hit.
            double padding = 32.0*std::numeric_limits<float>::epsilon()*magnitude;
            box.low[row] = std::nextafter(static_cast<float>(low-padding), -std::numeric_limits<float>::infinity());
            box.high[row] = std::nextafter(static_cast<float>(high+padding), std::numeric_limits<float>::infinity());
            require(std::isfinite(box.low[row]) && std::isfinite(box.high[row]), "resident TLAS bounds overflow");
            box.center[row] = static_cast<float>((static_cast<double>(box.low[row])+box.high[row])*0.5);
        }
    }
    std::vector<GpuBvhNode> output;
    if (boxes.empty()) return output;
    output.reserve(2*boxes.size()-1);
    std::function<void(uint32_t,uint32_t)> build;
    build = [&](uint32_t begin, uint32_t end) {
        uint32_t index = static_cast<uint32_t>(output.size());
        output.emplace_back(); GpuBvhNode node{};
        auto center_low = boxes[begin].center, center_high = center_low;
        for (uint32_t k=0; k<3; ++k) { node.minimum[k]=boxes[begin].low[k]; node.maximum[k]=boxes[begin].high[k]; }
        for (uint32_t i=begin+1; i<end; ++i) for (uint32_t k=0; k<3; ++k) {
            node.minimum[k]=std::min(node.minimum[k],boxes[i].low[k]);
            node.maximum[k]=std::max(node.maximum[k],boxes[i].high[k]);
            center_low[k]=std::min(center_low[k],boxes[i].center[k]);
            center_high[k]=std::max(center_high[k],boxes[i].center[k]);
        }
        if (end-begin == 1) { node.data[0]=boxes[begin].source; node.data[1]=1; }
        else {
            uint32_t axis=0;
            for (uint32_t k=1; k<3; ++k)
                if (static_cast<double>(center_high[k])-center_low[k] >
                    static_cast<double>(center_high[axis])-center_low[axis]) axis=k;
            uint32_t middle=begin+(end-begin)/2;
            std::nth_element(boxes.begin()+begin,boxes.begin()+middle,boxes.begin()+end,
                [axis](const auto& a,const auto& b) { return a.center[axis]<b.center[axis] ||
                    (a.center[axis]==b.center[axis] && a.source<b.source); });
            build(begin,middle); build(middle,end);
        }
        node.data[2]=static_cast<uint32_t>(output.size()); output[index]=node;
    };
    build(0,static_cast<uint32_t>(boxes.size()));
    return output;
}

void ensure_host_readback(Context& c,FrameResources& frame,uint32_t width,uint32_t height) {
    if (frame.readback_mapping) return;
    frame.readback_capacity=static_cast<size_t>(width)*height*13+(c.progressive_info.shader_compatible?8:0)+(c.dielectric_info.enabled?dielectric_status_copy_bytes(c):0);
    c.make_buffer(frame.readback,frame.readback_capacity,VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                  VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    void* readback_mapping=nullptr;
    check(vkMapMemory(c.device,frame.readback.memory,0,VK_WHOLE_SIZE,0,&readback_mapping),
          "resident persistent readback map");
    frame.readback_mapping=readback_mapping; // own a mapping only after VK_SUCCESS
    ++c.readback_info.map_calls;
}

FrameResources& resident_target(Context& c, ResidentState& state, uint32_t width, uint32_t height,
                                std::unique_ptr<FrameResources>& owner,bool host_readback=true) {
    if (owner && owner->width==width && owner->height==height) {
        if (host_readback) ensure_host_readback(c,*owner,width,height);
        return *owner;
    }
    const auto& info = c.resident_properties;
    uint64_t errors_before = c.errors.load();
    auto frame = std::make_unique<FrameResources>(c);
    c.make_buffer(frame->uniform, sizeof(PrParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                  (c.shared_camera_capacity ? VK_BUFFER_USAGE_TRANSFER_DST_BIT : 0));
    if (host_readback) ensure_host_readback(c,*frame,width,height);
    std::array<VkImageView, 6> views{};
    for (uint32_t i = 0; i < (c.spatial_info.enabled&&!c.settling_info.enabled?6u:5u); ++i) {
        c.make_image(frame->images[i], width, height, c.attachment_format(i), i == 4, VK_SAMPLE_COUNT_1_BIT,
            (i==0 && c.progressive_info.shader_compatible?VK_IMAGE_USAGE_STORAGE_BIT:0) | (c.spatial_info.enabled && i!=0 && i!=4?VK_IMAGE_USAGE_SAMPLED_BIT:0));
        views[i] = frame->images[i].view;
    }
    VkFramebufferCreateInfo framebuffer{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    framebuffer.renderPass = c.render_pass; framebuffer.attachmentCount = 5;
    framebuffer.pAttachments = views.data(); framebuffer.width = width;
    framebuffer.height = height; framebuffer.layers = 1;
    acquire(frame->framebuffer, "resident framebuffer", [&](auto* out) {
        return vkCreateFramebuffer(c.device, &framebuffer, nullptr, out);
    });
    std::array<VkDescriptorPoolSize, 4> sizes{{
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 3},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,2},{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,1}}};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    if(c.footprint_info.supported){++sizes[1].descriptorCount;++sizes[2].descriptorCount;}
    if (c.normal_info.shader_compatible) { ++sizes[0].descriptorCount; ++sizes[2].descriptorCount; }
    if(c.dielectric_info.enabled)sizes[0].descriptorCount+=2;
    if(c.dielectric_guides_compatible)++sizes[0].descriptorCount;
    if(c.dielectric_adaptive_info.supported)++sizes[0].descriptorCount;
    pool.maxSets = 1; pool.poolSizeCount = c.ray_query ? 4u : 3u; pool.pPoolSizes = sizes.data();
    acquire(frame->descriptors, "resident descriptor pool", [&](auto* out) {
        return vkCreateDescriptorPool(c.device, &pool, nullptr, out);
    });
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = frame->descriptors;
    allocate.descriptorSetCount = 1; allocate.pSetLayouts = &c.descriptor_layout;
    VkDescriptorSet set{};
    check(vkAllocateDescriptorSets(c.device, &allocate, &set), "resident descriptor allocation");
    std::array<VkDescriptorBufferInfo, 13> buffers{{
        {state.vertices.handle, 0, std::max<size_t>(1, info.vertex_count)*sizeof(PrResidentVertex)},
        {frame->uniform.handle, 0, sizeof(PrParams)},
        {state.transforms.handle, 0, std::max<size_t>(1, info.instance_count)*sizeof(GpuTransform)},
        {state.instances_buffer.handle, 0, std::max<size_t>(1, info.instance_count)*sizeof(PrResidentInstance)},
        {state.nodes.handle, 0, std::max<size_t>(1, info.bvh_nodes)*sizeof(GpuBvhNode)},
        {state.indices.handle, 0, std::max<size_t>(1, info.index_count)*sizeof(uint32_t)},
        {state.meshes_buffer.handle, 0, std::max<size_t>(1, info.mesh_count)*sizeof(GpuResidentMesh)},
        {state.studio.handle, 0, sizeof(PrStudioRig)},
        {state.tlas.handle, 0, std::max<size_t>(1, c.profile.tlas_node_count)*sizeof(GpuBvhNode)},
        {},
        {state.textures->metadata.handle,0,state.textures->metadata_bytes},
        {},
        {state.environment->uniform.handle,0,sizeof(PrResidentEnvironment)}
    }};
    VkDescriptorImageInfo image{state.textures->sampler,state.textures->image.view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo environment_image{state.environment->sampler,state.environment->image.view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    std::array<VkWriteDescriptorSet, 22> writes{};
    VkWriteDescriptorSetAccelerationStructureKHR acceleration_write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    if (c.ray_query) {
        acceleration_write.accelerationStructureCount=1;
        acceleration_write.pAccelerationStructures=&state.acceleration->top->handle;
        writes[13].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[13].pNext=&acceleration_write;
        writes[13].dstSet=set; writes[13].dstBinding=13; writes[13].descriptorCount=1;
        writes[13].descriptorType=VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    }
    for (uint32_t i = 0; i < 13; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set; writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = (i == 1 || i == 7 || i == 12) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        if (i==9 || i==11) {
            writes[i].descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[i].pImageInfo=i==9 ? &image : &environment_image;
        } else writes[i].pBufferInfo=&buffers[i];
    }
    uint32_t write_count=c.ray_query ? 14u : 13u;
    VkDescriptorImageInfo normal_image{}; VkDescriptorBufferInfo normal_buffer{};
    if (c.normal_info.shader_compatible) {
        normal_image={state.normal_maps->sampler,state.normal_maps->image.view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        normal_buffer={state.normal_maps->metadata.handle,0,state.normal_maps->metadata_bytes};
        auto& image_write=writes[write_count++]; image_write.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        image_write.dstSet=set; image_write.dstBinding=14; image_write.descriptorCount=1;
        image_write.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; image_write.pImageInfo=&normal_image;
        auto& metadata_write=writes[write_count++]; metadata_write.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        metadata_write.dstSet=set; metadata_write.dstBinding=15; metadata_write.descriptorCount=1;
        metadata_write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; metadata_write.pBufferInfo=&normal_buffer;
    }
    std::array<VkDescriptorBufferInfo,2> dielectric_buffers{};
    if(c.dielectric_info.enabled){
        dielectric_buffers[0]={c.dielectric_state->records.handle,0,c.dielectric_state->bytes};
        dielectric_buffers[1]={c.dielectric_state->status.handle,0,dielectric_status_storage_bytes(c)};
        for(uint32_t i=0;i<2;++i){auto& w=writes[write_count++];w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet=set;w.dstBinding=16+i;w.descriptorCount=1;w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w.pBufferInfo=&dielectric_buffers[i];}
    }
    VkDescriptorBufferInfo adaptive_buffer{};
    if(c.dielectric_adaptive_info.supported){
        adaptive_buffer=c.dielectric_adaptive_state&&c.dielectric_adaptive_state->output.handle?
            VkDescriptorBufferInfo{c.dielectric_adaptive_state->output.handle,0,c.dielectric_adaptive_state->bytes}:
            VkDescriptorBufferInfo{c.dielectric_state->records.handle,0,c.dielectric_state->bytes};
        auto& w=writes[write_count++];w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;w.dstSet=set;w.dstBinding=18;
        w.descriptorCount=1;w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w.pBufferInfo=&adaptive_buffer;
    }
    VkDescriptorBufferInfo guides_buffer{};
    if(c.dielectric_guides_compatible){
        guides_buffer=c.dielectric_guides_state&&c.dielectric_guides_state->output.handle?VkDescriptorBufferInfo{c.dielectric_guides_state->output.handle,0,c.dielectric_guides_state->bytes}:
            VkDescriptorBufferInfo{c.dielectric_state->records.handle,0,c.dielectric_state->bytes};
        auto& w=writes[write_count++];w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;w.dstSet=set;w.dstBinding=19;
        w.descriptorCount=1;w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w.pBufferInfo=&guides_buffer;
    }
    VkDescriptorImageInfo pixel_image{};VkDescriptorBufferInfo pixel_config{};
    if(c.footprint_info.supported){
        pixel_image={state.pixel_environment->sampler,state.pixel_environment->image.view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        pixel_config={state.pixel_environment->uniform.handle,0,sizeof(PrResidentEnvironment)};
        for(uint32_t i=0;i<2;++i){auto& w=writes[write_count++];w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet=set;w.dstBinding=20+i;w.descriptorCount=1;
            w.descriptorType=i==0?VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            if(i==0)w.pImageInfo=&pixel_image;else w.pBufferInfo=&pixel_config;}
    }
    vkUpdateDescriptorSets(c.device,write_count,writes.data(),0,nullptr);
    make_commands(c,*frame,&owner==&state.target);
    if (c.profile.timestamp_supported) {
        VkQueryPoolCreateInfo query{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        query.queryType=VK_QUERY_TYPE_TIMESTAMP; query.queryCount=3;
        acquire(frame->timestamps,"resident timestamp query pool",[&](auto* out) {
            return vkCreateQueryPool(c.device,&query,nullptr,out);
        });
    }
    if (c.errors.load() != errors_before) {
        c.poisoned = true;
        throw std::runtime_error("Vulkan validation failed creating resident targets: "+c.validation_message);
    }
    frame->scene_set = set; frame->width = width; frame->height = height;
    owner=std::move(frame);
    if (&owner==&state.target) { state.descriptor_set=set; state.width=width; state.height=height; }
    ++c.resident_properties.target_rebuilds;
    return *owner;
}

size_t compact_pixel_bytes(uint32_t channel_mask) {
    require(channel_mask && (channel_mask&~15u)==0,"resident invalid output channel mask");
    const size_t plane_bytes[]{4,4,4,1};
    size_t bytes=0;
    for (uint32_t i=0;i<4;++i) if (channel_mask & (1u<<i)) bytes+=plane_bytes[i];
    return bytes;
}
void validate_resident_uniforms(const Context& c,const PrParams& params,uint32_t width,uint32_t height) {
    require(width && height && width <= c.properties.max_width && height <= c.properties.max_height,
            "resident capture extent exceeds device capability");
    require(static_cast<uint64_t>(width)*height <= 4096ull*4096ull, "resident pixel budget exceeded");
    require(params.counts[0] <= 4 && params.counts[1] == c.resident_properties.instanced_triangles &&
            params.counts[2] <= 1 && params.counts[3] == c.resident_properties.instance_count,
            "resident uniform scene counts mismatch");
    require(params.clipping[0] == width && params.clipping[1] == height &&
            params.clipping[2] > 0 && params.clipping[3] > params.clipping[2],
            "resident clipping calibration mismatch");
    const float* blocks[]{params.view, params.intrinsics, params.clipping, params.camera,
        &params.light_directions[0][0], &params.light_colors[0][0], params.options};
    const uint32_t sizes[]{16,4,4,4,16,16,4};
    for (uint32_t b = 0; b < 7; ++b)
        for (uint32_t k = 0; k < sizes[b]; ++k)
            require(std::isfinite(blocks[b][k]), "resident uniform FP32 conversion is nonfinite");
    require(params.intrinsics[0] > 0 && params.intrinsics[1] > 0 &&
            params.options[0] >= 0 && params.options[1] > 0, "resident invalid projection/exposure");
    for (uint32_t light = 0; light < params.counts[0]; ++light) {
        double length = std::hypot(static_cast<double>(params.light_directions[light][0]),
            static_cast<double>(params.light_directions[light][1]),
            static_cast<double>(params.light_directions[light][2]));
        require(length >= 0.999 && length <= 1.001, "resident light direction must be unit length");
        for (uint32_t k = 0; k < 3; ++k)
            require(params.light_colors[light][k] >= 0, "resident negative light radiance");
    }
}

void validate_resident_params(const Context& c, const PrParams& params,
                              uint32_t width, uint32_t height, uint8_t* output, size_t output_bytes,
                              uint32_t channel_mask, bool compact,bool device_pixels=false) {
    validate_resident_uniforms(c,params,width,height);
    const size_t bytes_per_pixel=compact_pixel_bytes(channel_mask);
    require((output || device_pixels) && output_bytes==static_cast<size_t>(width)*height*bytes_per_pixel,
            "resident output byte extent mismatch");
    require(!compact || params.counts[2]==((channel_mask & 1u) ? 1u : 0u),
            "resident output mask disagrees with RGB request");
}

#include "resident_work_schedule.inc"
#include "resident_camera_record.inc"
#include "resident_camera_batch.inc"
#include "resident_lighting_timing.inc"
#include "resident_lighting_graphics.inc"
#include "resident_lighting.inc"

void resident_render(Context& c, const float* matrices, uint32_t instance_count, const PrParams& params,
                     uint32_t width, uint32_t height, uint8_t* output, size_t output_bytes,
                     uint32_t channel_mask=15u, bool compact=false, bool shared=false,
                     uint32_t camera_index=UINT32_MAX) {
    if(c.dielectric_adaptive_info.enabled&&params.counts[2]!=0&&!c.dielectric_adaptive_pilot_phase){
        auto& adaptive=*c.dielectric_adaptive_state;
        const bool fresh=!adaptive.plan_ready||c.progressive_state->pending_reset||adaptive.width!=width||adaptive.height!=height;
        if(fresh){
            if(c.progressive_info.batches>0)++c.progressive_info.reset_calls;
            c.progressive_info.batches=0;c.progressive_info.last_batch_index=0;
            dielectric_guides_invalidate(c);dielectric_adaptive_new_exposure(c);
            try{
                for(uint32_t i=0;i<adaptive.settings.pilot_batches;++i){
                    c.dielectric_adaptive_pilot_phase=true;c.dielectric_adaptive_pilot_index=i;
                    c.progressive_state->armed=true;c.progressive_state->pending_reset=i==0;
                    resident_render(c,matrices,instance_count,params,width,height,output,output_bytes,channel_mask,compact,shared,camera_index);
                }
                c.dielectric_adaptive_pilot_phase=false;adaptive.plan_ready=true;c.dielectric_adaptive_info.pilot_ready=1;
                c.progressive_state->armed=true;c.progressive_state->pending_reset=true;
            }catch(...){c.dielectric_adaptive_pilot_phase=false;dielectric_adaptive_invalidate(c);throw;}
        }
    }
    const auto prepare_begin=HostClock::now();
    require(c.resident && c.resident_state && !c.poisoned,
            "resident scene is not loaded or context failed; open an explicit new session");
    require(!c.reflection_info.shader_compatible || c.reflection_info.enabled,
            "reflection shader requires successful explicit setup before capture");
    require(!c.indirect_info.shader_compatible||c.indirect_info.enabled,
            "indirect shader requires successful explicit setup before capture");
    validate_resident_params(c, params, width, height, output, output_bytes, channel_mask, compact);
    auto& state = *c.resident_state;
    require(shared==c.shared_input,"host and shared transform captures require their respective resident contexts");
    if (shared) require(c.shared_slot.phase==SharedPhase::reading && !c.progressive_info.shader_compatible &&
                        (!c.ray_query || state.acceleration->built),
                        "shared raster capture requires an acquired publication and current acceleration structures");
    require(!c.dielectric_info.shader_compatible||c.dielectric_info.enabled,"dielectric shader requires explicit records before capture");
    require(!c.progressive_info.shader_compatible||c.progressive_info.enabled,"progressive shader requires setup");
    const bool progressive_rgb=c.progressive_info.enabled&&params.counts[2]!=0;
    require(!progressive_rgb||!c.footprint_info.supported||c.footprint_info.field_samples!=0,"full footprint options must precede RGB captures");
    require(!progressive_rgb||!c.footprint_info.supported||!c.environment_info.loaded||(c.panorama_footprint?c.panorama_info.loaded:c.pixel_environment_info.loaded),"directional map requires matching independent pixel environment representation before RGB");
    require(!progressive_rgb||c.progressive_state->armed,"progressive RGB capture requires explicit history begin");
    if(progressive_rgb&&c.dielectric_info.enabled)dielectric_camera_admit(c,width,height);
    const bool msaa_color=c.msaa_info.requested_samples==4 && params.counts[2]!=0;
    const bool center_pass=!msaa_color || (channel_mask&14u)!=0;
    std::vector<GpuTransform> transforms;
    std::vector<GpuBvhNode> tlas;
    if (!shared) {
        transforms=resident_transforms(state,matrices,instance_count);
        if (!c.ray_query) tlas=resident_tlas(state,transforms);
    }
    const auto upload_begin=HostClock::now();
    try {
    if(progressive_rgb&&c.dielectric_guides_state&&!c.dielectric_adaptive_pilot_phase){
        const bool reset=c.progressive_state->pending_reset||c.progressive_state->width!=width||c.progressive_state->height!=height;
        dielectric_guides_prepare(c,width,height,reset?0:c.progressive_info.batches,reset);
    }
    const uint32_t adaptive_index=c.dielectric_adaptive_pilot_phase?c.dielectric_adaptive_pilot_index:(c.progressive_state&&c.progressive_state->pending_reset?0:c.progressive_info.batches);
    if(progressive_rgb)dielectric_adaptive_prepare(c,width,height,adaptive_index);
    auto& frame = resident_target(c,state,width,height,state.target);
    if(progressive_rgb)dielectric_adaptive_bind_fragment(c,frame.scene_set);
    if(progressive_rgb&&c.dielectric_guides_state&&!c.dielectric_adaptive_pilot_phase){
        // A sensor-only target can already have this extent but still reference
        // the previous RGB guide allocation. Rebind after every RGB prepare.
        auto& g=*c.dielectric_guides_state;VkDescriptorBufferInfo buffer{g.output.handle,0,g.bytes};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};write.dstSet=frame.scene_set;write.dstBinding=19;
        write.descriptorCount=1;write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;write.pBufferInfo=&buffer;
        vkUpdateDescriptorSets(c.device,1,&write,0,nullptr);
    }

    if (msaa_color) msaa_prepare(c,frame,width,height);
    if(progressive_rgb)progressive_prepare(c,frame,width,height);
    const uint32_t progressive_batch=progressive_rgb ? (c.dielectric_adaptive_pilot_phase?c.dielectric_adaptive_pilot_index:(c.progressive_state->pending_reset?0:c.progressive_info.batches)):0;
    require(!progressive_rgb||progressive_batch<4096,"progressive sample budget exceeded");
    const size_t progressive_status_offset=(output_bytes+3)&~size_t(3);
    require(frame.readback_mapping && output_bytes<=frame.readback_capacity,
            "resident readback target capacity mismatch");
    auto& info = c.resident_properties;
    uint64_t errors_before = c.errors.load();
    if (!shared && instance_count) {
        c.upload(state.transforms, transforms.data(), transforms.size()*sizeof(GpuTransform));
        if (!c.ray_query) c.upload(state.tlas, tlas.data(), tlas.size()*sizeof(GpuBvhNode));
    }
    if (c.ray_query && !shared) upload_ray_instances(c,state,transforms);
    // This static UBO is populated only before the first draw. Its lifetime is
    // the resident scene, independent of reusable target creation/resizing.
    if (!info.captures) {
        c.upload(state.studio, &c.studio, c.studio_bytes);
        info.parameter_upload_bytes += c.studio_bytes;
    }
    info.transform_upload_bytes += transforms.size()*sizeof(GpuTransform);
    if (!shared) info.host_transform_input_bytes += static_cast<uint64_t>(instance_count)*64;
    upload_camera_params(c,frame,params,progressive_rgb,progressive_batch);
    const auto record_begin=HostClock::now();
    const auto scheduled=record_submit_camera(c,frame,params,channel_mask,camera_index,progressive_batch,output_bytes);
    const uint64_t record_ns=scheduled.record;
    const auto timing=scheduled.host;
    const auto readback_begin=HostClock::now();
    if (c.errors.load() != errors_before) {
        c.poisoned = true;
        throw std::runtime_error("Vulkan validation failed during resident capture: "+c.validation_message);
    }
    const auto gpu=scheduled.gpu;
    // The HOST_COHERENT mapping lives with the target. Fence completion and the
    // transfer->HOST barrier make writes visible without invalidate operations.
    if(progressive_rgb) {
        uint32_t invalid=0;std::memcpy(&invalid,static_cast<const uint8_t*>(frame.readback_mapping)+progressive_status_offset,4);
        require(invalid==0,"progressive shader produced nonfinite or negative radiance; no publication");
    }
    if(progressive_rgb&&c.dielectric_info.enabled){
        const size_t offset=progressive_status_offset+4;
        std::memcpy(&c.dielectric_info.fatal_flags,static_cast<const uint8_t*>(frame.readback_mapping)+offset,64);
        std::memcpy(&c.dielectric_info.reserved[2],static_cast<const uint8_t*>(frame.readback_mapping)+offset+64,8);
        std::memcpy(c.dielectric_shadow_precision_counts,static_cast<const uint8_t*>(frame.readback_mapping)+offset+72,24);
        if(c.dielectric_main_precision_compatible)std::memcpy(c.dielectric_main_precision_counts,static_cast<const uint8_t*>(frame.readback_mapping)+offset+96,32);
        else std::fill(std::begin(c.dielectric_main_precision_counts),std::end(c.dielectric_main_precision_counts),0u);
        if(c.dielectric_status_layout>=4)std::memcpy(&c.dielectric_shadow_precision_nodes,static_cast<const uint8_t*>(frame.readback_mapping)+offset+128,4);
        else c.dielectric_shadow_precision_nodes=0;
        if(c.microfacet_info.supported){
            std::memcpy(&c.microfacet_info.null_events,static_cast<const uint8_t*>(frame.readback_mapping)+offset+136,4);
            std::memcpy(&c.microfacet_info.rough_events,static_cast<const uint8_t*>(frame.readback_mapping)+offset+140,4);
        }
        if(c.footprint_info.supported)std::memcpy(c.footprint_counts,static_cast<const uint8_t*>(frame.readback_mapping)+offset+144,48);
        else std::fill(std::begin(c.footprint_counts),std::end(c.footprint_counts),0u);
        if(c.filtering_info.supported)std::memcpy(&c.filtering_info.last_conservative_footprints,static_cast<const uint8_t*>(frame.readback_mapping)+offset+132,4);
        ++c.dielectric_info.rgb_captures;c.dielectric_info.status_readback_bytes+=dielectric_status_copy_bytes(c);
        if(c.dielectric_camera_info.enabled){auto& q=c.dielectric_camera_info;const uint64_t rays=uint64_t(width)*height*q.camera_samples;
            ++q.rgb_captures;q.nominal_camera_rays+=rays;q.nominal_fresnel_path_budget+=rays*q.fresnel_samples;}
        if(c.dielectric_info.fatal_flags!=0)
            require(false,dielectric_transport_failure_message(c.dielectric_info.fatal_flags).c_str());
        c.telemetry.readback_bytes+=dielectric_status_copy_bytes(c);c.readback_info.copied_bytes+=dielectric_status_copy_bytes(c);
    }
    std::memcpy(output, frame.readback_mapping, output_bytes);
    c.telemetry.readback_bytes += output_bytes+(progressive_rgb?4:0);
    c.readback_info.copied_bytes += output_bytes+(progressive_rgb?4:0);
    c.readback_info.last_channel_mask=channel_mask;
    auto& profile=c.profile;
    ++profile.captures;
    profile.host_prepare_ns+=elapsed_ns(prepare_begin,upload_begin);
    profile.host_upload_ns+=elapsed_ns(upload_begin,record_begin);
    profile.host_record_ns+=record_ns; profile.host_submit_ns+=timing.submit;
    profile.host_wait_ns+=timing.wait; profile.host_readback_ns+=elapsed_ns(readback_begin);
    profile.gpu_render_ns+=gpu.render; profile.gpu_copy_ns+=gpu.copy; profile.gpu_total_ns+=gpu.total;
    profile.timestamp_samples+=gpu.samples; profile.tlas_upload_bytes+=tlas.size()*sizeof(GpuBvhNode);
    if(c.spatial_info.enabled) {
        c.spatial_info.last_capture_filtered=progressive_rgb&&(c.settling_info.enabled?progressive_batch<15:progressive_batch==0);
        if(progressive_rgb)++c.spatial_info.rgb_captures;
        if(c.spatial_info.last_capture_filtered)++c.spatial_info.filtered_rgb_captures;
    }
    if(c.settling_info.enabled) {
        auto& settling=c.settling_info;
        settling.last_batch=progressive_rgb?progressive_batch+1:0;
        settling.last_capture_filtered=progressive_rgb&&progressive_batch<15;
        settling.last_filtered_fraction=settling.last_capture_filtered?1.f-std::sqrt(static_cast<float>(progressive_batch)/15.f):0.f;
        settling.last_filtered_primary_samples=settling.last_capture_filtered?16*(progressive_batch+1):0;
        if(progressive_rgb&&progressive_batch==0)++settling.guide_draws;
        if(settling.last_capture_filtered){
            ++settling.filtered_rgb_captures;++settling.filter_dispatches;
            settling.filtered_primary_samples+=settling.last_filtered_primary_samples;
        }
    }
    if(progressive_rgb) {
        auto& progressive=c.progressive_info;
        if(!c.dielectric_adaptive_pilot_phase){
        if(c.progressive_state->pending_reset && (progressive.batches>0 || progressive.rgb_captures==0))++progressive.reset_calls;
        progressive.status_readback_bytes+=4;
        progressive.batches=progressive_batch+1;progressive.last_batch_index=progressive_batch;
        progressive.width=width;progressive.height=height;++progressive.rgb_captures;

        }
        c.progressive_state->initialized=true;c.progressive_state->armed=false;c.progressive_state->pending_reset=false;
        if(!c.dielectric_adaptive_pilot_phase)dielectric_guides_publish(c,progressive_batch);
        dielectric_adaptive_count_draw(c,progressive_batch,elapsed_ns(prepare_begin));
    }
    if(c.indirect_info.enabled){++c.indirect_info.captures;if(params.counts[2])++c.indirect_info.rgb_captures;}
    if (c.reflection_info.enabled) { ++c.reflection_info.captures; if(params.counts[2]) ++c.reflection_info.rgb_captures; }
    count_camera(c,params,msaa_color,center_pass);
    if(progressive_rgb&&c.work_schedule_info.enabled){auto& q=c.work_schedule_info;
        q.rgb_successes=work_sum(q.rgb_successes,1);q.last_phase=4;q.valid=1;q.last_failed_tile=UINT64_MAX;}
    } catch (...) {
        c.work_schedule_info.valid=0;
        dielectric_guides_invalidate(c);
        dielectric_adaptive_invalidate(c);
        c.poisoned = true; // a failed GPU operation cannot publish or be silently retried
        throw;
    }
}
