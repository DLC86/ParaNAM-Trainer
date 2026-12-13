// SPDX-License-Identifier: GPL-3.0-only
// A2 forward/backward for a batch of windows on a Vulkan compute device. Same math and weight order as the
// Fast CPU bridge (nam-cpu-trainer A2BackpropT with ParaNAM's conditioning fix), with weights per window.
// Gradients are summed in a fixed order without atomics, so results repeat bit for bit on one device.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#define PUBLIC extern "C" __declspec(dllexport)
#else
#define PUBLIC extern "C" __attribute__((visibility("default")))
#endif
#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) throw std::runtime_error(std::string(#x) + " = " + std::to_string(r_)); } while (0)

// SPIR-V compiled from shaders/*.comp by CMake (glslc -mfmt=c)
#define SHADER(name) static const uint32_t kSpv_##name[] =
SHADER(rechannel)
#include "rechannel.inc"
;
SHADER(layer_fwd)
#include "layer_fwd.inc"
;
SHADER(head_fwd)
#include "head_fwd.inc"
;
SHADER(head_bwd)
#include "head_bwd.inc"
;
SHADER(layer_dpre)
#include "layer_dpre.inc"
;
SHADER(layer_dx)
#include "layer_dx.inc"
;
SHADER(layer_wgrad)
#include "layer_wgrad.inc"
;
SHADER(head_wgrad)
#include "head_wgrad.inc"
;
SHADER(rech_wgrad)
#include "rech_wgrad.inc"
;
SHADER(reduce)
#include "reduce.inc"
;
#define ENTRY(name) {#name, kSpv_##name, sizeof kSpv_##name}
struct Spirv { const char* name; const uint32_t* code; size_t bytes; };
const Spirv kShaders[] = {ENTRY(rechannel), ENTRY(layer_fwd), ENTRY(head_fwd), ENTRY(head_bwd), ENTRY(layer_dpre),
                          ENTRY(layer_dx), ENTRY(layer_wgrad), ENTRY(head_wgrad), ENTRY(rech_wgrad), ENTRY(reduce)};

thread_local std::string lastError;  // per thread: Full and Lite run on two threads

namespace {
const int kK[23] = {6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6};
const int kD[23] = {1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239};
constexpr uint32_t kWG = 64;

struct Region { uint32_t base = 0, stride = 0; };

struct Engine {
    int C, B, S = 16; uint32_t N, L0, Hn, count, NCH; float scale;
    uint32_t L[24], n[23], wOff[23], headOff;
    // Arena regions (float indices)
    Region in, x[23], act[23], head, out, e, dHead, dPre, dX[2], W, part, G;
    uint64_t arenaFloats = 0;
    // Staging layout (float indices)
    uint64_t sW, sIn, sOut, sE, sG, stagingFloats;

    VkInstance inst{}; VkPhysicalDevice phys{}; VkDevice dev{}; VkQueue queue{}; uint32_t family = 0;
    VkBuffer arena{}, staging{}; VkDeviceMemory arenaMem{}, stagingMem{}; float* mapped = nullptr;
    VkDescriptorSetLayout dsl{}; VkDescriptorPool pool{}; VkDescriptorSet set{}; VkPipelineLayout layout{};
    std::map<std::string, VkShaderModule> modules;
    std::map<std::string, VkPipeline> pipes;
    VkCommandPool cpool{}; VkCommandBuffer fwd{}, bwd{}; VkFence fence{};
    VkQueryPool qpool{}; double tsPeriod = 1;
    std::vector<std::string> qnames[2]; uint32_t qfirst[2] = {0, 0};
    double lastMs[2] = {0, 0};
    bool profile = false;
    std::string deviceName;

    uint32_t alloc(uint64_t perWindow, Region& r) {
        r.base = uint32_t(arenaFloats); r.stride = uint32_t(perWindow);
        arenaFloats += perWindow * B;
        return r.base;
    }

    uint32_t memType(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid = 0) {
        VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want && !(mp.memoryTypes[i].propertyFlags & avoid))
                return i;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
        throw std::runtime_error("no memory type");
    }

    void makeBuffer(uint64_t bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, VkBuffer& buf, VkDeviceMemory& mem, VkMemoryPropertyFlags avoid = 0) {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = bytes; bi.usage = usage;
        CHECK(vkCreateBuffer(dev, &bi, nullptr, &buf));
        VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, buf, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize = req.size;
        ai.memoryTypeIndex = memType(req.memoryTypeBits, props, avoid);
        CHECK(vkAllocateMemory(dev, &ai, nullptr, &mem));
        CHECK(vkBindBufferMemory(dev, buf, mem, 0));
    }

    VkPipeline pipe(const std::string& name, int K) {
        std::string key = name + "/" + std::to_string(K);
        auto it = pipes.find(key); if (it != pipes.end()) return it->second;
        if (!modules.count(name)) {
            const Spirv* spv = nullptr;
            for (auto& sh : kShaders) if (name == sh.name) spv = &sh;
            if (!spv) throw std::runtime_error("missing shader " + name);
            VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mi.codeSize = spv->bytes; mi.pCode = spv->code;
            CHECK(vkCreateShaderModule(dev, &mi, nullptr, &modules[name]));
        }
        int spec[3] = {C, K, S};
        VkSpecializationMapEntry me[3] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}};
        VkSpecializationInfo si{3, me, sizeof spec, spec};
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, modules[name], "main", &si};
        ci.layout = layout;
        CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pipes[key]));
        return pipes[key];
    }

    // Recording helpers
    VkCommandBuffer cur{}; int curIdx = 0;
    void stamp(const char* name) {
        if (!profile) return;
        vkCmdWriteTimestamp(cur, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, qfirst[curIdx] + uint32_t(qnames[curIdx].size()));
        qnames[curIdx].push_back(name);
    }
    void barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cur, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    template <size_t S>
    void dispatch(const char* name, int K, const uint32_t (&pc)[S], uint32_t gx, bool bar = true) {
        static_assert(S * 4 <= 128, "push constants");
        vkCmdBindPipeline(cur, VK_PIPELINE_BIND_POINT_COMPUTE, pipe(name, K));
        vkCmdPushConstants(cur, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, S * 4, pc);
        vkCmdDispatch(cur, gx, uint32_t(B), 1);
        if (bar) barrier();
        stamp(name);
    }
    static uint32_t groups(uint32_t n) { return (n + kWG - 1) / kWG; }
    void copy(uint64_t src, uint64_t dst, uint64_t floats, bool toArena) {
        VkBufferCopy r{src * 4, dst * 4, floats * 4};
        vkCmdCopyBuffer(cur, toArena ? staging : arena, toArena ? arena : staging, 1, &r);
    }

    void begin(VkCommandBuffer cb, int idx) {
        cur = cb; curIdx = idx; qnames[idx].clear();
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        CHECK(vkBeginCommandBuffer(cb, &bi));
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdResetQueryPool(cb, qpool, qfirst[idx], 128);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, qfirst[idx]);
        qnames[idx].push_back("start");
    }
    void end(int idx) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cur, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdWriteTimestamp(cur, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, qfirst[idx] + uint32_t(qnames[idx].size()));
        qnames[idx].push_back("end");
        CHECK(vkEndCommandBuffer(cur));
    }

    void recordForward() {
        begin(fwd, 0);
        copy(sW, W.base, uint64_t(B) * count, true);
        copy(sIn, in.base, uint64_t(B) * L0, true);
        barrier(); stamp("upload");
        { uint32_t pc[] = {in.base, in.stride, x[0].base, x[0].stride, W.base, W.stride, L0};
          dispatch("rechannel", 6, pc, groups(L0)); }
        for (int i = 0; i < 23; i++) {
            bool last = i == 22;
            uint32_t pc[] = {x[i].base, x[i].stride, L[i], act[i].base, act[i].stride, n[i],
                             last ? 0u : x[i + 1].base, last ? 0u : x[i + 1].stride, in.base, in.stride, L0,
                             W.base + wOff[i], W.stride, uint32_t(kD[i]), last ? 1u : 0u, head.base, head.stride, Hn, i == 0 ? 1u : 0u};
            dispatch("layer_fwd", kK[i], pc, groups(n[i]));
        }
        uint32_t sc; std::memcpy(&sc, &scale, 4);
        { uint32_t pc[] = {head.base, head.stride, Hn, out.base, out.stride, N, W.base + headOff, W.stride, sc};
          dispatch("head_fwd", 6, pc, groups(N)); }
        copy(out.base, sOut, uint64_t(B) * N, false);
        end(0);
    }

    void recordBackward() {
        begin(bwd, 1);
        copy(sE, e.base, uint64_t(B) * N, true);
        barrier(); stamp("upload");
        { uint32_t pc[] = {e.base, e.stride, N, dHead.base, dHead.stride, Hn, W.base + headOff, W.stride};
          dispatch("head_bwd", 6, pc, groups(Hn), false); }
        { uint32_t pc[] = {e.base, e.stride, N, head.base, head.stride, Hn, part.base, headOff, count, NCH};
          dispatch("head_wgrad", 6, pc, NCH); }
        int cur_dx = 0;  // dX[cur_dx] receives this layer's input gradient; the other holds dOut
        for (int i = 22; i >= 0; i--) {
            bool last = i == 22;
            Region dOut = dX[1 - cur_dx], dIn = dX[cur_dx];
            { uint32_t pc[] = {dOut.base, dOut.stride, act[i].base, act[i].stride, n[i], dHead.base, dHead.stride, Hn,
                               W.base + wOff[i], W.stride, last ? 1u : 0u, dPre.base, dPre.stride};
              dispatch("layer_dpre", kK[i], pc, groups(n[i])); }
            { uint32_t pc[] = {dPre.base, dPre.stride, n[i], dOut.base, dOut.stride, dIn.base, dIn.stride, L[i],
                               uint32_t(kD[i]), W.base + wOff[i], W.stride, last ? 1u : 0u};
              dispatch("layer_dx", kK[i], pc, groups(L[i]), false); }
            { uint32_t pc[] = {dPre.base, dPre.stride, n[i], x[i].base, x[i].stride, L[i], dOut.base, dOut.stride,
                               act[i].base, act[i].stride, in.base, in.stride, L0, uint32_t(kD[i]), last ? 1u : 0u,
                               part.base, wOff[i], count, NCH};
              dispatch("layer_wgrad", kK[i], pc, NCH); }
            cur_dx = 1 - cur_dx;
        }
        Region dX0 = dX[1 - cur_dx];
        { uint32_t pc[] = {dX0.base, dX0.stride, L0, in.base, in.stride, part.base, count, NCH};
          dispatch("rech_wgrad", 6, pc, NCH); }
        { uint32_t pc[] = {part.base, count, NCH, G.base};
          dispatch("reduce", 6, pc, groups(count)); }
        copy(G.base, sG, uint64_t(B) * count, false);
        end(1);
    }

    Engine(int channels, int frames, int batch, float headScale) : C(channels), B(batch), N(frames), scale(headScale) {
        if (C != 3 && C != 8) throw std::runtime_error("A2 channels must be 3 or 8");
        if (frames < 1 || batch < 1 || batch > 4096) throw std::runtime_error("invalid frames or batch");
        profile = std::getenv("PARANAM_VULKAN_PROFILE") != nullptr;
        // Geometry
        uint32_t rf = 0; for (int i = 0; i < 23; i++) rf += (kK[i] - 1) * kD[i];
        L0 = N + rf + 15; L[0] = L0;
        for (int i = 0; i < 23; i++) { n[i] = L[i] - (kK[i] - 1) * kD[i]; L[i + 1] = n[i]; }
        Hn = L[23];
        uint32_t off = C;  // rechannel first
        for (int i = 0; i < 23; i++) { wOff[i] = off; off += C * C * kK[i] + 2 * C + C * C + C; }
        headOff = off; count = off + C * 16 + 1;
        NCH = (L0 + 64 * S - 1) / (64 * S);
        alloc(L0, in);
        for (int i = 0; i < 23; i++) alloc(uint64_t(C) * L[i], x[i]);
        for (int i = 0; i < 23; i++) alloc(uint64_t(C) * n[i], act[i]);
        alloc(uint64_t(C) * Hn, head); alloc(N, out); alloc(N, e); alloc(uint64_t(C) * Hn, dHead);
        alloc(uint64_t(C) * L0, dPre); alloc(uint64_t(C) * L0, dX[0]); alloc(uint64_t(C) * L0, dX[1]);
        alloc(count, W); alloc(uint64_t(count) * NCH, part); alloc(count, G);
        if (arenaFloats >= (1ull << 32)) throw std::runtime_error("arena too large");
        sW = 0; sIn = sW + uint64_t(B) * count; sOut = sIn + uint64_t(B) * L0; sE = sOut + uint64_t(B) * N;
        sG = sE + uint64_t(B) * N; stagingFloats = sG + uint64_t(B) * count;

        // Vulkan setup
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_2; app.pApplicationName = "vk_a2";
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        const char* layer = "VK_LAYER_KHRONOS_validation";
        if (std::getenv("PARANAM_VULKAN_VALIDATION")) { ici.enabledLayerCount = 1; ici.ppEnabledLayerNames = &layer; }
        CHECK(vkCreateInstance(&ici, nullptr, &inst));
        uint32_t nd = 0; vkEnumeratePhysicalDevices(inst, &nd, nullptr);
        std::vector<VkPhysicalDevice> devs(nd); vkEnumeratePhysicalDevices(inst, &nd, devs.data());
        if (!nd) throw std::runtime_error("no Vulkan device");
        int want = std::getenv("PARANAM_VULKAN_DEVICE") ? std::atoi(std::getenv("PARANAM_VULKAN_DEVICE")) : -1;
        phys = devs[0];
        for (uint32_t i = 0; i < nd; i++) {
            VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(devs[i], &pr);
            if (int(i) == want || (want < 0 && pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)) { phys = devs[i]; break; }
        }
        VkPhysicalDeviceSubgroupProperties sub{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 pr2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; pr2.pNext = &sub;
        vkGetPhysicalDeviceProperties2(phys, &pr2);
        const VkPhysicalDeviceProperties& pr = pr2.properties;
        deviceName = pr.deviceName;
        tsPeriod = pr.limits.timestampPeriod;
        if (VK_API_VERSION_MAJOR(pr.apiVersion) == 1 && VK_API_VERSION_MINOR(pr.apiVersion) < 2)
            throw std::runtime_error(deviceName + " supports Vulkan " + std::to_string(VK_API_VERSION_MINOR(pr.apiVersion)) + ", 1.2 is required");
        if (!(sub.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) || !(sub.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)
            || sub.subgroupSize < 32 || sub.subgroupSize > 64)
            throw std::runtime_error(deviceName + ": compute subgroups of 32 or 64 lanes with arithmetic are required");
        if (arenaFloats * 4 > pr.limits.maxStorageBufferRange)
            throw std::runtime_error(deviceName + ": a " + std::to_string(arenaFloats * 4 / 1000000) + " MB storage buffer exceeds the device limit; reduce NY or batch size");
        if (pr.limits.timestampPeriod <= 0) tsPeriod = 1;
        uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
        family = UINT32_MAX;
        for (uint32_t i = 0; i < nq; i++) if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].timestampValidBits) { family = i; break; }
        if (family == UINT32_MAX) throw std::runtime_error("no compute queue");
        float prio = 1;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = family; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, family, 0, &queue);

        makeBuffer(arenaFloats * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, arena, arenaMem, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        makeBuffer(stagingFloats * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, staging, stagingMem);
        CHECK(vkMapMemory(dev, stagingMem, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&mapped)));

        VkDescriptorSetLayoutBinding bind{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dli.bindingCount = 1; dli.pBindings = &bind;
        CHECK(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        CHECK(vkCreateDescriptorPool(dev, &dpi, nullptr, &pool));
        VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dsa.descriptorPool = pool; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &dsl;
        CHECK(vkAllocateDescriptorSets(dev, &dsa, &set));
        VkDescriptorBufferInfo dbi{arena, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; wr.dstSet = set; wr.descriptorCount = 1;
        wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr.pBufferInfo = &dbi;
        vkUpdateDescriptorSets(dev, 1, &wr, 0, nullptr);
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &dsl;
        pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
        CHECK(vkCreatePipelineLayout(dev, &pli, nullptr, &layout));

        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 256;
        CHECK(vkCreateQueryPool(dev, &qpi, nullptr, &qpool));
        qfirst[0] = 0; qfirst[1] = 128;
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpi.queueFamilyIndex = family;
        CHECK(vkCreateCommandPool(dev, &cpi, nullptr, &cpool));
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cai.commandPool = cpool; cai.commandBufferCount = 2;
        VkCommandBuffer cbs[2]; CHECK(vkAllocateCommandBuffers(dev, &cai, cbs)); fwd = cbs[0]; bwd = cbs[1];
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; CHECK(vkCreateFence(dev, &fi, nullptr, &fence));
        recordForward(); recordBackward();
    }

    ~Engine() {
        if (!dev) return;
        vkDeviceWaitIdle(dev);
        for (auto& p : pipes) vkDestroyPipeline(dev, p.second, nullptr);
        for (auto& m : modules) vkDestroyShaderModule(dev, m.second, nullptr);
        vkDestroyFence(dev, fence, nullptr); vkDestroyCommandPool(dev, cpool, nullptr); vkDestroyQueryPool(dev, qpool, nullptr);
        vkDestroyPipelineLayout(dev, layout, nullptr); vkDestroyDescriptorPool(dev, pool, nullptr); vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        vkDestroyBuffer(dev, arena, nullptr); vkFreeMemory(dev, arenaMem, nullptr);
        vkDestroyBuffer(dev, staging, nullptr); vkFreeMemory(dev, stagingMem, nullptr);
        vkDestroyDevice(dev, nullptr); vkDestroyInstance(inst, nullptr);
    }

    void run(int idx) {
        VkCommandBuffer cb = idx ? bwd : fwd;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        CHECK(vkResetFences(dev, 1, &fence));
        CHECK(vkQueueSubmit(queue, 1, &si, fence));
        CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        auto& names = qnames[idx];
        std::vector<uint64_t> ts(names.size());
        CHECK(vkGetQueryPoolResults(dev, qpool, qfirst[idx], uint32_t(ts.size()), ts.size() * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        lastMs[idx] = (ts.back() - ts.front()) * tsPeriod * 1e-6;
        if (profile) {
            std::map<std::string, double> tot;
            for (size_t i = 1; i < ts.size(); i++) tot[names[i]] += (ts[i] - ts[i - 1]) * tsPeriod * 1e-6;
            std::fprintf(stderr, "vk_a2 %s %.3f ms:", idx ? "backward" : "forward", lastMs[idx]);
            for (auto& t : tot) std::fprintf(stderr, " %s %.3f", t.first.c_str(), t.second);
            std::fprintf(stderr, "\n");
        }
    }
};
}

PUBLIC Engine* vk_a2_create(int channels, int frames, int batch, float scale) noexcept {
    try { lastError.clear(); return new Engine(channels, frames, batch, scale); }
    catch (const std::exception& ex) { lastError = ex.what(); return nullptr; }
}
// Why the last failing call failed, or the empty string.
PUBLIC const char* vk_a2_error() { return lastError.c_str(); }
PUBLIC const char* vk_a2_device_name(Engine* e) { return e->deviceName.c_str(); }
PUBLIC void vk_a2_destroy(Engine* e) { delete e; }
PUBLIC size_t vk_a2_count(Engine* e) { return e->count; }
PUBLIC size_t vk_a2_input_length(Engine* e) { return e->L0; }

// weights: batch x count, input: batch x (frames + 6346), output: batch x frames
PUBLIC int vk_a2_forward(Engine* e, const float* weights, const float* input, float* output) noexcept {
    try {
        std::memcpy(e->mapped + e->sW, weights, size_t(e->B) * e->count * 4);
        std::memcpy(e->mapped + e->sIn, input, size_t(e->B) * e->L0 * 4);
        e->run(0);
        std::memcpy(output, e->mapped + e->sOut, size_t(e->B) * e->N * 4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}

// error: batch x frames (dLoss/dOutput), result: batch x count gradients, after vk_a2_forward on the same batch
PUBLIC int vk_a2_backward(Engine* e, const float* error, float* result) noexcept {
    try {
        float* dst = e->mapped + e->sE;
        for (size_t i = 0, n = size_t(e->B) * e->N; i < n; i++) dst[i] = error[i] * e->scale;
        e->run(1);
        std::memcpy(result, e->mapped + e->sG, size_t(e->B) * e->count * 4);
        return 0;
    } catch (const std::exception& ex) { lastError = ex.what(); return -1; }
}

// GPU time of the last forward and backward submissions, in ms
PUBLIC void vk_a2_gpu_ms(Engine* e, double* out) { out[0] = e->lastMs[0]; out[1] = e->lastMs[1]; }
