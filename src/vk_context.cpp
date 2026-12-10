#include "vk_context.h"
#include <windows.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>

#define LOAD_INST(fn) fn = reinterpret_cast<PFN_##fn>(vkGetInstanceProcAddr(instance, #fn))
#define LOAD_DEV(fn)  fn = reinterpret_cast<PFN_##fn>(vkGetDeviceProcAddr(device, #fn))

bool VkContext::init() {
    m_dll = LoadLibraryA("vulkan-1.dll");
    if (!m_dll) { std::fprintf(stderr, "Failed to load vulkan-1.dll\n"); return false; }
    vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        GetProcAddress(static_cast<HMODULE>(m_dll), "vkGetInstanceProcAddr"));
    vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(vkGetInstanceProcAddr(nullptr, "vkCreateInstance"));

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "DRiPPI Caustics Benchmark";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateInstance failed\n"); return false;
    }

    LOAD_INST(vkDestroyInstance);
    LOAD_INST(vkEnumeratePhysicalDevices);
    LOAD_INST(vkGetPhysicalDeviceProperties);
    LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
    LOAD_INST(vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(vkCreateDevice);
    LOAD_INST(vkGetDeviceProcAddr);

    uint32_t devCount = 0;
    vkEnumeratePhysicalDevices(instance, &devCount, nullptr);
    if (devCount == 0) { std::fprintf(stderr, "No Vulkan devices found\n"); return false; }
    std::vector<VkPhysicalDevice> devs(devCount);
    vkEnumeratePhysicalDevices(instance, &devCount, devs.data());

    // Pick discrete GPU preferentially
    physDev = devs[0];
    for (auto d : devs) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { physDev = d; break; }
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physDev, &props);
    m_deviceName = props.deviceName;
    m_tsPeriodNs = props.limits.timestampPeriod;
    vkGetPhysicalDeviceMemoryProperties(physDev, &m_memProps);

    uint32_t qCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physDev, &qCount, nullptr);
    std::vector<VkQueueFamilyProperties> qProps(qCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physDev, &qCount, qProps.data());
    queueFamily = 0;
    for (uint32_t i = 0; i < qCount; ++i) {
        if (qProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { queueFamily = i; break; }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    const char* exts[] = {
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME
    };

    VkPhysicalDeviceRayQueryFeaturesKHR rqFeat{};
    rqFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    rqFeat.rayQuery = VK_TRUE;

    VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeat{};
    asFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    asFeat.accelerationStructure = VK_TRUE;
    asFeat.pNext = &rqFeat;

    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    v12.bufferDeviceAddress = VK_TRUE;
    v12.scalarBlockLayout = VK_TRUE;
    v12.pNext = &asFeat;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 3;
    dci.ppEnabledExtensionNames = exts;
    dci.pNext = &v12;
    if (vkCreateDevice(physDev, &dci, nullptr, &device) != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateDevice failed (needs Vulkan 1.3 + VK_KHR_ray_query)\n");
        return false;
    }

    LOAD_DEV(vkDestroyDevice);
    LOAD_DEV(vkGetDeviceQueue);
    LOAD_DEV(vkDeviceWaitIdle);
    LOAD_DEV(vkCreateCommandPool);
    LOAD_DEV(vkDestroyCommandPool);
    LOAD_DEV(vkAllocateCommandBuffers);
    LOAD_DEV(vkFreeCommandBuffers);
    LOAD_DEV(vkBeginCommandBuffer);
    LOAD_DEV(vkEndCommandBuffer);
    LOAD_DEV(vkQueueSubmit);
    LOAD_DEV(vkQueueWaitIdle);
    LOAD_DEV(vkCreateBuffer);
    LOAD_DEV(vkDestroyBuffer);
    LOAD_DEV(vkGetBufferMemoryRequirements);
    LOAD_DEV(vkAllocateMemory);
    LOAD_DEV(vkFreeMemory);
    LOAD_DEV(vkBindBufferMemory);
    LOAD_DEV(vkMapMemory);
    LOAD_DEV(vkUnmapMemory);
    LOAD_DEV(vkCmdCopyBuffer);
    LOAD_DEV(vkCmdFillBuffer);
    LOAD_DEV(vkCmdPipelineBarrier);
    LOAD_DEV(vkCreateShaderModule);
    LOAD_DEV(vkDestroyShaderModule);
    LOAD_DEV(vkCreateDescriptorSetLayout);
    LOAD_DEV(vkDestroyDescriptorSetLayout);
    LOAD_DEV(vkCreatePipelineLayout);
    LOAD_DEV(vkDestroyPipelineLayout);
    LOAD_DEV(vkCreateComputePipelines);
    LOAD_DEV(vkDestroyPipeline);
    LOAD_DEV(vkCreateDescriptorPool);
    LOAD_DEV(vkDestroyDescriptorPool);
    LOAD_DEV(vkAllocateDescriptorSets);
    LOAD_DEV(vkUpdateDescriptorSets);
    LOAD_DEV(vkCmdBindPipeline);
    LOAD_DEV(vkCmdBindDescriptorSets);
    LOAD_DEV(vkCmdDispatch);
    LOAD_DEV(vkCmdUpdateBuffer);
    LOAD_DEV(vkCreateQueryPool);
    LOAD_DEV(vkDestroyQueryPool);
    LOAD_DEV(vkCmdResetQueryPool);
    LOAD_DEV(vkCmdWriteTimestamp);
    LOAD_DEV(vkGetQueryPoolResults);
    LOAD_DEV(vkGetBufferDeviceAddress);
    LOAD_DEV(vkCreateAccelerationStructureKHR);
    LOAD_DEV(vkDestroyAccelerationStructureKHR);
    LOAD_DEV(vkGetAccelerationStructureBuildSizesKHR);
    LOAD_DEV(vkCmdBuildAccelerationStructuresKHR);
    LOAD_DEV(vkGetAccelerationStructureDeviceAddressKHR);

    vkGetDeviceQueue(device, queueFamily, 0, &queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = queueFamily;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vkCreateCommandPool(device, &cpci, nullptr, &cmdPool);

    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 4;
    vkCreateQueryPool(device, &qpci, nullptr, &tsPool);
    return true;
}

void VkContext::shutdown() {
    if (device) {
        vkDeviceWaitIdle(device);
        if (tsPool) vkDestroyQueryPool(device, tsPool, nullptr);
        if (cmdPool) vkDestroyCommandPool(device, cmdPool, nullptr);
        vkDestroyDevice(device, nullptr);
        device = VK_NULL_HANDLE;
    }
    if (instance) {
        vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
    }
    if (m_dll) {
        FreeLibrary(static_cast<HMODULE>(m_dll));
        m_dll = nullptr;
    }
}

uint32_t VkContext::findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags props) const {
    for (uint32_t i = 0; i < m_memProps.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) && ((m_memProps.memoryTypes[i].propertyFlags & props) == props))
            return i;
    }
    return 0;
}

VkBufferAlloc VkContext::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                      VkMemoryPropertyFlags props, bool deviceAddr) {
    VkBufferAlloc b{};
    b.size = size;
    if (deviceAddr) usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vkCreateBuffer(device, &bci, nullptr, &b.buf);

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, b.buf, &req);

    VkMemoryAllocateFlagsInfo flags{};
    flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags.flags = deviceAddr ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = findMemoryType(req.memoryTypeBits, props);
    mai.pNext = deviceAddr ? &flags : nullptr;
    vkAllocateMemory(device, &mai, nullptr, &b.mem);
    vkBindBufferMemory(device, b.buf, b.mem, 0);

    if (deviceAddr) {
        VkBufferDeviceAddressInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        ai.buffer = b.buf;
        b.addr = vkGetBufferDeviceAddress(device, &ai);
    }
    if (props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        vkMapMemory(device, b.mem, 0, size, 0, &b.mapped);
    }
    return b;
}

void VkContext::destroyBuffer(VkBufferAlloc& b) {
    if (b.mapped) { vkUnmapMemory(device, b.mem); b.mapped = nullptr; }
    if (b.buf)    { vkDestroyBuffer(device, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
    if (b.mem)    { vkFreeMemory(device, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
    b.addr = 0; b.size = 0;
}

void VkContext::uploadBuffer(VkBufferAlloc& dst, const void* data, VkDeviceSize size) {
    auto stg = createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    std::memcpy(stg.mapped, data, static_cast<size_t>(size));
    VkCommandBuffer cmd = beginOneTime();
    VkBufferCopy cpy{0, 0, size};
    vkCmdCopyBuffer(cmd, stg.buf, dst.buf, 1, &cpy);
    endOneTime(cmd);
    destroyBuffer(stg);
}

void VkContext::downloadBuffer(const VkBufferAlloc& src, void* dst, VkDeviceSize size) {
    auto stg = createBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkCommandBuffer cmd = beginOneTime();
    VkBufferCopy cpy{0, 0, size};
    vkCmdCopyBuffer(cmd, src.buf, stg.buf, 1, &cpy);
    endOneTime(cmd);
    std::memcpy(dst, stg.mapped, static_cast<size_t>(size));
    destroyBuffer(stg);
}

void VkContext::fillBufferZero(VkBufferAlloc& dst) {
    VkCommandBuffer cmd = beginOneTime();
    vkCmdFillBuffer(cmd, dst.buf, 0, dst.size, 0);
    endOneTime(cmd);
}

VkCommandBuffer VkContext::beginOneTime() {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = cmdPool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &ai, &cmd);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    return cmd;
}

void VkContext::endOneTime(VkCommandBuffer cmd) {
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
    vkFreeCommandBuffers(device, cmdPool, 1, &cmd);
}

void VkContext::beginTimed(VkCommandBuffer& cmd) {
    cmd = beginOneTime();
    vkCmdResetQueryPool(cmd, tsPool, 0, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, tsPool, 0);
}

double VkContext::endTimed(VkCommandBuffer cmd) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, 1);
    endOneTime(cmd);
    uint64_t ts[2] = {0, 0};
    vkGetQueryPoolResults(device, tsPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    return double(ts[1] - ts[0]) * double(m_tsPeriodNs) * 1e-6;
}

VkAccelStruct VkContext::buildBLAS(const VkBufferAlloc& vbuf, uint32_t vertCount, uint32_t vertStride,
                                   const VkBufferAlloc& ibuf, uint32_t triCount) {
    VkAccelerationStructureGeometryTrianglesDataKHR tri{};
    tri.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    tri.vertexData.deviceAddress = vbuf.addr;
    tri.vertexStride = vertStride;
    tri.maxVertex = vertCount - 1;
    tri.indexType = VK_INDEX_TYPE_UINT32;
    tri.indexData.deviceAddress = ibuf.addr;

    VkAccelerationStructureGeometryKHR geom{};
    geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    geom.geometry.triangles = tri;

    VkAccelerationStructureBuildGeometryInfoKHR bgi{};
    bgi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bgi.geometryCount = 1;
    bgi.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sizes{};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                            &bgi, &triCount, &sizes);

    VkAccelStruct as{};
    as.storage = createBuffer(sizes.accelerationStructureSize,
                              VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);

    VkAccelerationStructureCreateInfoKHR asci{};
    asci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    asci.buffer = as.storage.buf;
    asci.size = sizes.accelerationStructureSize;
    asci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    vkCreateAccelerationStructureKHR(device, &asci, nullptr, &as.handle);

    auto scratch = createBuffer(sizes.buildScratchSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    bgi.dstAccelerationStructure = as.handle;
    bgi.scratchData.deviceAddress = scratch.addr;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = triCount;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;

    VkCommandBuffer cmd = beginOneTime();
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &bgi, &pRange);
    endOneTime(cmd);
    destroyBuffer(scratch);

    VkAccelerationStructureDeviceAddressInfoKHR dai{};
    dai.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    dai.accelerationStructure = as.handle;
    as.addr = vkGetAccelerationStructureDeviceAddressKHR(device, &dai);
    return as;
}

VkAccelStruct VkContext::buildTLAS(const std::vector<VkAccelerationStructureInstanceKHR>& instances) {
    VkDeviceSize instBytes = sizeof(VkAccelerationStructureInstanceKHR) * instances.size();
    auto instBuf = createBuffer(instBytes,
                                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    uploadBuffer(instBuf, instances.data(), instBytes);

    VkAccelerationStructureGeometryInstancesDataKHR instData{};
    instData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    instData.data.deviceAddress = instBuf.addr;

    VkAccelerationStructureGeometryKHR geom{};
    geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances = instData;

    VkAccelerationStructureBuildGeometryInfoKHR bgi{};
    bgi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bgi.geometryCount = 1;
    bgi.pGeometries = &geom;

    uint32_t count = static_cast<uint32_t>(instances.size());
    VkAccelerationStructureBuildSizesInfoKHR sizes{};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                            &bgi, &count, &sizes);

    VkAccelStruct as{};
    as.storage = createBuffer(sizes.accelerationStructureSize,
                              VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);

    VkAccelerationStructureCreateInfoKHR asci{};
    asci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    asci.buffer = as.storage.buf;
    asci.size = sizes.accelerationStructureSize;
    asci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    vkCreateAccelerationStructureKHR(device, &asci, nullptr, &as.handle);

    auto scratch = createBuffer(sizes.buildScratchSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    bgi.dstAccelerationStructure = as.handle;
    bgi.scratchData.deviceAddress = scratch.addr;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = count;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;

    VkCommandBuffer cmd = beginOneTime();
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &bgi, &pRange);
    endOneTime(cmd);
    destroyBuffer(scratch);
    destroyBuffer(instBuf);
    return as;
}

void VkContext::destroyAccel(VkAccelStruct& as) {
    if (as.handle) { vkDestroyAccelerationStructureKHR(device, as.handle, nullptr); as.handle = VK_NULL_HANDLE; }
    destroyBuffer(as.storage);
    as.addr = 0;
}

VkComputePipe VkContext::createComputePipeline(const std::string& spvPath, const char* entryName, VkPipelineLayout layout) {
    std::ifstream f(spvPath, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "Missing SPIR-V: %s\n", spvPath.c_str()); return {}; }
    size_t sz = static_cast<size_t>(f.tellg());
    std::vector<char> code(sz);
    f.seekg(0); f.read(code.data(), sz);

    VkComputePipe p{};
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = sz;
    smci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    vkCreateShaderModule(device, &smci, nullptr, &p.shader);

    VkComputePipelineCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pci.stage.module = p.shader;
    pci.stage.pName = entryName;
    pci.layout = layout;
    vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &p.pipe);
    return p;
}

void VkContext::destroyPipeline(VkComputePipe& p) {
    if (p.pipe)   { vkDestroyPipeline(device, p.pipe, nullptr); p.pipe = VK_NULL_HANDLE; }
    if (p.shader) { vkDestroyShaderModule(device, p.shader, nullptr); p.shader = VK_NULL_HANDLE; }
}
