#pragma once
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <cstdint>
#include <string>
#include <vector>

struct VkBufferAlloc {
    VkBuffer        buf    = VK_NULL_HANDLE;
    VkDeviceMemory  mem    = VK_NULL_HANDLE;
    VkDeviceAddress addr   = 0;
    VkDeviceSize    size   = 0;
    void*           mapped = nullptr;
};

struct VkAccelStruct {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    VkBufferAlloc              storage;
    VkDeviceAddress            addr   = 0;
};

struct VkComputePipe {
    VkShaderModule  shader = VK_NULL_HANDLE;
    VkPipeline      pipe   = VK_NULL_HANDLE;
};

class VkContext {
public:
    bool init();
    void shutdown();

    uint32_t findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags props) const;
    VkBufferAlloc createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                               VkMemoryPropertyFlags props, bool deviceAddr = false);
    void destroyBuffer(VkBufferAlloc& b);
    void uploadBuffer(VkBufferAlloc& dst, const void* data, VkDeviceSize size);
    void downloadBuffer(const VkBufferAlloc& src, void* dst, VkDeviceSize size);
    void fillBufferZero(VkBufferAlloc& dst);

    VkAccelStruct buildBLAS(const VkBufferAlloc& vbuf, uint32_t vertCount, uint32_t vertStride,
                            const VkBufferAlloc& ibuf, uint32_t triCount);
    VkAccelStruct buildTLAS(const std::vector<VkAccelerationStructureInstanceKHR>& instances);
    void destroyAccel(VkAccelStruct& as);

    VkComputePipe createComputePipeline(const std::string& spvPath, const char* entryName, VkPipelineLayout layout);
    void destroyPipeline(VkComputePipe& p);

    VkCommandBuffer beginOneTime();
    void endOneTime(VkCommandBuffer cmd);

    // Hardware GPU timestamp timing (returns milliseconds)
    void beginTimed(VkCommandBuffer& cmd);
    double endTimed(VkCommandBuffer cmd);

    std::string deviceName() const { return m_deviceName; }
    float timestampPeriodNs() const { return m_tsPeriodNs; }

    VkInstance              instance    = VK_NULL_HANDLE;
    VkPhysicalDevice        physDev     = VK_NULL_HANDLE;
    VkDevice                device      = VK_NULL_HANDLE;
    VkQueue                 queue       = VK_NULL_HANDLE;
    uint32_t                queueFamily = 0;
    VkCommandPool           cmdPool     = VK_NULL_HANDLE;
    VkQueryPool             tsPool      = VK_NULL_HANDLE;

    // Dynamically loaded Vulkan entry points (zero vulkan-1.lib link dependency)
    PFN_vkGetInstanceProcAddr                   vkGetInstanceProcAddr                   = nullptr;
    PFN_vkCreateInstance                        vkCreateInstance                        = nullptr;
    PFN_vkDestroyInstance                       vkDestroyInstance                       = nullptr;
    PFN_vkEnumeratePhysicalDevices              vkEnumeratePhysicalDevices              = nullptr;
    PFN_vkGetPhysicalDeviceProperties           vkGetPhysicalDeviceProperties           = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties     vkGetPhysicalDeviceMemoryProperties     = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkCreateDevice                          vkCreateDevice                          = nullptr;
    PFN_vkGetDeviceProcAddr                     vkGetDeviceProcAddr                     = nullptr;
    PFN_vkDestroyDevice                         vkDestroyDevice                         = nullptr;
    PFN_vkGetDeviceQueue                        vkGetDeviceQueue                        = nullptr;
    PFN_vkDeviceWaitIdle                        vkDeviceWaitIdle                        = nullptr;
    PFN_vkCreateCommandPool                     vkCreateCommandPool                     = nullptr;
    PFN_vkDestroyCommandPool                    vkDestroyCommandPool                    = nullptr;
    PFN_vkAllocateCommandBuffers                vkAllocateCommandBuffers                = nullptr;
    PFN_vkFreeCommandBuffers                    vkFreeCommandBuffers                    = nullptr;
    PFN_vkBeginCommandBuffer                    vkBeginCommandBuffer                    = nullptr;
    PFN_vkEndCommandBuffer                      vkEndCommandBuffer                      = nullptr;
    PFN_vkQueueSubmit                           vkQueueSubmit                           = nullptr;
    PFN_vkQueueWaitIdle                         vkQueueWaitIdle                         = nullptr;
    PFN_vkCreateBuffer                          vkCreateBuffer                          = nullptr;
    PFN_vkDestroyBuffer                         vkDestroyBuffer                         = nullptr;
    PFN_vkGetBufferMemoryRequirements           vkGetBufferMemoryRequirements           = nullptr;
    PFN_vkAllocateMemory                        vkAllocateMemory                        = nullptr;
    PFN_vkFreeMemory                            vkFreeMemory                            = nullptr;
    PFN_vkBindBufferMemory                      vkBindBufferMemory                      = nullptr;
    PFN_vkMapMemory                             vkMapMemory                             = nullptr;
    PFN_vkUnmapMemory                           vkUnmapMemory                           = nullptr;
    PFN_vkCmdCopyBuffer                         vkCmdCopyBuffer                         = nullptr;
    PFN_vkCmdFillBuffer                         vkCmdFillBuffer                         = nullptr;
    PFN_vkCmdUpdateBuffer                       vkCmdUpdateBuffer                       = nullptr;
    PFN_vkCmdPipelineBarrier                    vkCmdPipelineBarrier                    = nullptr;
    PFN_vkCreateShaderModule                    vkCreateShaderModule                    = nullptr;
    PFN_vkDestroyShaderModule                   vkDestroyShaderModule                   = nullptr;
    PFN_vkCreateDescriptorSetLayout             vkCreateDescriptorSetLayout             = nullptr;
    PFN_vkDestroyDescriptorSetLayout            vkDestroyDescriptorSetLayout            = nullptr;
    PFN_vkCreatePipelineLayout                  vkCreatePipelineLayout                  = nullptr;
    PFN_vkDestroyPipelineLayout                 vkDestroyPipelineLayout                 = nullptr;
    PFN_vkCreateComputePipelines                vkCreateComputePipelines                = nullptr;
    PFN_vkDestroyPipeline                       vkDestroyPipeline                       = nullptr;
    PFN_vkCreateDescriptorPool                  vkCreateDescriptorPool                  = nullptr;
    PFN_vkDestroyDescriptorPool                 vkDestroyDescriptorPool                 = nullptr;
    PFN_vkAllocateDescriptorSets                vkAllocateDescriptorSets                = nullptr;
    PFN_vkUpdateDescriptorSets                  vkUpdateDescriptorSets                  = nullptr;
    PFN_vkCmdBindPipeline                       vkCmdBindPipeline                       = nullptr;
    PFN_vkCmdBindDescriptorSets                 vkCmdBindDescriptorSets                 = nullptr;
    PFN_vkCmdDispatch                           vkCmdDispatch                           = nullptr;
    PFN_vkCreateQueryPool                       vkCreateQueryPool                       = nullptr;
    PFN_vkDestroyQueryPool                      vkDestroyQueryPool                      = nullptr;
    PFN_vkCmdResetQueryPool                     vkCmdResetQueryPool                     = nullptr;
    PFN_vkCmdWriteTimestamp                     vkCmdWriteTimestamp                     = nullptr;
    PFN_vkGetQueryPoolResults                   vkGetQueryPoolResults                   = nullptr;
    PFN_vkGetBufferDeviceAddress                vkGetBufferDeviceAddress                = nullptr;
    PFN_vkCreateAccelerationStructureKHR        vkCreateAccelerationStructureKHR        = nullptr;
    PFN_vkDestroyAccelerationStructureKHR       vkDestroyAccelerationStructureKHR       = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR vkGetAccelerationStructureBuildSizesKHR = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR     vkCmdBuildAccelerationStructuresKHR     = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR vkGetAccelerationStructureDeviceAddressKHR = nullptr;

private:
    void*       m_dll = nullptr;
    std::string m_deviceName;
    float       m_tsPeriodNs = 1.0f;
    VkPhysicalDeviceMemoryProperties m_memProps{};
};
