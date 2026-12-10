#pragma once
#include "vk_context.h"
#include "scene_builder.h"
#include <string>
#include <vector>

struct RenderConfig {
    std::string scene       = "pool_sds";
    std::string method      = "drippi_gen"; // drippi_ultrafast, drippi_fast, drippi_gen, drippi_adapt, specpoly, sms, sppm, lt, ref
    std::string spvDir      = "build/spv";
    std::string outPrefix   = "out";
    uint32_t    width       = 512;
    uint32_t    height      = 512;
    uint32_t    spp         = 16;
    uint32_t    nFwd        = 16;
    uint32_t    nBack       = 2;
    uint32_t    iters       = 16;           // SPPM/LT/Ref iterations
    uint32_t    photons     = 262144;       // photons per iteration
    float       sppmRadius  = 0.030f;
    uint32_t    seed        = 42;
    uint32_t    causticOnly = 0;
    uint32_t    warmup      = 1;
};

struct RenderResult {
    std::string        gpuName;
    double             gbufMs           = 0.0;
    double             methodMs         = 0.0;
    uint32_t           actualPhotons    = 0;
    uint32_t           nanCount         = 0;
    uint32_t           infCount         = 0;
    uint32_t           activeFoldPx     = 0;
    uint32_t           smsTruncations   = 0;
    uint32_t           eyeFoldFallbacks = 0;
    uint32_t           refEyeMisses     = 0;
    uint32_t           sppmOverflows    = 0;
    double             meanLuminance    = 0.0;
    double             maxLuminance     = 0.0;
    std::vector<float> rgbHDR;          // 3 * W * H linear FP32 RGB
};

class DrippiRenderer {
public:
    bool init(const std::string& spvDir);
    void shutdown();

    bool loadScene(const SceneData& sc);
    void unloadScene();

    RenderResult render(const RenderConfig& cfg);

private:
    VkContext m_vk;
    VkDescriptorSetLayout m_dsLayout = VK_NULL_HANDLE;
    VkPipelineLayout      m_pLayout  = VK_NULL_HANDLE;
    VkDescriptorPool      m_dPool    = VK_NULL_HANDLE;
    VkDescriptorSet       m_dSet     = VK_NULL_HANDLE;

    VkComputePipe m_pGbuf;
    VkComputePipe m_pGbufSimple;
    VkComputePipe m_pTileSeeds;
    VkComputePipe m_pTileClassify;
    VkComputePipe m_pFastTileBuild;
    VkComputePipe m_pFastTileClassify;
    VkComputePipe m_pDrippiFastShade;
    VkComputePipe m_pInstTileBuild;
    VkComputePipe m_pInstTileClassify;
    VkComputePipe m_pDrippiInstShade;
    VkComputePipe m_pSpecPoly;
    VkComputePipe m_pDrippiFold;
    VkComputePipe m_pDrippiDilate;
    VkComputePipe m_pDrippiShade;
    VkComputePipe m_pSMS;
    VkComputePipe m_pSppmClear;
    VkComputePipe m_pSppmSplat;
    VkComputePipe m_pSppmGather;
    VkComputePipe m_pLtSd;
    VkComputePipe m_pLtResolve;
    VkComputePipe m_pFwdRef;

    SceneData                  m_scene;
    std::vector<VkAccelStruct> m_blases;
    VkAccelStruct              m_tlas;
    VkBufferAlloc              m_vBuf, m_tBuf, m_mBuf;
    VkBufferAlloc              m_eyeBuf, m_foldBuf, m_foldBufOut, m_tileBuf, m_outBuf, m_diagBuf;
    VkBufferAlloc              m_auxA, m_auxB, m_uboBuf;

    void barrierCompute(VkCommandBuffer cmd);
    void updateDescriptors();
};
