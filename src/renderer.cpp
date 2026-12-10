#include "renderer.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
// Exact Vulkan std430 struct strides matching src/shaders/common.hlsli
constexpr VkDeviceSize EYE_PATCH_STRIDE  = 96;   // EyePatchGPU (std430)
constexpr VkDeviceSize FOLD_DATA_STRIDE  = 144;  // FoldDataGPU (std430)
constexpr VkDeviceSize TILE_SEED_STRIDE  = 288;  // TileSeedGPU (std430: 128 + 128 + 32)
constexpr uint32_t     TILE_SIZE         = 8u;
constexpr uint32_t     MAX_PHOTONS_ALLOC = 1u << 20;
} // namespace

bool DrippiRenderer::init(const std::string& spvDir) {
    if (!m_vk.init()) return false;

    VkDescriptorSetLayoutBinding binds[13]{};
    binds[0]  = {0,  VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t i = 1; i <= 9; ++i)
        binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    binds[10] = {10, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    binds[11] = {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    binds[12] = {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 13;
    dslci.pBindings = binds;
    m_vk.vkCreateDescriptorSetLayout(m_vk.device, &dslci, nullptr, &m_dsLayout);

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &m_dsLayout;
    m_vk.vkCreatePipelineLayout(m_vk.device, &plci, nullptr, &m_pLayout);

    VkDescriptorPoolSize poolSizes[3] = {
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 11},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = poolSizes;
    m_vk.vkCreateDescriptorPool(m_vk.device, &dpci, nullptr, &m_dPool);

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = m_dPool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &m_dsLayout;
    m_vk.vkAllocateDescriptorSets(m_vk.device, &dsai, &m_dSet);

    auto loadP = [&](const char* file, const char* entry) {
        return m_vk.createComputePipeline(spvDir + "/" + file, entry, m_pLayout);
    };
    m_pGbuf             = loadP("sds_gbuf.spv",               "cs_eye_gbuf");
    m_pGbufSimple       = loadP("sds_gbuf_simple.spv",        "cs_eye_gbuf_simple");
    m_pTileSeeds        = loadP("sds_tile_seeds.spv",         "cs_tile_seeds");
    m_pTileClassify     = loadP("sds_tile_classify.spv",      "cs_tile_classify");
    m_pFastTileBuild    = loadP("sds_fast_tile_build.spv",       "cs_fast_tile_build");
    m_pFastTileClassify = loadP("sds_fast_tile_classify.spv",    "cs_fast_tile_classify");
    m_pDrippiFastShade  = loadP("sds_drippi_fast_shade.spv",     "cs_drippi_fast_shade");
    m_pInstTileBuild    = loadP("sds_instant_tile_build.spv",    "cs_instant_tile_build");
    m_pInstTileClassify = loadP("sds_instant_tile_classify.spv", "cs_instant_tile_classify");
    m_pDrippiInstShade  = loadP("sds_drippi_instant_shade.spv",  "cs_drippi_instant_shade");
    m_pSpecPoly         = loadP("sds_specpoly.spv",              "cs_specpoly");
    m_pDrippiFold       = loadP("sds_drippi_fold.spv",        "cs_drippi_fold");
    m_pDrippiDilate     = loadP("sds_drippi_dilate.spv",      "cs_drippi_dilate");
    m_pDrippiShade      = loadP("sds_drippi_shade.spv",       "cs_drippi_shade");
    m_pSMS              = loadP("sds_sms.spv",                "cs_sms");
    m_pSppmClear        = loadP("sds_sppm_clear.spv",         "cs_sppm_clear");
    m_pSppmSplat        = loadP("sds_sppm_splat.spv",         "cs_sppm_splat");
    m_pSppmGather       = loadP("sds_sppm_gather.spv",        "cs_sppm_gather");
    m_pLtSd             = loadP("sds_lt_sd.spv",              "cs_lt_sd");
    m_pLtResolve        = loadP("sds_lt_resolve.spv",         "cs_lt_resolve");
    m_pFwdRef           = loadP("sds_fwd_quad_ref.spv",       "cs_fwd_quad_ref");

    // Validate ALL 21 compute pipelines
    for (auto* p : {&m_pGbuf, &m_pGbufSimple, &m_pTileSeeds, &m_pTileClassify,
                    &m_pFastTileBuild, &m_pFastTileClassify, &m_pDrippiFastShade,
                    &m_pInstTileBuild, &m_pInstTileClassify, &m_pDrippiInstShade,
                    &m_pSpecPoly, &m_pDrippiFold, &m_pDrippiDilate, &m_pDrippiShade,
                    &m_pSMS, &m_pSppmClear, &m_pSppmSplat, &m_pSppmGather,
                    &m_pLtSd, &m_pLtResolve, &m_pFwdRef}) {
        if (!p->pipe) {
            std::fprintf(stderr, "Failed to load one or more SPIR-V compute pipelines from %s\n", spvDir.c_str());
            return false;
        }
    }

    m_uboBuf = m_vk.createBuffer(sizeof(SceneParamsGPU),
                                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    m_diagBuf = m_vk.createBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    return true;
}

void DrippiRenderer::unloadScene() {
    if (!m_vk.device) return;
    m_vk.vkDeviceWaitIdle(m_vk.device);
    m_vk.destroyAccel(m_tlas);
    for (auto& b : m_blases) m_vk.destroyAccel(b);
    m_blases.clear();
    m_vk.destroyBuffer(m_vBuf);
    m_vk.destroyBuffer(m_tBuf);
    m_vk.destroyBuffer(m_mBuf);
    m_vk.destroyBuffer(m_eyeBuf);
    m_vk.destroyBuffer(m_foldBuf);
    m_vk.destroyBuffer(m_foldBufOut);
    m_vk.destroyBuffer(m_tileBuf);
    m_vk.destroyBuffer(m_outBuf);
    m_vk.destroyBuffer(m_auxA);
    m_vk.destroyBuffer(m_auxB);
}

void DrippiRenderer::shutdown() {
    unloadScene();
    m_vk.destroyBuffer(m_uboBuf);
    m_vk.destroyBuffer(m_diagBuf);
    for (auto* p : {&m_pGbuf, &m_pGbufSimple, &m_pTileSeeds, &m_pTileClassify,
                    &m_pFastTileBuild, &m_pFastTileClassify, &m_pDrippiFastShade,
                    &m_pInstTileBuild, &m_pInstTileClassify, &m_pDrippiInstShade,
                    &m_pSpecPoly, &m_pDrippiFold, &m_pDrippiDilate, &m_pDrippiShade,
                    &m_pSMS, &m_pSppmClear, &m_pSppmSplat, &m_pSppmGather,
                    &m_pLtSd, &m_pLtResolve, &m_pFwdRef}) {
        m_vk.destroyPipeline(*p);
    }
    if (m_dPool)    { m_vk.vkDestroyDescriptorPool(m_vk.device, m_dPool, nullptr); m_dPool = VK_NULL_HANDLE; }
    if (m_pLayout)  { m_vk.vkDestroyPipelineLayout(m_vk.device, m_pLayout, nullptr); m_pLayout = VK_NULL_HANDLE; }
    if (m_dsLayout) { m_vk.vkDestroyDescriptorSetLayout(m_vk.device, m_dsLayout, nullptr); m_dsLayout = VK_NULL_HANDLE; }
    m_vk.shutdown();
}

void DrippiRenderer::barrierCompute(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT  | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT;
    m_vk.vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

bool DrippiRenderer::loadScene(const SceneData& sc) {
    unloadScene();
    m_scene = sc;

    m_vBuf = m_vk.createBuffer(sc.verts.size() * sizeof(VertexGPU),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    m_vk.uploadBuffer(m_vBuf, sc.verts.data(), m_vBuf.size);

    m_tBuf = m_vk.createBuffer(sc.tris.size() * sizeof(Uint4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    m_vk.uploadBuffer(m_tBuf, sc.tris.data(), m_tBuf.size);

    m_mBuf = m_vk.createBuffer(sc.mats.size() * sizeof(MaterialGPU),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    m_vk.uploadBuffer(m_mBuf, sc.mats.data(), m_mBuf.size);

    std::vector<VkAccelerationStructureInstanceKHR> instances;
    for (const auto& ch : sc.chunks) {
        std::vector<uint32_t> idx3(ch.triCount * 3);
        for (uint32_t t = 0; t < ch.triCount; ++t) {
            const auto& tri = sc.tris[ch.triOffset + t];
            idx3[t * 3 + 0] = tri.x;
            idx3[t * 3 + 1] = tri.y;
            idx3[t * 3 + 2] = tri.z;
        }
        auto ibuf = m_vk.createBuffer(idx3.size() * sizeof(uint32_t),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        m_vk.uploadBuffer(ibuf, idx3.data(), ibuf.size);

        VkAccelStruct blas = m_vk.buildBLAS(m_vBuf, uint32_t(sc.verts.size()), sizeof(VertexGPU), ibuf, ch.triCount);
        m_vk.destroyBuffer(ibuf);
        m_blases.push_back(blas);

        VkAccelerationStructureInstanceKHR inst{};
        inst.transform.matrix[0][0] = 1.0f;
        inst.transform.matrix[1][1] = 1.0f;
        inst.transform.matrix[2][2] = 1.0f;
        inst.instanceCustomIndex = ch.triOffset;
        inst.mask = ch.mask;
        inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        inst.accelerationStructureReference = blas.addr;
        instances.push_back(inst);
    }
    m_tlas = m_vk.buildTLAS(instances);

    uint64_t nPix = uint64_t(sc.params.width) * uint64_t(sc.params.height);
    uint64_t tilesW = (uint64_t(sc.params.width)  + TILE_SIZE - 1u) / TILE_SIZE;
    uint64_t tilesH = (uint64_t(sc.params.height) + TILE_SIZE - 1u) / TILE_SIZE;
    uint64_t nTiles = tilesW * tilesH;

    uint64_t fTilesW = (uint64_t(sc.params.width)  + 7u) / 8u;
    uint64_t fTilesH = (uint64_t(sc.params.height) + 7u) / 8u;
    uint64_t foldCount = std::max<uint64_t>(nPix, 2u * fTilesW * fTilesH);
    m_eyeBuf     = m_vk.createBuffer(nPix * EYE_PATCH_STRIDE, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    m_foldBuf    = m_vk.createBuffer(foldCount * FOLD_DATA_STRIDE, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    m_foldBufOut = m_vk.createBuffer(nPix * FOLD_DATA_STRIDE, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    m_tileBuf    = m_vk.createBuffer(nTiles * TILE_SEED_STRIDE, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    m_outBuf     = m_vk.createBuffer(nPix * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    // m_auxA holds either (nPix * 3) atomic RGB slots OR (hashSize + 1 + MAX_PHOTONS_ALLOC) 1-based SPPM linked list ([B12]!)
    uint64_t auxACount = std::max<uint64_t>(nPix * 3 + 16, uint64_t(sc.params.hashSize) + 16 + MAX_PHOTONS_ALLOC);
    m_auxA = m_vk.createBuffer(auxACount * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    m_auxB = m_vk.createBuffer(uint64_t(MAX_PHOTONS_ALLOC) * 2 * 16,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    updateDescriptors();
    return true;
}

void DrippiRenderer::updateDescriptors() {
    VkWriteDescriptorSetAccelerationStructureKHR asInfo{};
    asInfo.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    asInfo.accelerationStructureCount = 1;
    asInfo.pAccelerationStructures = &m_tlas.handle;

    VkDescriptorBufferInfo bufs[12] = {
        {m_vBuf.buf,       0, VK_WHOLE_SIZE}, // 1
        {m_tBuf.buf,       0, VK_WHOLE_SIZE}, // 2
        {m_mBuf.buf,       0, VK_WHOLE_SIZE}, // 3
        {m_eyeBuf.buf,     0, VK_WHOLE_SIZE}, // 4
        {m_foldBuf.buf,    0, VK_WHOLE_SIZE}, // 5
        {m_outBuf.buf,     0, VK_WHOLE_SIZE}, // 6
        {m_diagBuf.buf,    0, VK_WHOLE_SIZE}, // 7
        {m_auxA.buf,       0, VK_WHOLE_SIZE}, // 8
        {m_auxB.buf,       0, VK_WHOLE_SIZE}, // 9
        {m_uboBuf.buf,     0, VK_WHOLE_SIZE}, // 10
        {m_tileBuf.buf,    0, VK_WHOLE_SIZE}, // 11
        {m_foldBufOut.buf, 0, VK_WHOLE_SIZE}  // 12
    };

    VkWriteDescriptorSet writes[13]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = m_dSet;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    writes[0].pNext = &asInfo;

    for (uint32_t i = 1; i <= 9; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = m_dSet;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &bufs[i - 1];
    }
    writes[10].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[10].dstSet = m_dSet;
    writes[10].dstBinding = 10;
    writes[10].descriptorCount = 1;
    writes[10].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[10].pBufferInfo = &bufs[9];

    for (uint32_t i = 11; i <= 12; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = m_dSet;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &bufs[i - 1];
    }

    m_vk.vkUpdateDescriptorSets(m_vk.device, 13, writes, 0, nullptr);
}

RenderResult DrippiRenderer::render(const RenderConfig& cfg) {
    RenderResult res{};
    res.gpuName = m_vk.deviceName();

    SceneParamsGPU p = m_scene.params;
    p.spp         = cfg.spp;
    p.nFwd        = cfg.nFwd;
    p.nBack       = cfg.nBack;
    p.seed        = cfg.seed;
    p.causticOnly = cfg.causticOnly;
    if      (cfg.method == "drippi_gen")   p.mode = 0u;
    else if (cfg.method == "drippi_adapt") p.mode = 1u;
    else if (cfg.method == "specpoly")     p.mode = 2u;
    else if (cfg.method == "sms")          p.mode = 3u;
    else if (cfg.method == "sppm")         p.mode = 4u;
    else if (cfg.method == "lt")           p.mode = 5u;
    else if (cfg.method == "ref")              p.mode = 6u;
    else if (cfg.method == "drippi_fast")      p.mode = 7u;
    else if (cfg.method == "drippi_ultrafast") p.mode = 8u;
    else if (cfg.method == "drippi_instant")   p.mode = 9u;
    else {
        // Never silently default unknown methods ([M11]!)
        std::fprintf(stderr, "FATAL: Unknown --method '%s'\n", cfg.method.c_str());
        std::abort();
    }

    // Clamp only SPPM to MAX_PHOTONS_ALLOC; record exact actualPhotons ([M8]!)
    uint32_t photonsPerIter = (p.mode == 4u) ? std::min(cfg.photons, MAX_PHOTONS_ALLOC) : cfg.photons;
    uint32_t side = std::max(1u, uint32_t(std::floor(std::sqrt(double(photonsPerIter)))));
    if (p.mode == 4u || p.mode == 5u || p.mode == 6u) photonsPerIter = side * side;
    res.actualPhotons = photonsPerIter;

    p.sppmParams = {cfg.sppmRadius, float(cfg.iters), 0.0f, float(photonsPerIter)};
    std::memcpy(m_uboBuf.mapped, &p, sizeof(p));

    uint32_t gx = (p.width  + 7u) / 8u;
    uint32_t gy = (p.height + 7u) / 8u;
    uint32_t tilesW  = (p.width  + TILE_SIZE - 1u) / TILE_SIZE;
    uint32_t tilesH  = (p.height + TILE_SIZE - 1u) / TILE_SIZE;
    uint32_t tgx     = (tilesW + 7u) / 8u;
    uint32_t tgy     = (tilesH + 7u) / 8u;
    uint32_t fTilesW = (p.width  + 7u) / 8u;
    uint32_t fTilesH = (p.height + 7u) / 8u;
    uint32_t ftgx    = (fTilesW + 7u) / 8u;
    uint32_t ftgy    = (fTilesH + 7u) / 8u;

    auto dispatchPipe = [&](VkCommandBuffer cmd, VkPipeline pipe, uint32_t dx, uint32_t dy) {
        m_vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        m_vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pLayout, 0, 1, &m_dSet, 0, nullptr);
        m_vk.vkCmdDispatch(cmd, dx, dy, 1);
    };

    // 1. Primary Eye G-Buffer pass:
    //    - SMS/SPPM/LT only need a 1-ray primary G-buffer (cs_eye_gbuf_simple)
    //    - DRiPPI/SpecPoly*/Ref use the 5-ray EyePatch G-buffer (cs_eye_gbuf)
    //    - When warmup is enabled, spin a brief ~15 ms GPU P0 boost-clock stabilizer first!
    bool useSimpleGbuf = (p.mode == 3u || p.mode == 4u || p.mode == 5u);
    VkPipeline gbufPipe = useSimpleGbuf ? m_pGbufSimple.pipe : m_pGbuf.pipe;

    if (cfg.warmup && p.mode != 6u) {
        m_vk.fillBufferZero(m_diagBuf);
        VkCommandBuffer cw = m_vk.beginOneTime();
        for (uint32_t w = 0; w < 120u; ++w) {
            dispatchPipe(cw, gbufPipe, gx, gy);
            barrierCompute(cw);
        }
        m_vk.endOneTime(cw);
    }
    m_vk.fillBufferZero(m_diagBuf);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    m_vk.beginTimed(cmd);
    dispatchPipe(cmd, gbufPipe, gx, gy);
    res.gbufMs = m_vk.endTimed(cmd);

    uint32_t gbufDiag[16]{};
    m_vk.downloadBuffer(m_diagBuf, gbufDiag, sizeof(gbufDiag));
    res.eyeFoldFallbacks = gbufDiag[5];

    auto barrierComputeToTransfer = [&](VkCommandBuffer c) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        m_vk.vkCmdPipelineBarrier(c,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    };

    const bool smoothMesh = (p.camRight.w > 0.5f);

    // 2. Method Execution (timed via hardware GPU timestamps; ALL helper passes timed fairly!)
    auto runOnce = [&](bool measure) -> double {
        m_vk.fillBufferZero(m_diagBuf);
        if (p.mode == 4u) {
            // World-Space SPPM (batched up to 32 iters per command buffer via vkCmdUpdateBuffer -> zero queue stalls!)
            double totalMs = 0.0;
            const float alpha = 0.6666667f;
            const uint32_t BATCH = 32u;
            for (uint32_t it0 = 0; it0 < cfg.iters; it0 += BATCH) {
                uint32_t itEnd = std::min(cfg.iters, it0 + BATCH);
                VkCommandBuffer c = VK_NULL_HANDLE;
                if (measure) m_vk.beginTimed(c); else c = m_vk.beginOneTime();
                for (uint32_t it = it0; it < itEnd; ++it) {
                    if (it > it0) barrierComputeToTransfer(c);
                    float rK = cfg.sppmRadius * std::pow(float(it + 1u), 0.5f * (alpha - 1.0f));
                    Float4 sp = {rK, alpha, float(it), float(photonsPerIter)};
                    m_vk.vkCmdUpdateBuffer(c, m_uboBuf.buf, offsetof(SceneParamsGPU, sppmParams), sizeof(Float4), &sp);
                    barrierCompute(c);
                    dispatchPipe(c, m_pSppmClear.pipe, (p.hashSize + 256u) / 256u, 1u);
                    barrierCompute(c);
                    dispatchPipe(c, m_pSppmSplat.pipe, (photonsPerIter + 255u) / 256u, 1u);
                    barrierCompute(c);
                    dispatchPipe(c, m_pSppmGather.pipe, gx, gy);
                }
                if (measure) totalMs += m_vk.endTimed(c); else m_vk.endOneTime(c);
            }
            return totalMs;
        } else if (p.mode == 5u || p.mode == 6u) {
            // Global Light Tracing (SD) or Double-Entry Forward SDS Reference (batched 32 iters/cmdbuf)
            m_vk.fillBufferZero(m_auxA);
            double totalMs = 0.0;
            VkPipeline splatPipe = (p.mode == 5u) ? m_pLtSd.pipe : m_pFwdRef.pipe;
            const uint32_t BATCH = 32u;
            for (uint32_t it0 = 0; it0 < cfg.iters; it0 += BATCH) {
                uint32_t itEnd = std::min(cfg.iters, it0 + BATCH);
                VkCommandBuffer c = VK_NULL_HANDLE;
                if (measure) m_vk.beginTimed(c); else c = m_vk.beginOneTime();
                for (uint32_t it = it0; it < itEnd; ++it) {
                    if (it > it0) barrierComputeToTransfer(c);
                    Float4 sp = {0.0f, float(cfg.iters), float(it), float(photonsPerIter)};
                    m_vk.vkCmdUpdateBuffer(c, m_uboBuf.buf, offsetof(SceneParamsGPU, sppmParams), sizeof(Float4), &sp);
                    barrierCompute(c);
                    dispatchPipe(c, splatPipe, (photonsPerIter + 255u) / 256u, 1u);
                    barrierCompute(c);
                    dispatchPipe(c, m_pLtResolve.pipe, gx, gy);
                }
                if (measure) totalMs += m_vk.endTimed(c); else m_vk.endOneTime(c);
            }
            return totalMs;
        } else {
            VkCommandBuffer c = VK_NULL_HANDLE;
            if (measure) m_vk.beginTimed(c); else c = m_vk.beginOneTime();
            if (p.mode == 0u || p.mode == 1u) {
                // Full DRiPPI-General / DRiPPI-Adaptive (skip dead tile prepass on coarse C0 meshes!)
                if (smoothMesh) {
                    dispatchPipe(c, m_pTileSeeds.pipe, tgx, tgy);
                    barrierCompute(c);
                    dispatchPipe(c, m_pTileClassify.pipe, tgx, tgy);
                    barrierCompute(c);
                }
                dispatchPipe(c, m_pDrippiFold.pipe, gx, gy);
                barrierCompute(c);
                dispatchPipe(c, m_pDrippiDilate.pipe, gx, gy);
                barrierCompute(c);
                dispatchPipe(c, m_pDrippiShade.pipe, gx, gy);
            } else if (p.mode == 7u || p.mode == 8u) {
                // 3-pass DRiPPI-Fast & DRiPPI-UltraFast (8x8 tile fold snap)
                dispatchPipe(c, m_pFastTileBuild.pipe, ftgx, ftgy);
                barrierCompute(c);
                dispatchPipe(c, m_pFastTileClassify.pipe, ftgx, ftgy);
                barrierCompute(c);
                dispatchPipe(c, m_pDrippiFastShade.pipe, gx, gy);
            } else if (p.mode == 9u) {
                // 3-pass DRiPPI-Instant negative ablation (0-ray Pass-3 analytical fold quadrature)
                dispatchPipe(c, m_pInstTileBuild.pipe, ftgx, ftgy);
                barrierCompute(c);
                dispatchPipe(c, m_pInstTileClassify.pipe, ftgx, ftgy);
                barrierCompute(c);
                dispatchPipe(c, m_pDrippiInstShade.pipe, gx, gy);
            } else if (p.mode == 2u) {
                // Fair 8x8 tile-assisted SpecPoly* (skip dead tile prepass on coarse C0 meshes!)
                if (smoothMesh) {
                    dispatchPipe(c, m_pTileSeeds.pipe, tgx, tgy);
                    barrierCompute(c);
                    dispatchPipe(c, m_pTileClassify.pipe, tgx, tgy);
                    barrierCompute(c);
                }
                dispatchPipe(c, m_pSpecPoly.pipe, gx, gy);
            } else if (p.mode == 3u) {
                dispatchPipe(c, m_pSMS.pipe, gx, gy);
            }
            if (measure) return m_vk.endTimed(c);
            m_vk.endOneTime(c);
            return 0.0;
        }
    };

    if (cfg.warmup && p.mode != 6u) runOnce(false);
    res.methodMs = runOnce(true);

    // 3. Readback linear HDR image + diagnostic counters
    uint32_t diag[16]{};
    m_vk.downloadBuffer(m_diagBuf, diag, sizeof(diag));
    res.nanCount       = diag[0];
    res.infCount       = diag[1];
    res.activeFoldPx   = diag[2];
    res.smsTruncations = diag[4];
    res.refEyeMisses   = diag[6];
    res.sppmOverflows  = diag[7];

    uint64_t nPix = uint64_t(p.width) * uint64_t(p.height);
    std::vector<float> rgba(nPix * 4);
    m_vk.downloadBuffer(m_outBuf, rgba.data(), nPix * 16);
    res.rgbHDR.resize(nPix * 3);
    double sumL = 0.0, maxL = 0.0;
    for (uint64_t i = 0; i < nPix; ++i) {
        float r = rgba[i * 4 + 0];
        float g = rgba[i * 4 + 1];
        float b = rgba[i * 4 + 2];
        res.rgbHDR[i * 3 + 0] = r;
        res.rgbHDR[i * 3 + 1] = g;
        res.rgbHDR[i * 3 + 2] = b;
        double lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sumL += lum;
        if (lum > maxL) maxL = lum;
    }
    res.meanLuminance = sumL / double(nPix);
    res.maxLuminance  = maxL;
    return res;
}
