#include "renderer.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

namespace {
// ACES Filmic tone mapping (clean visual inspection output alongside exact linear FP32 .pfm)
inline float acesChannel(float x) {
    x = std::max(0.0f, x);
    return std::clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);
}
inline uint8_t toSRGB8(float v) {
    v = std::clamp(v, 0.0f, 1.0f);
    float s = (v <= 0.0031308f) ? (12.92f * v) : (1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::clamp(std::lround(s * 255.0f), 0L, 255L));
}

void writePFM(const std::string& path, uint32_t w, uint32_t h, const std::vector<float>& rgb) {
    std::ofstream f(path, std::ios::binary);
    f << "PF\n" << w << " " << h << "\n-1.0\n";
    // Top-to-bottom stored in PFM bottom-to-top order
    for (int y = int(h) - 1; y >= 0; --y) {
        f.write(reinterpret_cast<const char*>(&rgb[size_t(y) * w * 3]), w * 3 * sizeof(float));
    }
}

void writePPM(const std::string& path, uint32_t w, uint32_t h, const std::vector<float>& rgb, float exposure) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << w << " " << h << "\n255\n";
    std::vector<uint8_t> row(w * 3);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = (size_t(y) * w + x) * 3;
            row[x * 3 + 0] = toSRGB8(acesChannel(rgb[idx + 0] * exposure));
            row[x * 3 + 1] = toSRGB8(acesChannel(rgb[idx + 1] * exposure));
            row[x * 3 + 2] = toSRGB8(acesChannel(rgb[idx + 2] * exposure));
        }
        f.write(reinterpret_cast<const char*>(row.data()), row.size());
    }
}

void writeJSON(const std::string& path, const RenderConfig& cfg, const RenderResult& res) {
    std::ofstream f(path);
    f << "{\n";
    f << "  \"gpu\": \"" << res.gpuName << "\",\n";
    f << "  \"scene\": \"" << cfg.scene << "\",\n";
    f << "  \"method\": \"" << cfg.method << "\",\n";
    f << "  \"width\": " << cfg.width << ",\n";
    f << "  \"height\": " << cfg.height << ",\n";
    f << "  \"spp\": " << cfg.spp << ",\n";
    f << "  \"nFwd\": " << cfg.nFwd << ",\n";
    f << "  \"nBack\": " << cfg.nBack << ",\n";
    f << "  \"iters\": " << cfg.iters << ",\n";
    f << "  \"photons\": " << res.actualPhotons << ",\n";
    f << "  \"sppmRadius\": " << cfg.sppmRadius << ",\n";
    f << "  \"seed\": " << cfg.seed << ",\n";
    f << "  \"causticOnly\": " << cfg.causticOnly << ",\n";
    f << "  \"gbufMs\": " << res.gbufMs << ",\n";
    f << "  \"methodMs\": " << res.methodMs << ",\n";
    f << "  \"totalMs\": " << (res.gbufMs + res.methodMs) << ",\n";
    f << "  \"nanCount\": " << res.nanCount << ",\n";
    f << "  \"infCount\": " << res.infCount << ",\n";
    f << "  \"activeFoldPx\": " << res.activeFoldPx << ",\n";
    f << "  \"smsTruncations\": " << res.smsTruncations << ",\n";
    f << "  \"eyeFoldFallbacks\": " << res.eyeFoldFallbacks << ",\n";
    f << "  \"refEyeMisses\": " << res.refEyeMisses << ",\n";
    f << "  \"sppmOverflows\": " << res.sppmOverflows << ",\n";
    f << "  \"meanLuminance\": " << res.meanLuminance << ",\n";
    f << "  \"maxLuminance\": " << res.maxLuminance << "\n";
    f << "}\n";
}
} // namespace

int main(int argc, char** argv) {
    RenderConfig cfg;
    float exposure = 1.0f;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nextStr = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if      (a == "--scene")       cfg.scene       = nextStr();
        else if (a == "--method")      cfg.method      = nextStr();
        else if (a == "--spv")         cfg.spvDir      = nextStr();
        else if (a == "--out")         cfg.outPrefix   = nextStr();
        else if (a == "--width")       cfg.width       = std::stoul(nextStr());
        else if (a == "--height")      cfg.height      = std::stoul(nextStr());
        else if (a == "--spp")         cfg.spp         = std::stoul(nextStr());
        else if (a == "--nfwd")        cfg.nFwd        = std::stoul(nextStr());
        else if (a == "--nback")       cfg.nBack       = std::stoul(nextStr());
        else if (a == "--iters")       cfg.iters       = std::stoul(nextStr());
        else if (a == "--photons")     cfg.photons     = std::stoul(nextStr());
        else if (a == "--radius")      cfg.sppmRadius  = std::stof(nextStr());
        else if (a == "--seed")        cfg.seed        = std::stoul(nextStr());
        else if (a == "--causticOnly") cfg.causticOnly = std::stoul(nextStr());
        else if (a == "--warmup")      cfg.warmup      = std::stoul(nextStr());
        else if (a == "--exposure")    exposure        = std::stof(nextStr());
    }

    DrippiRenderer renderer;
    if (!renderer.init(cfg.spvDir)) return 1;

    SceneData sc = buildScene(cfg.scene, cfg.width, cfg.height);
    if (!renderer.loadScene(sc)) return 2;

    RenderResult res = renderer.render(cfg);
    writePFM(cfg.outPrefix + ".pfm", cfg.width, cfg.height, res.rgbHDR);
    writePPM(cfg.outPrefix + ".ppm", cfg.width, cfg.height, res.rgbHDR, exposure);
    writeJSON(cfg.outPrefix + ".json", cfg, res);

    std::printf("[%s | %s] %ux%u | gbuf=%.3f ms | method=%.3f ms | meanL=%.4f | maxL=%.2f | foldPx=%u | eyeFold=%u | smsTrunc=%u | sppmOvf=%u | NaN=%u Inf=%u\n",
                cfg.scene.c_str(), cfg.method.c_str(), cfg.width, cfg.height,
                res.gbufMs, res.methodMs, res.meanLuminance, res.maxLuminance,
                res.activeFoldPx, res.eyeFoldFallbacks, res.smsTruncations, res.sppmOverflows,
                res.nanCount, res.infCount);

    renderer.shutdown();
    return (res.nanCount == 0 && res.infCount == 0) ? 0 : 3;
}
