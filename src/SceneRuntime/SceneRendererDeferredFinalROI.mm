// SceneRendererDeferredFinalROI.mm - deferred-final ROI state, planning, and readback owner.
#import "SceneRendererDeferredFinalROI.h"
#import "SceneRendererFrameContext.h"

#import <Foundation/Foundation.h>

#include "DeferredFinalRoiMath.h"
#include "SceneRendererHelpers.h"
#include "WallpaperEngine/Logging/Log.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

namespace SceneRuntime {

struct DeferredFinalLocalRoiState {
    bool valid = false;
    bool useful = false;
    bool probePending = false;
    uint64_t frames = 0;
    uint64_t lastProbeFrame = 0;
    uint64_t nextProbeFrame = 0;
    uint32_t uselessProbeStreak = 0;
    uint32_t stableUsefulProbeStreak = 0;
    uint32_t movingUsefulProbeStreak = 0;
    uint64_t usefulProbeInterval = 0;
    double lastUsefulMotion = 0.0;
    double lastProbeRatio = 1.0;
    int width = 0;
    int height = 0;
    MTLScissorRect scissor{0, 0, 0, 0};
};

static std::unordered_map<std::string, DeferredFinalLocalRoiState> s_imageObjDeferredFinalLocalRoi;
static std::mutex s_imageObjDeferredFinalLocalRoiMutex;
static std::mutex s_imageObjDeferredFinalLocalRoiPipelineMutex;

struct DeferredFinalLocalRoiTileBounds {
    uint32_t minX = 0;
    uint32_t minY = 0;
    uint32_t maxX = 0;
    uint32_t maxY = 0;
};

struct DeferredFinalLocalRoiGpuParams {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t threshold = 0;
    uint32_t tilesX = 0;
};

struct DeferredFinalLocalRoiResolvedBounds {
    bool found = false;
    bool useful = false;
    MTLScissorRect rect{0, 0, 0, 0};
    double ratio = 1.0;
};

struct DeferredFinalLocalRoiProbeRect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
    bool partial = false;
};

struct DeferredFinalLocalRoiPublishInfo {
    uint32_t uselessProbeStreak = 0;
    uint32_t stableUsefulProbeStreak = 0;
    uint32_t movingUsefulProbeStreak = 0;
    uint64_t nextProbeFrame = 0;
    uint64_t backoffFrames = 0;
    uint64_t usefulProbeInterval = 0;
    double usefulMotion = 0.0;
};

// deferredFinalLocalRoiBackoffFrames / deferredFinalLocalRoiScissorMotion /
// deferredFinalLocalRoiUsefulInterval now live in DeferredFinalRoiMath.h (included above).

static DeferredFinalLocalRoiResolvedBounds resolveDeferredFinalLocalRoiBounds(
    int width,
    int height,
    int minX,
    int minY,
    int maxX,
    int maxY,
    int guardPx,
    float maxUsefulRatio) {
    DeferredFinalLocalRoiResolvedBounds out;
    out.found = maxX >= minX && maxY >= minY;
    out.rect = MTLScissorRect{0, 0,
                              (NSUInteger)std::max(1, width),
                              (NSUInteger)std::max(1, height)};
    if (!out.found) return out;

    const int x0 = std::max(0, minX - guardPx);
    const int y0 = std::max(0, minY - guardPx);
    const int x1 = std::min(width, maxX + 1 + guardPx);
    const int y1 = std::min(height, maxY + 1 + guardPx);
    out.rect = MTLScissorRect{
        (NSUInteger)x0,
        (NSUInteger)y0,
        (NSUInteger)std::max(1, x1 - x0),
        (NSUInteger)std::max(1, y1 - y0),
    };
    out.ratio = (double)out.rect.width * (double)out.rect.height /
                std::max(1.0, (double)width * (double)height);
    out.useful = out.ratio < (double)maxUsefulRatio &&
                 !(out.rect.x == 0 && out.rect.y == 0 &&
                   out.rect.width == (NSUInteger)width &&
                   out.rect.height == (NSUInteger)height);
    return out;
}

static DeferredFinalLocalRoiPublishInfo publishDeferredFinalLocalRoiBounds(
    const std::string& roiKey,
    int width,
    int height,
    const DeferredFinalLocalRoiResolvedBounds& resolved,
    int baseProbeInterval,
    int maxBackoffFrames,
    int minUsefulProbeInterval,
    int warmupUsefulProbeInterval,
    double motionThreshold) {
    DeferredFinalLocalRoiPublishInfo info;
    std::lock_guard<std::mutex> lock(s_imageObjDeferredFinalLocalRoiMutex);
    auto& state = s_imageObjDeferredFinalLocalRoi[roiKey];
    const bool hadPreviousUseful =
        state.valid && state.useful && state.width == width && state.height == height;
    const MTLScissorRect previousScissor = state.scissor;

    state.probePending = false;
    state.width = width;
    state.height = height;
    state.valid = true;
    state.useful = resolved.found && resolved.useful;
    state.scissor = resolved.rect;
    state.lastProbeRatio = resolved.ratio;
    if (state.useful) {
        const double motion = hadPreviousUseful
            ? deferredFinalLocalRoiScissorMotion(previousScissor, resolved.rect, width, height)
            : 0.0;
        const bool moving = hadPreviousUseful && motion > motionThreshold;
        if (moving) {
            state.movingUsefulProbeStreak = std::min<uint32_t>(state.movingUsefulProbeStreak + 1u, 32u);
            state.stableUsefulProbeStreak = 0;
        } else {
            state.stableUsefulProbeStreak = std::min<uint32_t>(state.stableUsefulProbeStreak + 1u, 32u);
            state.movingUsefulProbeStreak = 0;
        }
        state.usefulProbeInterval = deferredFinalLocalRoiUsefulInterval(
            hadPreviousUseful, moving,
            state.stableUsefulProbeStreak,
            state.movingUsefulProbeStreak,
            baseProbeInterval,
            minUsefulProbeInterval,
            warmupUsefulProbeInterval);
        state.lastUsefulMotion = motion;
        state.uselessProbeStreak = 0;
        state.nextProbeFrame = 0;
    } else {
        state.uselessProbeStreak = std::min<uint32_t>(state.uselessProbeStreak + 1u, 32u);
        state.stableUsefulProbeStreak = 0;
        state.movingUsefulProbeStreak = 0;
        state.usefulProbeInterval = 0;
        state.lastUsefulMotion = 0.0;
        const uint64_t backoffFrames = deferredFinalLocalRoiBackoffFrames(
            state.uselessProbeStreak, baseProbeInterval, maxBackoffFrames);
        state.nextProbeFrame = state.frames + backoffFrames;
        info.backoffFrames = backoffFrames;
    }
    info.uselessProbeStreak = state.uselessProbeStreak;
    info.stableUsefulProbeStreak = state.stableUsefulProbeStreak;
    info.movingUsefulProbeStreak = state.movingUsefulProbeStreak;
    info.nextProbeFrame = state.nextProbeFrame;
    info.usefulProbeInterval = state.usefulProbeInterval;
    info.usefulMotion = state.lastUsefulMotion;
    return info;
}

static void invalidateDeferredFinalLocalRoiForReprobe(const std::string& roiKey) {
    std::lock_guard<std::mutex> lock(s_imageObjDeferredFinalLocalRoiMutex);
    auto& state = s_imageObjDeferredFinalLocalRoi[roiKey];
    state.probePending = false;
    state.valid = false;
    state.useful = false;
    state.nextProbeFrame = 0;
    state.usefulProbeInterval = 0;
}

static id<MTLComputePipelineState> deferredFinalLocalRoiTilePipeline(id<MTLDevice> device) {
    if (!device) return nil;

    std::lock_guard<std::mutex> lock(s_imageObjDeferredFinalLocalRoiPipelineMutex);
    static id<MTLDevice> s_device = nil;
    static id<MTLComputePipelineState> s_pipeline = nil;
    static bool s_compileFailed = false;

    if (s_pipeline && s_device == device) return s_pipeline;
    if (s_device != device) {
        s_device = device;
        s_pipeline = nil;
        s_compileFailed = false;
    }
    if (s_compileFailed) return nil;

    static const char* kMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct RoiParams {
    uint width;
    uint height;
    uint threshold;
    uint tilesX;
};

struct RoiTileBounds {
    uint minX;
    uint minY;
    uint maxX;
    uint maxY;
};

kernel void we_deferred_final_roi_tile_bounds(texture2d<float, access::read> src [[texture(0)]],
                                              device RoiTileBounds* outBounds [[buffer(0)]],
                                              constant RoiParams& p [[buffer(1)]],
                                              uint2 tid [[thread_position_in_threadgroup]],
                                              uint2 tgid [[threadgroup_position_in_grid]],
                                              uint2 tgSize [[threads_per_threadgroup]]) {
    threadgroup atomic_uint minX;
    threadgroup atomic_uint minY;
    threadgroup atomic_uint maxX;
    threadgroup atomic_uint maxY;
    threadgroup atomic_uint found;

    if (tid.x == 0 && tid.y == 0) {
        atomic_store_explicit(&minX, p.width, memory_order_relaxed);
        atomic_store_explicit(&minY, p.height, memory_order_relaxed);
        atomic_store_explicit(&maxX, 0u, memory_order_relaxed);
        atomic_store_explicit(&maxY, 0u, memory_order_relaxed);
        atomic_store_explicit(&found, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint x = tgid.x * tgSize.x + tid.x;
    const uint y = tgid.y * tgSize.y + tid.y;
    if (x < p.width && y < p.height) {
        const float4 px = src.read(uint2(x, y));
        const float coverage = max(max(px.r, px.g), max(px.b, px.a)) * 255.0;
        if (coverage > (float)p.threshold) {
            atomic_fetch_min_explicit(&minX, x, memory_order_relaxed);
            atomic_fetch_min_explicit(&minY, y, memory_order_relaxed);
            atomic_fetch_max_explicit(&maxX, x, memory_order_relaxed);
            atomic_fetch_max_explicit(&maxY, y, memory_order_relaxed);
            atomic_store_explicit(&found, 1u, memory_order_relaxed);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid.x == 0 && tid.y == 0) {
        RoiTileBounds b;
        if (atomic_load_explicit(&found, memory_order_relaxed) != 0u) {
            b.minX = atomic_load_explicit(&minX, memory_order_relaxed);
            b.minY = atomic_load_explicit(&minY, memory_order_relaxed);
            b.maxX = atomic_load_explicit(&maxX, memory_order_relaxed);
            b.maxY = atomic_load_explicit(&maxY, memory_order_relaxed);
        } else {
            b.minX = p.width;
            b.minY = p.height;
            b.maxX = 0u;
            b.maxY = 0u;
        }
        outBounds[tgid.y * p.tilesX + tgid.x] = b;
    }
}
)MSL";

    NSError* error = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_0;
    id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:kMSL]
                                               options:opts
                                                 error:&error];
    if (!lib) {
        s_compileFailed = true;
        const char* msg = error ? [[error localizedDescription] UTF8String] : "(unknown)";
        sLog.error("[DeferredFinalROI] GPU reduction library compile failed: ", msg);
        return nil;
    }

    id<MTLFunction> fn = [lib newFunctionWithName:@"we_deferred_final_roi_tile_bounds"];
    if (!fn) {
        s_compileFailed = true;
        sLog.error("[DeferredFinalROI] GPU reduction function missing");
        return nil;
    }

    s_pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
    if (!s_pipeline) {
        s_compileFailed = true;
        const char* msg = error ? [[error localizedDescription] UTF8String] : "(unknown)";
        sLog.error("[DeferredFinalROI] GPU reduction pipeline compile failed: ", msg);
    }
    return s_pipeline;
}

void clearDeferredFinalRoiState() {
    std::lock_guard<std::mutex> lock(s_imageObjDeferredFinalLocalRoiMutex);
    s_imageObjDeferredFinalLocalRoi.clear();
}

DeferredFinalRoiConfig deferredFinalRoiConfig(bool enabledByContext) {
    DeferredFinalRoiConfig config;
    config.enabled =
        enabledByContext || envFlag("SCENE_DEFERRED_FINAL_ROI", false);
    static const bool kGpuReduction =
        envFlag("SCENE_DEFERRED_FINAL_ROI_GPU_REDUCTION", true);
    static const bool kTrace =
        envFlag("SCENE_DEFERRED_FINAL_ROI_TRACE", false);
    static const bool kSceneScissor =
        envFlag("SCENE_DEFERRED_FINAL_ROI_SCENE_SCISSOR", false);
    static const int kMaxProbesPerFrame = []() {
        const int v = envInt("SCENE_DEFERRED_FINAL_ROI_MAX_PROBES_PER_FRAME").value_or(1);
        return std::clamp(v, 0, 64);
    }();
    static const int kProbeInterval = []() {
        const int v = envInt("SCENE_DEFERRED_FINAL_ROI_PROBE_INTERVAL").value_or(30);
        return std::clamp(v, 1, 240);
    }();
    static const int kMinUsefulProbeInterval = []() {
        const int v = envInt("SCENE_DEFERRED_FINAL_ROI_MIN_USEFUL_INTERVAL").value_or(16);
        return std::clamp(v, 1, 60);
    }();
    static const int kWarmupProbeInterval = []() {
        const int v = envInt("SCENE_DEFERRED_FINAL_ROI_WARMUP_INTERVAL").value_or(8);
        return std::clamp(v, 1, 120);
    }();
    static const float kMotionThreshold = []() {
        const char* s = ::getenv("SCENE_DEFERRED_FINAL_ROI_MOTION_THRESHOLD");
        if (!s || !*s) return 0.0015f;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v) || v < 0.0f) return 0.0015f;
        return std::clamp(v, 0.0f, 0.1f);
    }();
    static const bool kBackoff =
        envFlag("SCENE_DEFERRED_FINAL_ROI_BACKOFF", true);
    static const int kBackoffMax = []() {
        const int v = envInt("SCENE_DEFERRED_FINAL_ROI_BACKOFF_MAX").value_or(600);
        return std::clamp(v, 30, 3600);
    }();
    static const int kScanStep = []() {
        const int v = envInt("SCENE_DEFERRED_FINAL_ROI_SCAN_STEP").value_or(4);
        return std::clamp(v, 1, 16);
    }();
    static const int kThreshold = []() {
        const int v = envInt("SCENE_DEFERRED_FINAL_ROI_THRESHOLD").value_or(2);
        return std::clamp(v, 0, 255);
    }();
    static const float kMaxUsefulRatio = []() {
        const char* s = ::getenv("SCENE_DEFERRED_FINAL_ROI_MAX_RATIO");
        if (!s || !*s) return 0.70f;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v)) return 0.70f;
        return std::clamp(v, 0.05f, 1.0f);
    }();
    static const float kGuardEnv = []() {
        const char* s = ::getenv("SCENE_DEFERRED_FINAL_ROI_GUARD");
        if (!s || !*s) return -1.0f;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v) || v < 0.0f) return -1.0f;
        return std::clamp(v, 0.0f, 1024.0f);
    }();

    config.gpuReduction = kGpuReduction;
    config.trace = kTrace;
    config.sceneScissor = kSceneScissor;
    config.backoff = kBackoff;
    config.maxProbesPerFrame = kMaxProbesPerFrame;
    config.probeInterval = kProbeInterval;
    config.minUsefulProbeInterval = kMinUsefulProbeInterval;
    config.warmupProbeInterval = kWarmupProbeInterval;
    config.motionThreshold = kMotionThreshold;
    config.backoffMax = kBackoffMax;
    config.scanStep = kScanStep;
    config.threshold = kThreshold;
    config.maxUsefulRatio = kMaxUsefulRatio;
    config.guardEnv = kGuardEnv;
    return config;
}

static int deferredFinalRoiGuardPx(
    const DeferredFinalRoiConfig& config, int width, int height) {
    if (config.guardEnv >= 0.0f) {
        return std::max(0, (int)std::lround(config.guardEnv));
    }
    const int longEdge = std::max(width, height);
    return std::clamp((int)std::lround((float)longEdge * 0.06f), 64, 160);
}

DeferredFinalRoiPlan planDeferredFinalRoi(
    const DeferredFinalRoiConfig& config,
    const std::string& roiKey,
    int width,
    int height,
    FrameEncoderStats& frameStats) {
    DeferredFinalRoiPlan plan;
    if (!config.enabled) return plan;

    std::lock_guard<std::mutex> lock(s_imageObjDeferredFinalLocalRoiMutex);
    auto& roiState = s_imageObjDeferredFinalLocalRoi[roiKey];
    roiState.frames++;
    const bool sizeChanged =
        roiState.valid &&
        (roiState.width != width || roiState.height != height);
    if (sizeChanged) {
        roiState.valid = false;
        roiState.useful = false;
        roiState.nextProbeFrame = 0;
        roiState.uselessProbeStreak = 0;
        roiState.stableUsefulProbeStreak = 0;
        roiState.movingUsefulProbeStreak = 0;
        roiState.usefulProbeInterval = 0;
    }
    const bool backoffExpired =
        roiState.nextProbeFrame == 0 ||
        roiState.frames >= roiState.nextProbeFrame;
    const uint64_t effectiveProbeInterval =
        (roiState.valid && roiState.useful && roiState.usefulProbeInterval > 0)
            ? roiState.usefulProbeInterval
            : (uint64_t)config.probeInterval;
    const bool dueForProbe =
        !roiState.valid ||
        (backoffExpired &&
         roiState.frames - roiState.lastProbeFrame >= effectiveProbeInterval);
    const bool probeBudgetAvailable =
        config.maxProbesPerFrame <= 0 ||
        frameStats.deferredFinalRoiProbes < config.maxProbesPerFrame;
    if (!roiState.probePending && dueForProbe && probeBudgetAvailable) {
        plan.probeThisFrame = true;
        roiState.probePending = true;
        roiState.lastProbeFrame = roiState.frames;
        frameStats.deferredFinalRoiProbes++;
    } else {
        if (!roiState.probePending && dueForProbe && !probeBudgetAvailable) {
            frameStats.deferredFinalRoiProbeBudgetSkips++;
        }
        const bool cachedRoiFresh = !roiState.probePending && !dueForProbe;
        if (cachedRoiFresh &&
            roiState.valid && roiState.useful &&
            roiState.width == width &&
            roiState.height == height) {
            plan.scissor = roiState.scissor;
        }
    }
    return plan;
}

void cancelDeferredFinalRoiProbe(const std::string& roiKey) {
    std::lock_guard<std::mutex> lock(s_imageObjDeferredFinalLocalRoiMutex);
    if (auto it = s_imageObjDeferredFinalLocalRoi.find(roiKey);
        it != s_imageObjDeferredFinalLocalRoi.end()) {
        it->second.probePending = false;
    }
}

bool scheduleDeferredFinalRoiReadback(
    const DeferredFinalRoiConfig& config,
    const std::string& roiKey,
    id<MTLDevice> device,
    id<MTLCommandBuffer> cmd,
    id<MTLTexture> localRT,
    int width,
    int height,
    FrameEncoderStats& frameStats,
    const std::function<void()>& endSceneEncoderForProbe) {
    if (!cmd || !device || !localRT || width <= 0 || height <= 0) {
        return false;
    }
    const int threshold = config.threshold;
    const int guardPx = deferredFinalRoiGuardPx(config, width, height);
    const float maxUsefulRatio = config.maxUsefulRatio;
    const bool backoffEnabled = config.backoff;
    const int backoffMaxConfig = config.backoffMax;
    const int probeInterval = config.probeInterval;
    const int minUsefulProbeInterval = config.minUsefulProbeInterval;
    const int warmupProbeInterval = config.warmupProbeInterval;
    const double motionThreshold = config.motionThreshold;
    const int backoffMax = backoffEnabled
        ? backoffMaxConfig
        : probeInterval;
    const bool trace = config.trace;
    const std::string roiKeyCopy = roiKey;
    DeferredFinalLocalRoiProbeRect probeRect{0, 0, width, height, false};

    if (config.gpuReduction) {
        id<MTLComputePipelineState> pipeline = deferredFinalLocalRoiTilePipeline(device);
        if (pipeline) {
            constexpr NSUInteger kTileW = 16;
            constexpr NSUInteger kTileH = 16;
            const NSUInteger tilesX = ((NSUInteger)std::max(1, width) + kTileW - 1u) / kTileW;
            const NSUInteger tilesY = ((NSUInteger)std::max(1, height) + kTileH - 1u) / kTileH;
            const NSUInteger tileCount = tilesX * tilesY;
            const NSUInteger byteCount = tileCount * sizeof(DeferredFinalLocalRoiTileBounds);
            id<MTLBuffer> tileBuf = [device newBufferWithLength:byteCount
                                                           options:MTLResourceStorageModeShared];
            if (tileBuf) {
                endSceneEncoderForProbe();
            }
            id<MTLComputeCommandEncoder> compute = tileBuf ? [cmd computeCommandEncoder] : nil;
            if (compute) {
                DeferredFinalLocalRoiGpuParams params;
                params.width = (uint32_t)std::max(1, width);
                params.height = (uint32_t)std::max(1, height);
                params.threshold = (uint32_t)std::max(0, threshold);
                params.tilesX = (uint32_t)tilesX;
                [compute setComputePipelineState:pipeline];
                [compute setTexture:localRT atIndex:0];
                [compute setBuffer:tileBuf offset:0 atIndex:0];
                [compute setBytes:&params length:sizeof(params) atIndex:1];
                [compute dispatchThreadgroups:MTLSizeMake(tilesX, tilesY, 1)
                        threadsPerThreadgroup:MTLSizeMake(kTileW, kTileH, 1)];
                [compute endEncoding];
                frameStats.otherEncoders++;

                __block id<MTLBuffer> tileBufBlock = tileBuf;
                [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
                    const auto* tiles =
                        (const DeferredFinalLocalRoiTileBounds*)tileBufBlock.contents;
                    if (!tiles) {
                        std::lock_guard<std::mutex> lock(s_imageObjDeferredFinalLocalRoiMutex);
                        if (auto it = s_imageObjDeferredFinalLocalRoi.find(roiKeyCopy);
                            it != s_imageObjDeferredFinalLocalRoi.end()) {
                            it->second.probePending = false;
                        }
                        return;
                    }

                    int minX = width;
                    int minY = height;
                    int maxX = -1;
                    int maxY = -1;
                    for (NSUInteger i = 0; i < tileCount; ++i) {
                        const auto& t = tiles[i];
                        if (t.maxX < t.minX || t.maxY < t.minY) continue;
                        minX = std::min(minX, (int)t.minX);
                        minY = std::min(minY, (int)t.minY);
                        maxX = std::max(maxX, (int)t.maxX);
                        maxY = std::max(maxY, (int)t.maxY);
                    }

                    const auto resolved = resolveDeferredFinalLocalRoiBounds(
                        width, height, minX, minY, maxX, maxY, guardPx, maxUsefulRatio);
                    const auto publishInfo = publishDeferredFinalLocalRoiBounds(
                        roiKeyCopy, width, height, resolved,
                        probeInterval, backoffMax,
                        minUsefulProbeInterval,
                        warmupProbeInterval,
                        motionThreshold);
                    if (trace) {
                        sLog.out("[DeferredFinalROI] key=", roiKeyCopy,
                                 " probe=gpu",
                                 " found=", resolved.found ? 1 : 0,
                                 " useful=", resolved.useful ? 1 : 0,
                                 " guard=", guardPx,
                                 " threshold=", threshold,
                                 " tiles=", tilesX, "x", tilesY,
                                 " ratio=", resolved.ratio,
                                 " uselessStreak=", publishInfo.uselessProbeStreak,
                                 " backoffFrames=", publishInfo.backoffFrames,
                                 " stableStreak=", publishInfo.stableUsefulProbeStreak,
                                 " movingStreak=", publishInfo.movingUsefulProbeStreak,
                                 " usefulInterval=", publishInfo.usefulProbeInterval,
                                 " motion=", publishInfo.usefulMotion,
                                 " scissor=", resolved.rect.x, ",", resolved.rect.y,
                                 " ", resolved.rect.width, "x", resolved.rect.height,
                                 " size=", width, "x", height);
                    }
                }];
                return true;
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(s_imageObjDeferredFinalLocalRoiMutex);
        if (auto it = s_imageObjDeferredFinalLocalRoi.find(roiKey);
            it != s_imageObjDeferredFinalLocalRoi.end() &&
            it->second.valid &&
            it->second.useful &&
            it->second.width == width &&
            it->second.height == height) {
            const auto& r = it->second.scissor;
            const int expand = std::max(16, guardPx);
            const int x0 = std::max(0, (int)r.x - expand);
            const int y0 = std::max(0, (int)r.y - expand);
            const int x1 = std::min(width, (int)(r.x + r.width) + expand);
            const int y1 = std::min(height, (int)(r.y + r.height) + expand);
            if (x1 > x0 && y1 > y0 &&
                (x0 > 0 || y0 > 0 || x1 < width || y1 < height)) {
                probeRect = DeferredFinalLocalRoiProbeRect{x0, y0, x1 - x0, y1 - y0, true};
            }
        }
    }

    const NSUInteger rawBytesPerRow = (NSUInteger)std::max(1, probeRect.width) * 4u;
    const NSUInteger bytesPerRow = ((rawBytesPerRow + 255u) / 256u) * 256u;
    const NSUInteger byteCount = bytesPerRow * (NSUInteger)std::max(1, probeRect.height);
    id<MTLBuffer> buf = [device newBufferWithLength:byteCount
                                               options:MTLResourceStorageModeShared];
    if (!buf) return false;

    endSceneEncoderForProbe();
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    if (!blit) return false;
    [blit copyFromTexture:localRT
               sourceSlice:0
               sourceLevel:0
              sourceOrigin:MTLOriginMake((NSUInteger)probeRect.x, (NSUInteger)probeRect.y, 0)
                sourceSize:MTLSizeMake((NSUInteger)probeRect.width, (NSUInteger)probeRect.height, 1)
                  toBuffer:buf
         destinationOffset:0
    destinationBytesPerRow:bytesPerRow
              destinationBytesPerImage:bytesPerRow * (NSUInteger)probeRect.height];
    [blit endEncoding];
    frameStats.blitEncoders++;

    const int scanStep = config.scanStep;
    const DeferredFinalLocalRoiProbeRect probeRectCopy = probeRect;
    __block id<MTLBuffer> bufBlock = buf;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
        const uint8_t* bytes = (const uint8_t*)bufBlock.contents;
        if (!bytes) {
            std::lock_guard<std::mutex> lock(s_imageObjDeferredFinalLocalRoiMutex);
            if (auto it = s_imageObjDeferredFinalLocalRoi.find(roiKeyCopy);
                it != s_imageObjDeferredFinalLocalRoi.end()) {
                it->second.probePending = false;
            }
            return;
        }

        int minX = width;
        int minY = height;
        int maxX = -1;
        int maxY = -1;
        auto scanBounds = [&](int step) {
            for (int y = 0; y < probeRectCopy.height; y += step) {
                const uint8_t* row = bytes + (size_t)y * (size_t)bytesPerRow;
                for (int x = 0; x < probeRectCopy.width; x += step) {
                    const uint8_t* px = row + (size_t)x * 4u;
                    const int coverage = std::max(std::max((int)px[0], (int)px[1]),
                                                  std::max((int)px[2], (int)px[3]));
                    if (coverage <= threshold) continue;
                    const int fullX = probeRectCopy.x + x;
                    const int fullY = probeRectCopy.y + y;
                    minX = std::min(minX, fullX);
                    minY = std::min(minY, fullY);
                    maxX = std::max(maxX, std::min(width - 1, fullX + step - 1));
                    maxY = std::max(maxY, std::min(height - 1, fullY + step - 1));
                }
            }
        };
        scanBounds(scanStep);
        if (maxX < minX && maxY < minY && scanStep > 1) {
            scanBounds(1);
        }

        const bool found = maxX >= minX && maxY >= minY;
        const int edgePad = std::max(1, scanStep);
        const bool clippedByPartialProbe =
            probeRectCopy.partial && found &&
            (minX <= probeRectCopy.x + edgePad ||
             minY <= probeRectCopy.y + edgePad ||
             maxX >= probeRectCopy.x + probeRectCopy.width - 1 - edgePad ||
             maxY >= probeRectCopy.y + probeRectCopy.height - 1 - edgePad);
        if (probeRectCopy.partial && (!found || clippedByPartialProbe)) {
            invalidateDeferredFinalLocalRoiForReprobe(roiKeyCopy);
            if (trace) {
                sLog.out("[DeferredFinalROI] key=", roiKeyCopy,
                         " probe=cpu",
                         " partial=1",
                         " found=", found ? 1 : 0,
                         " clipped=", clippedByPartialProbe ? 1 : 0,
                         " scanStep=", scanStep,
                         " source=", probeRectCopy.x, ",", probeRectCopy.y,
                         " ", probeRectCopy.width, "x", probeRectCopy.height,
                         " size=", width, "x", height,
                         " action=reprobe");
            }
            return;
        }

        const auto resolved = resolveDeferredFinalLocalRoiBounds(
            width, height, minX, minY, maxX, maxY, guardPx, maxUsefulRatio);
        const auto publishInfo = publishDeferredFinalLocalRoiBounds(
            roiKeyCopy, width, height, resolved,
            probeInterval, backoffMax,
            minUsefulProbeInterval,
            warmupProbeInterval,
            motionThreshold);
        if (trace) {
            sLog.out("[DeferredFinalROI] key=", roiKeyCopy,
                     " probe=cpu",
                     " found=", resolved.found ? 1 : 0,
                     " useful=", resolved.useful ? 1 : 0,
                     " guard=", guardPx,
                     " threshold=", threshold,
                     " scanStep=", scanStep,
                     " partial=", probeRectCopy.partial ? 1 : 0,
                     " source=", probeRectCopy.x, ",", probeRectCopy.y,
                     " ", probeRectCopy.width, "x", probeRectCopy.height,
                     " ratio=", resolved.ratio,
                     " uselessStreak=", publishInfo.uselessProbeStreak,
                     " backoffFrames=", publishInfo.backoffFrames,
                     " stableStreak=", publishInfo.stableUsefulProbeStreak,
                     " movingStreak=", publishInfo.movingUsefulProbeStreak,
                     " usefulInterval=", publishInfo.usefulProbeInterval,
                     " motion=", publishInfo.usefulMotion,
                     " scissor=", resolved.rect.x, ",", resolved.rect.y,
                     " ", resolved.rect.width, "x", resolved.rect.height,
                     " size=", width, "x", height);
        }
    }];
    return true;
}

bool applyDeferredFinalRoiPlan(
    const DeferredFinalRoiConfig& config,
    const DeferredFinalRoiPlan& plan,
    const std::string& roiKey,
    FrameEncoderStats& frameStats,
    bool drawSucceeded) {
    if (!config.enabled) return false;
    if (drawSucceeded) {
        if (plan.scissor.has_value()) {
            frameStats.deferredFinalRoiApplies++;
        }
        return plan.probeThisFrame;
    } else if (plan.probeThisFrame) {
        cancelDeferredFinalRoiProbe(roiKey);
    }
    return false;
}

} // namespace SceneRuntime
