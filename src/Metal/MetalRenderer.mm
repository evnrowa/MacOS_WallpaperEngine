#import "MetalRenderer.h"

#import <Foundation/Foundation.h>

#import <CoreFoundation/CoreFoundation.h>
#import <malloc/malloc.h>

#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>

#if __has_include(<MetalFX/MetalFX.h>)
#import <MetalFX/MetalFX.h>
#define SCENE_HAVE_METALFX 1
#else
#define SCENE_HAVE_METALFX 0
#endif

// Frame Interpolator header only exists in SDKs shipped alongside the
// macOS 26 / Metal 4 release.  Older SDKs still have MetalFX but without
// MTLFXFrameInterpolator.  Use a nested __has_include to detect this.
#if SCENE_HAVE_METALFX && __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
#define SCENE_HAVE_METALFX_FI 1
#else
#define SCENE_HAVE_METALFX_FI 0
#endif

#if SCENE_HAVE_METALFX && __has_include(<MetalFX/MTLFXTemporalScaler.h>)
#define SCENE_HAVE_METALFX_TEMPORAL 1
#else
#define SCENE_HAVE_METALFX_TEMPORAL 0
#endif

#if SCENE_HAVE_METALFX_TEMPORAL && defined(__MAC_14_4) && (__MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_14_4)
#define SCENE_HAVE_METALFX_TEMPORAL_REACTIVE_MASK 1
#else
#define SCENE_HAVE_METALFX_TEMPORAL_REACTIVE_MASK 0
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Metal/AdaptiveFrameRate.h"
#include "Metal/ContentAwareQuiet.h"
#include "Metal/GpuTimingAccumulator.h"
#include "Metal/PlaybackTransition.h"
#include "Metal/ProcessMemoryStats.h"
#include "Metal/RenderTargetPool.h"
#include "Metal/MetalPipelineCache.h"
#include "Metal/SignpostScope.h"
#include "Metal/TemporalObjectMotionShader.h"
#include "Assets/TextureLoader.h"
#include "SceneRuntime/SceneRenderer.h"
#include "SceneRuntime/SceneRendererHelpers.h"

#include "WallpaperEngine/Logging/Log.h"

namespace Metal {

struct EffectQualityAutoSample {
    double gpuMs = 0.0;
    double cpuMs = 0.0;
    int renderEncoders = 0;
    int effectEncoders = 0;
};

struct EffectQualityAutoState {
    mutable std::mutex mutex;
    bool initialized = false;
    bool candidate = false;
    bool completed = false;
    bool cacheEnabled = true;
    int scheduleIndex = 0;
    uint64_t fingerprint = 0;
    double savedScreenEquivalents = 0.0;
    int dynamicObjects = 0;
    int dynamicPasses = 0;
    DynamicDistortionQuality effective = DynamicDistortionQuality::Off;
    std::vector<EffectQualityAutoSample> highSamples;
    std::vector<EffectQualityAutoSample> mediumSamples;
};

static constexpr uint32_t kContentQuietSummarySide = 32;
static constexpr uint32_t kContentQuietSummaryTiles =
    kContentQuietSummarySide * kContentQuietSummarySide;

struct ContentAwareQuietState {
    mutable std::mutex mutex;
    bool requested = false;
    bool eligible = false;
    bool trace = false;
    bool jndShadow = false;
    std::string eligibilityReason;
    int halfThreshold = 30;
    int quarterThreshold = 60;
    int probeThreshold = 90;
    double probeFloorFps = 5.0;
    double meanThreshold = 0.20;
    double changedTileFractionThreshold = 0.01;
    int tileDeltaThreshold = 2;
    int worstAverageThreshold = 6;
    int worstRangeThreshold = 8;
    double jndMeanRiskThreshold = 0.15;
    double jndChangedTileFractionThreshold = 0.01;
    double jndWorstRiskThreshold = 3.0;
    id<MTLComputePipelineState> pipeline = nil;
    std::array<id<MTLBuffer>, 3> buffers = {nil, nil, nil};
    std::array<bool, 3> busy = {false, false, false};
    size_t nextBuffer = 0;
    std::vector<ContentAwareQuietTileSummary> previous;
    std::vector<ContentAwareQuietTileSummary> reference;
    int stableSamples = 0;
    uint64_t summarySamples = 0;
    uint64_t changedSamples = 0;
    uint64_t referenceRejects = 0;
    uint64_t jndQuietSamples = 0;
    uint64_t motionMaskedQuietSamples = 0;
    uint64_t motionMaskedPromotions = 0;
    uint64_t jndDisagreements = 0;
    std::atomic<uint64_t> wakeGeneration{1};
    std::atomic<int> level{(int)ContentAwareQuietLevel::Full};
};

static int contentQuietEnvInt(const char* name, int fallback, int lo, int hi) {
    const char* raw = ::getenv(name);
    if (!raw || !raw[0]) return std::clamp(fallback, lo, hi);
    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    if (!end || *end != '\0') return std::clamp(fallback, lo, hi);
    return std::clamp((int)parsed, lo, hi);
}

static double contentQuietEnvDouble(const char* name,
                                    double fallback,
                                    double lo,
                                    double hi) {
    const char* raw = ::getenv(name);
    if (!raw || !raw[0]) return std::clamp(fallback, lo, hi);
    char* end = nullptr;
    const double parsed = std::strtod(raw, &end);
    if (!end || *end != '\0' || !std::isfinite(parsed)) {
        return std::clamp(fallback, lo, hi);
    }
    return std::clamp(parsed, lo, hi);
}

static std::string contentAwareQuietEligibilityReason(const SceneRuntime::SceneRuntime& scene,
                                                      bool sceneDynamic) {
    if (!sceneDynamic) return "already_static";
    if (scene.audio.enabled) return "live_audio";
    if (!scene.videoControls.empty()) return "video";
    if (!scene.capturedScripts.empty() || scene.scriptRuntime) return "scripts";
    if (!scene.particles.empty()) return "particles";
    if (!scene.puppetControllers.empty()) return "puppet_animation";
    if (scene.timeStage.hasBindings || scene.timeStage.controllerPresent) return "time_stage";

    for (const auto& obj : scene.objects) {
        if (obj.alphaAnimation || obj.originAnimation || obj.scaleAnimation) {
            return "keyframe_animation";
        }
        if (obj.audioScale || obj.audioAnglesZ || !obj.audioConstantBindings.empty()) {
            return "audio_binding";
        }
        if (!obj.puppetAnimationLayers.empty() || obj.puppetController) {
            return "puppet_animation";
        }
    }
    for (const auto& [_, node] : scene.nodeTransforms) {
        if (node.originAnimation || node.scaleAnimation) return "node_animation";
        if (node.audioScale) return "audio_binding";
        if (node.timeStageVisibility != SceneRuntime::TimeStageVisibilityBinding::None) {
            return "time_stage";
        }
    }
    return {};
}

static std::shared_ptr<ContentAwareQuietState> newContentAwareQuietState(
    id<MTLDevice> device,
    const SceneRuntime::SceneRuntime& scene,
    bool sceneDynamic) {
    auto state = std::make_shared<ContentAwareQuietState>();
    state->requested = SceneRuntime::envFlag("SCENE_CONTENT_AWARE_QUIET", false);
    state->trace = SceneRuntime::envFlag("SCENE_CONTENT_AWARE_QUIET_TRACE", false);
    state->jndShadow = SceneRuntime::envFlag(
        "SCENE_CONTENT_QUIET_JND_SHADOW", false);
    if (!state->requested) return state;

    state->halfThreshold = contentQuietEnvInt(
        "SCENE_CONTENT_QUIET_HALF_SAMPLES", 30, 2, 10000);
    state->quarterThreshold = contentQuietEnvInt(
        "SCENE_CONTENT_QUIET_QUARTER_SAMPLES", 60,
        state->halfThreshold + 1, 20000);
    state->probeThreshold = contentQuietEnvInt(
        "SCENE_CONTENT_QUIET_PROBE_SAMPLES", 90,
        state->quarterThreshold + 1, 30000);
    state->probeFloorFps = contentQuietEnvDouble(
        "SCENE_CONTENT_QUIET_PROBE_FPS", 5.0, 1.0, 30.0);
    state->meanThreshold = contentQuietEnvDouble(
        "SCENE_CONTENT_QUIET_MEAN_THRESHOLD", 0.20, 0.0, 10.0);
    state->changedTileFractionThreshold = contentQuietEnvDouble(
        "SCENE_CONTENT_QUIET_CHANGED_TILE_FRACTION", 0.01, 0.0, 1.0);
    state->tileDeltaThreshold = contentQuietEnvInt(
        "SCENE_CONTENT_QUIET_TILE_DELTA", 2, 0, 255);
    state->worstAverageThreshold = contentQuietEnvInt(
        "SCENE_CONTENT_QUIET_WORST_AVERAGE", 6, 0, 255);
    state->worstRangeThreshold = contentQuietEnvInt(
        "SCENE_CONTENT_QUIET_WORST_RANGE", 8, 0, 255);
    state->jndMeanRiskThreshold = contentQuietEnvDouble(
        "SCENE_CONTENT_QUIET_JND_MEAN_RISK", 0.15, 0.0, 10.0);
    state->jndChangedTileFractionThreshold = contentQuietEnvDouble(
        "SCENE_CONTENT_QUIET_JND_CHANGED_TILE_FRACTION", 0.01, 0.0, 1.0);
    state->jndWorstRiskThreshold = contentQuietEnvDouble(
        "SCENE_CONTENT_QUIET_JND_WORST_RISK", 3.0, 0.0, 255.0);

    state->eligibilityReason = contentAwareQuietEligibilityReason(scene, sceneDynamic);
    const bool forceEligible =
        SceneRuntime::envFlag("SCENE_CONTENT_QUIET_FORCE_ELIGIBLE", false);
    if (!state->eligibilityReason.empty() && !forceEligible && !state->jndShadow) {
        sLog.out("[ContentQuiet] requested=1 eligible=0 reason=", state->eligibilityReason);
        return state;
    }
    if (forceEligible) {
        sLog.out("[ContentQuiet] forceEligible=1 bypassedReason=",
                 state->eligibilityReason.empty() ? "none" : state->eligibilityReason);
        state->eligibilityReason.clear();
    } else if (!state->eligibilityReason.empty() && state->jndShadow) {
        sLog.out("[ContentQuiet] pacingEligible=0 shadowEligible=1 reason=",
                 state->eligibilityReason);
    }

    static NSString* const kSummarySource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void content_quiet_summary(texture2d<float, access::sample> source [[texture(0)]],
                                  texture2d<float, access::sample> motion [[texture(1)]],
                                  texture2d<float, access::sample> reactive [[texture(2)]],
                                  device uint4* output [[buffer(0)]],
                                  constant uint4& controls [[buffer(1)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    constexpr uint side = 32;
    if (gid.x >= side || gid.y >= side) return;
    constexpr sampler linearSampler(coord::normalized,
                                    address::clamp_to_edge,
                                    filter::linear);
    float4 sum = float4(0.0f);
    float minLuma = 1.0f;
    float maxLuma = 0.0f;
    float minAlpha = 1.0f;
    float maxAlpha = 0.0f;
    float logLumaSum = 0.0f;
    float gradientSum = 0.0f;
    float maxGradient = 0.0f;
    float motionSum = 0.0f;
    float motionCoverageSum = 0.0f;
    float reactiveSum = 0.0f;
    float previousRow[4];
    for (uint sy = 0; sy < 4; ++sy) {
        float previousLuma = 0.0f;
        for (uint sx = 0; sx < 4; ++sx) {
            const float2 sub = (float2(sx, sy) + 0.5f) * 0.25f;
            const float2 uv = (float2(gid) + sub) / float(side);
            const float4 color = source.sample(linearSampler, uv);
            sum += color;
            const float luma = dot(color.rgb, float3(0.2126f, 0.7152f, 0.0722f));
            minLuma = min(minLuma, luma);
            maxLuma = max(maxLuma, luma);
            minAlpha = min(minAlpha, color.a);
            maxAlpha = max(maxAlpha, color.a);
            if (controls.x != 0) {
                logLumaSum += log2(max(luma, 1.0f / 1024.0f));
                if (sx > 0) {
                    const float gradient = abs(luma - previousLuma);
                    gradientSum += gradient;
                    maxGradient = max(maxGradient, gradient);
                }
                if (sy > 0) {
                    const float gradient = abs(luma - previousRow[sx]);
                    gradientSum += gradient;
                    maxGradient = max(maxGradient, gradient);
                }
                previousLuma = luma;
                previousRow[sx] = luma;
            }
            if (controls.y != 0) {
                const float2 motionPx = motion.sample(linearSampler, uv).rg;
                const float speedPx = length(motionPx);
                motionSum += clamp(speedPx * (1.0f / 32.0f), 0.0f, 1.0f);
                motionCoverageSum += speedPx > 0.5f ? 1.0f : 0.0f;
            }
            if (controls.z != 0) {
                reactiveSum += clamp(reactive.sample(linearSampler, uv).r, 0.0f, 1.0f);
            }
        }
    }
    const float4 average = clamp(sum * (1.0f / 16.0f), 0.0f, 1.0f);
    const uint4 avg = uint4(round(average * 255.0f));
    const uint4 range = uint4(round(clamp(float4(minLuma, maxLuma, minAlpha, maxAlpha),
                                         0.0f, 1.0f) * 255.0f));
    const float logLuma = controls.x != 0
        ? clamp((logLumaSum * (1.0f / 16.0f) + 10.0f) * 0.1f, 0.0f, 1.0f)
        : 0.0f;
    const float co = controls.x != 0
        ? clamp((average.r - average.b) * 0.5f + 0.5f, 0.0f, 1.0f)
        : 0.0f;
    const float cg = controls.x != 0
        ? clamp((average.g - 0.5f * (average.r + average.b)) * 0.5f + 0.5f,
                0.0f, 1.0f)
        : 0.0f;
    const float meanGradient = controls.x != 0
        ? clamp(gradientSum * (1.0f / 24.0f), 0.0f, 1.0f)
        : 0.0f;
    const uint4 perceptual = uint4(round(
        clamp(float4(logLuma, co, cg, meanGradient), 0.0f, 1.0f) * 255.0f));
    const uint maxGradientByte = controls.x != 0
        ? uint(round(clamp(maxGradient, 0.0f, 1.0f) * 255.0f))
        : 0u;
    const uint meanMotionByte = controls.y != 0
        ? uint(round(clamp(motionSum * (1.0f / 16.0f), 0.0f, 1.0f) * 255.0f))
        : 0u;
    const uint motionCoverageByte = controls.y != 0
        ? uint(round(clamp(motionCoverageSum * (1.0f / 16.0f), 0.0f, 1.0f) * 255.0f))
        : 0u;
    const uint reactiveByte = controls.z != 0
        ? uint(round(clamp(reactiveSum * (1.0f / 16.0f), 0.0f, 1.0f) * 255.0f))
        : 0u;
    const uint packedAverage = avg.r | (avg.g << 8) | (avg.b << 16) | (avg.a << 24);
    const uint packedRange = range.x | (range.y << 8) | (range.z << 16) | (range.w << 24);
    const uint packedPerceptual = perceptual.x | (perceptual.y << 8) |
                                  (perceptual.z << 16) | (perceptual.w << 24);
    const uint packedPerceptualDetail = maxGradientByte | (meanMotionByte << 8) |
                                        (motionCoverageByte << 16) | (reactiveByte << 24);
    output[gid.y * side + gid.x] = uint4(
        packedAverage, packedRange, packedPerceptual, packedPerceptualDetail);
}
)MSL";

    NSError* error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:kSummarySource options:nil error:&error];
    id<MTLFunction> function = library ? [library newFunctionWithName:@"content_quiet_summary"] : nil;
    state->pipeline = function
        ? [device newComputePipelineStateWithFunction:function error:&error]
        : nil;
    if (!state->pipeline) {
        state->eligibilityReason = "pipeline_compile_failed";
        sLog.error("[ContentQuiet] summary pipeline compile failed: ",
                   error.localizedDescription.UTF8String ?: "unknown");
        return state;
    }

    const NSUInteger bytes = sizeof(ContentAwareQuietTileSummary) * kContentQuietSummaryTiles;
    for (auto& buffer : state->buffers) {
        buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buffer) {
            state->eligibilityReason = "summary_buffer_allocation_failed";
            state->pipeline = nil;
            return state;
        }
        buffer.label = @"content_quiet_summary_16k";
    }
    state->eligible = state->eligibilityReason.empty();
    sLog.out("[ContentQuiet] requested=1 pacingEligible=", state->eligible ? 1 : 0,
             " shadowEligible=", state->jndShadow ? 1 : 0,
             " summary=32x32x16B",
             " halfSamples=", state->halfThreshold,
             " quarterSamples=", state->quarterThreshold,
             " probeSamples=", state->probeThreshold,
             " probeFps=", state->probeFloorFps,
             " meanThreshold=", state->meanThreshold,
             " changedTileFraction=", state->changedTileFractionThreshold,
             " jndShadow=", state->jndShadow ? 1 : 0,
             " jndMeanRisk=", state->jndMeanRiskThreshold,
             " jndChangedTileFraction=", state->jndChangedTileFractionThreshold,
             " jndWorstRisk=", state->jndWorstRiskThreshold);
    return state;
}

static bool cacheDebugEnabled() {
    const char* s = ::getenv("SCENE_CACHE_DEBUG");
    return s && s[0] == '1' && s[1] == '\0';
}

static constexpr double kAdaptiveFrameRateIdleGraceSeconds = 3.0;

static bool adaptiveFrameRateDebugEnabled() {
    const char* s = ::getenv("SCENE_ADAPTIVE_FPS_DEBUG");
    return s && s[0] == '1' && s[1] == '\0';
}

static bool framebufferOnlyPresentRequested() {
    return SceneRuntime::envFlag("SCENE_FRAMEBUFFER_ONLY_PRESENT", false);
}

static void encodeClearColorTarget(id<MTLCommandBuffer> cmd,
                                   id<MTLTexture> texture,
                                   MTLClearColor color,
                                   NSString* label) {
    if (!cmd || !texture) return;
    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor new];
    rpd.colorAttachments[0].texture = texture;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    rpd.colorAttachments[0].clearColor = color;
    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rpd];
    [enc setLabel:label];
    [enc endEncoding];
}

static id<MTLRenderPipelineState> newMotionFillPipeline(id<MTLDevice> device,
                                                        MTLPixelFormat motionFormat,
                                                        NSString* label,
                                                        const char* logPrefix) {
    if (!device) return nil;

    NSString* src = @R"MSL(
#include <metal_stdlib>
using namespace metal;
struct VSOut { float4 position [[position]]; };
vertex VSOut vs_motion_fill(uint vid [[vertex_id]]) {
    float2 pos;
    if (vid == 0) pos = float2(-1.0, -1.0);
    else if (vid == 1) pos = float2( 3.0, -1.0);
    else              pos = float2(-1.0,  3.0);
    VSOut o; o.position = float4(pos, 0.0, 1.0); return o;
}
fragment float4 fs_motion_fill(constant float2& motion [[buffer(0)]]) {
    return float4(motion.x, motion.y, 0.0, 0.0);
}
)MSL";

    NSError* err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
        sLog.error(logPrefix, " MV library compile failed");
        return nil;
    }

    MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"vs_motion_fill"];
    pd.fragmentFunction = [lib newFunctionWithName:@"fs_motion_fill"];
    pd.colorAttachments[0].pixelFormat = motionFormat;
    pd.colorAttachments[0].blendingEnabled = NO;
    pd.label = label;

    id<MTLRenderPipelineState> p = [device newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!p) {
        sLog.error(logPrefix, " MV pipeline compile failed");
    }
    return p;
}

static bool temporalObjectMotionEnabled() {
    // P3 remains opt-in until endpoint-error, CPU encode, and live interactive
    // gates pass. Setting this to 0 is the complete rollback path once a later
    // phase promotes the feature to default-on.
    return SceneRuntime::envFlag("SCENE_TEMPORAL_OBJECT_MOTION", false);
}

static bool temporalCombinedDepthEnabled() {
    // Current-frame ownership for the shader/Puppet/particle combined route.
    // Keep default-off until the M3 same-scene-time and physical-display gates
    // in the Temporal/FI roadmap pass.
    return SceneRuntime::envFlag("SCENE_TEMPORAL_COMBINED_DEPTH", false);
}

static bool temporalCombinedDepthTraceEnabled() {
    return SceneRuntime::envFlag(
        "SCENE_TEMPORAL_COMBINED_DEPTH_TRACE", false);
}

static bool temporalJitterEnabled() {
    // Temporal AA requires real subpixel samples. Keep an explicit rollback
    // switch because a few shader-only scene classes still need dedicated
    // jitter-aware sampling providers.
    return SceneRuntime::envFlag("SCENE_METALFX_TEMPORAL_JITTER", true);
}

static bool temporalStaticShortcutEnabled() {
    // This changes frame scheduling and therefore remains opt-in until the
    // physical-display/power gate in the Temporal/FI roadmap is complete.
    return SceneRuntime::envFlag(
        "SCENE_METALFX_TEMPORAL_STATIC_SHORTCUT", false);
}

static bool temporalStaticShortcutTraceEnabled() {
    return SceneRuntime::envFlag(
        "SCENE_METALFX_TEMPORAL_STATIC_SHORTCUT_TRACE", false);
}

static double temporalStaticShortcutMotionEpsilonPixels() {
    static const double epsilon = contentQuietEnvDouble(
        "SCENE_METALFX_TEMPORAL_STATIC_MOTION_EPSILON_PX",
        0.01,
        0.0,
        0.5);
    return epsilon;
}

static float temporalObjectMotionAlphaThreshold() {
    // Reject only near-zero atlas/antialias noise by default. The experiment
    // remains tunable without changing the renderer-authored coverage source.
    static const float threshold = static_cast<float>(contentQuietEnvDouble(
        "SCENE_TEMPORAL_OBJECT_MOTION_ALPHA_THRESHOLD",
        1.0 / 255.0,
        0.0,
        1.0));
    return threshold;
}

static float temporalCombinedDepthReactiveThreshold() {
    static const float threshold = static_cast<float>(contentQuietEnvDouble(
        "SCENE_TEMPORAL_COMBINED_DEPTH_REACTIVE_THRESHOLD",
        1.0 / 255.0,
        0.0,
        1.0));
    return threshold;
}

static float objectMotionCoverageModeValue(
    SceneRuntime::SceneObjectMotionCoverageMode mode) {
    switch (mode) {
        case SceneRuntime::SceneObjectMotionCoverageMode::Alpha:
            return 0.0f;
        case SceneRuntime::SceneObjectMotionCoverageMode::Red:
            return 1.0f;
        case SceneRuntime::SceneObjectMotionCoverageMode::Opaque:
            return 2.0f;
    }
    return 0.0f;
}

static int temporalMaximumSceneIndex(
    const SceneRuntime::SceneRuntime& scene) {
    int result = -1;
    for (const auto& object : scene.objects) {
        result = std::max(result, object.sceneIndex);
    }
    for (const auto& particle : scene.particles) {
        result = std::max(result, particle.sceneIndex);
    }
    for (const auto& model : scene.models) {
        result = std::max(result, model.sceneIndex);
    }
    for (const auto& light : scene.lights) {
        result = std::max(result, light.sceneIndex);
    }
    return result;
}

static id<MTLLibrary> newObjectMotionLibrary(id<MTLDevice> device) {
    if (!device) return nil;

    NSString* source = [NSString
        stringWithUTF8String:kTemporalObjectMotionShaderSource];
    NSError* error = nil;
    id<MTLLibrary> library =
        [device newLibraryWithSource:source options:nil error:&error];
    if (!library) {
        sLog.error("[TemporalObjectMotion] library compile failed: ",
                   error.localizedDescription.UTF8String ?: "unknown");
    }
    return library;
}

static id<MTLRenderPipelineState> newObjectMotionPipeline(
    id<MTLDevice> device,
    id<MTLLibrary> library,
    MTLPixelFormat motionFormat,
    MTLPixelFormat depthFormat,
    bool writesDepth) {
    if (!device || !library) return nil;

    NSError* error = nil;
    MTLRenderPipelineDescriptor* descriptor =
        [[MTLRenderPipelineDescriptor alloc] init];
    descriptor.vertexFunction =
        [library newFunctionWithName:@"vs_object_motion"];
    descriptor.fragmentFunction =
        [library newFunctionWithName:(writesDepth
            ? @"fs_object_motion_depth"
            : @"fs_object_motion")];
    descriptor.colorAttachments[0].pixelFormat = motionFormat;
    descriptor.colorAttachments[0].blendingEnabled = NO;
    if (writesDepth) {
        descriptor.colorAttachments[1].pixelFormat = depthFormat;
        descriptor.colorAttachments[1].blendingEnabled = NO;
    }
    descriptor.label = writesDepth
        ? @"temporal_object_motion_depth_quad"
        : @"temporal_object_motion_quad";
    id<MTLRenderPipelineState> pipeline =
        [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
    if (!pipeline) {
        sLog.error("[TemporalObjectMotion] pipeline compile failed: ",
                   error.localizedDescription.UTF8String ?: "unknown");
    }
    return pipeline;
}

static id<MTLRenderPipelineState> newObjectDepthPipeline(
    id<MTLDevice> device,
    id<MTLLibrary> library,
    MTLPixelFormat depthFormat) {
    if (!device || !library) return nil;

    NSError* error = nil;
    MTLRenderPipelineDescriptor* descriptor =
        [[MTLRenderPipelineDescriptor alloc] init];
    descriptor.vertexFunction =
        [library newFunctionWithName:@"vs_object_motion"];
    descriptor.fragmentFunction =
        [library newFunctionWithName:@"fs_object_depth"];
    descriptor.colorAttachments[0].pixelFormat = depthFormat;
    descriptor.colorAttachments[0].blendingEnabled = NO;
    descriptor.label = @"temporal_combined_depth_quad";
    id<MTLRenderPipelineState> pipeline =
        [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
    if (!pipeline) {
        sLog.error("[TemporalCombinedDepth] depth pipeline compile failed: ",
                   error.localizedDescription.UTF8String ?: "unknown");
    }
    return pipeline;
}

static id<MTLRenderPipelineState> newReactiveDepthFarPipeline(
    id<MTLDevice> device,
    id<MTLLibrary> library,
    MTLPixelFormat depthFormat) {
    if (!device || !library) return nil;

    NSError* error = nil;
    MTLRenderPipelineDescriptor* descriptor =
        [[MTLRenderPipelineDescriptor alloc] init];
    descriptor.vertexFunction =
        [library newFunctionWithName:@"vs_reactive_depth_far"];
    descriptor.fragmentFunction =
        [library newFunctionWithName:@"fs_reactive_depth_far"];
    descriptor.colorAttachments[0].pixelFormat = depthFormat;
    descriptor.colorAttachments[0].blendingEnabled = NO;
    descriptor.label = @"temporal_combined_depth_reactive_far";
    id<MTLRenderPipelineState> pipeline =
        [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
    if (!pipeline) {
        sLog.error(
            "[TemporalCombinedDepth] reactive-far pipeline compile failed: ",
            error.localizedDescription.UTF8String ?: "unknown");
    }
    return pipeline;
}

static void encodeObjectMotionTexture(
    id<MTLCommandBuffer> commandBuffer,
    id<MTLTexture> motionTexture,
    id<MTLTexture> depthTexture,
    id<MTLRenderPipelineState> motionPipeline,
    id<MTLRenderPipelineState> motionDepthPipeline,
    const TemporalObjectMotionFrame& frame,
    std::span<const SceneRuntime::SceneObjectMotionCoverageSource>
        coverageSources,
    TemporalJitterSample jitter,
    NSString* label) {
    if (!commandBuffer || !motionTexture) return;

    MTLRenderPassDescriptor* descriptor = [MTLRenderPassDescriptor new];
    descriptor.colorAttachments[0].texture = motionTexture;
    descriptor.colorAttachments[0].loadAction = MTLLoadActionClear;
    descriptor.colorAttachments[0].storeAction = MTLStoreActionStore;
    descriptor.colorAttachments[0].clearColor =
        MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    const bool writesDepth =
        depthTexture && motionDepthPipeline &&
        depthTexture.width == motionTexture.width &&
        depthTexture.height == motionTexture.height;
    if (writesDepth) {
        descriptor.colorAttachments[1].texture = depthTexture;
        descriptor.colorAttachments[1].loadAction = MTLLoadActionClear;
        descriptor.colorAttachments[1].storeAction = MTLStoreActionStore;
        // Both MetalFX consumers are configured with depthReversed=NO.
        // Uncovered pixels therefore represent the far plane.
        descriptor.colorAttachments[1].clearColor =
            MTLClearColorMake(1.0, 0.0, 0.0, 0.0);
    }
    id<MTLRenderCommandEncoder> encoder =
        [commandBuffer renderCommandEncoderWithDescriptor:descriptor];
    [encoder setLabel:label];

    id<MTLRenderPipelineState> pipeline =
        writesDepth ? motionDepthPipeline : motionPipeline;
    if (pipeline && !frame.quads.empty() &&
        frame.intervalValidity == TemporalMotionValidity::Valid) {
        [encoder setRenderPipelineState:pipeline];
        const float targetExtent[2] = {
            static_cast<float>(motionTexture.width),
            static_cast<float>(motionTexture.height),
        };
        [encoder setVertexBytes:targetExtent
                         length:sizeof(targetExtent)
                        atIndex:1];
        const float jitterPixels[2] = {jitter.x, jitter.y};
        [encoder setVertexBytes:jitterPixels
                         length:sizeof(jitterPixels)
                        atIndex:2];
        // Separate draw calls preserve the scene's back-to-front overwrite
        // order for overlapping translucent/opaque objects. The MRT fragment
        // writes the same visible ownership into motion and depth, without a
        // second draw, encoder, target allocation, or per-frame MTLBuffer.
        for (const TemporalObjectMotionQuad& quad : frame.quads) {
            if (quad.coverageSourceIndex >= coverageSources.size()) {
                continue;
            }
            const auto& coverage =
                coverageSources[quad.coverageSourceIndex];
            if (coverage.objectId != quad.objectId || !coverage.texture) {
                continue;
            }
            [encoder setVertexBytes:quad.vertices.data()
                             length:sizeof(TemporalObjectMotionVertex) *
                                    quad.vertices.size()
                            atIndex:0];
            const float coverageParams[4] = {
                quad.coverageAlphaScale,
                temporalObjectMotionAlphaThreshold(),
                quad.normalizedDepth,
                objectMotionCoverageModeValue(quad.coverageMode),
            };
            [encoder setFragmentTexture:coverage.texture atIndex:0];
            [encoder setFragmentBytes:coverageParams
                               length:sizeof(coverageParams)
                              atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle
                        vertexStart:0
                        vertexCount:quad.vertices.size()];
        }
    }
    [encoder endEncoding];

    if (depthTexture && !writesDepth) {
        // Pipeline/resource mismatch must not expose depth written for a prior
        // frame. Motion-only remains usable while depth fails closed to far.
        encodeClearColorTarget(
            commandBuffer,
            depthTexture,
            MTLClearColorMake(1.0, 0.0, 0.0, 0.0),
            @"object_motion_depth_fallback_clear");
    }
}

static void encodeObjectDepthTexture(
    id<MTLCommandBuffer> commandBuffer,
    id<MTLTexture> depthTexture,
    id<MTLRenderPipelineState> depthPipeline,
    id<MTLRenderPipelineState> reactiveFarPipeline,
    const TemporalObjectDepthFrame& frame,
    std::span<const SceneRuntime::SceneObjectMotionCoverageSource>
        coverageSources,
    TemporalJitterSample jitter,
    id<MTLTexture> reactiveMask,
    NSString* label) {
    if (!commandBuffer || !depthTexture) return;

    MTLRenderPassDescriptor* descriptor = [MTLRenderPassDescriptor new];
    descriptor.colorAttachments[0].texture = depthTexture;
    descriptor.colorAttachments[0].loadAction = MTLLoadActionClear;
    descriptor.colorAttachments[0].storeAction = MTLStoreActionStore;
    descriptor.colorAttachments[0].clearColor =
        MTLClearColorMake(1.0, 0.0, 0.0, 0.0);
    id<MTLRenderCommandEncoder> encoder =
        [commandBuffer renderCommandEncoderWithDescriptor:descriptor];
    [encoder setLabel:label];

    if (depthPipeline && frame.hasCompleteCurrentCoverage()) {
        [encoder setRenderPipelineState:depthPipeline];
        const float targetExtent[2] = {
            static_cast<float>(depthTexture.width),
            static_cast<float>(depthTexture.height),
        };
        [encoder setVertexBytes:targetExtent
                         length:sizeof(targetExtent)
                        atIndex:1];
        const float jitterPixels[2] = {jitter.x, jitter.y};
        [encoder setVertexBytes:jitterPixels
                         length:sizeof(jitterPixels)
                        atIndex:2];
        // makeTemporalObjectDepthFrame sorts the merged ordinary/Puppet/
        // compose ownership records by global scene index. Alpha holes discard
        // and therefore preserve the previously drawn background rank.
        for (const TemporalObjectMotionQuad& quad : frame.quads) {
            if (quad.coverageSourceIndex >= coverageSources.size()) continue;
            const auto& coverage = coverageSources[quad.coverageSourceIndex];
            if (coverage.objectId != quad.objectId || !coverage.texture) {
                continue;
            }
            [encoder setVertexBytes:quad.vertices.data()
                             length:sizeof(TemporalObjectMotionVertex) *
                                    quad.vertices.size()
                            atIndex:0];
            const float coverageParams[4] = {
                quad.coverageAlphaScale,
                temporalObjectMotionAlphaThreshold(),
                quad.normalizedDepth,
                objectMotionCoverageModeValue(quad.coverageMode),
            };
            [encoder setFragmentTexture:coverage.texture atIndex:0];
            [encoder setFragmentBytes:coverageParams
                               length:sizeof(coverageParams)
                              atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle
                        vertexStart:0
                        vertexCount:quad.vertices.size()];
        }
    }

    if (reactiveMask && reactiveFarPipeline &&
        reactiveMask.sampleCount == 1 &&
        reactiveMask.width == depthTexture.width &&
        reactiveMask.height == depthTexture.height) {
        [encoder setRenderPipelineState:reactiveFarPipeline];
        [encoder setFragmentTexture:reactiveMask atIndex:0];
        const float threshold = temporalCombinedDepthReactiveThreshold();
        [encoder setFragmentBytes:&threshold
                           length:sizeof(threshold)
                          atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle
                    vertexStart:0
                    vertexCount:3];
    }
    [encoder endEncoding];
}

static bool objectMotionFrameResourcesReady(
    const TemporalObjectMotionFrame& frame,
    std::span<const SceneRuntime::SceneObjectMotionCoverageSource>
        coverageSources) {
    if (!frame.hasCompleteExactCoverage()) return false;
    return std::all_of(
        frame.quads.begin(),
        frame.quads.end(),
        [&](const TemporalObjectMotionQuad& quad) {
            if (quad.coverageSourceIndex >= coverageSources.size()) {
                return false;
            }
            const auto& source =
                coverageSources[quad.coverageSourceIndex];
            return source.objectId == quad.objectId && source.texture != nil;
        });
}

static bool objectDepthFrameResourcesReady(
    const TemporalObjectDepthFrame& frame,
    std::span<const SceneRuntime::SceneObjectMotionCoverageSource>
        coverageSources) {
    if (!frame.hasCompleteCurrentCoverage()) return false;
    return std::all_of(
        frame.quads.begin(), frame.quads.end(),
        [&](const TemporalObjectMotionQuad& quad) {
            if (quad.coverageSourceIndex >= coverageSources.size()) {
                return false;
            }
            const auto& source = coverageSources[quad.coverageSourceIndex];
            return source.objectId == quad.objectId && source.texture != nil;
        });
}

static std::shared_ptr<MetalPipelineCache> sharedPipelineCacheForDevice(id<MTLDevice> device) {
    static std::mutex s_mutex;
    static std::unordered_map<void*, std::weak_ptr<MetalPipelineCache>> s_caches;

    if (!device) return nullptr;

    const void* key = (__bridge void*)device;
    std::lock_guard<std::mutex> lock(s_mutex);
    if (auto it = s_caches.find((void*)key); it != s_caches.end()) {
        if (auto shared = it->second.lock()) return shared;
    }

    auto created = std::make_shared<MetalPipelineCache>(device);
    s_caches[(void*)key] = created;
    return created;
}

static bool shaderSourceLikelyDynamic(const std::string& source) {
    static constexpr const char* kTokens[] = {
        "g_Time",
        "g_AudioSpectrum",
        "AUDIOPROCESSING",
        "g_Mouse",
        "g_Cursor",
        "linkMouse",
        "lockToPointer",
    };
    for (const char* token : kTokens) {
        if (source.find(token) != std::string::npos) return true;
    }
    return false;
}

static std::mutex s_shaderDynMutex;
static std::unordered_map<std::string, bool> s_shaderDynCache;

void clearMetalRendererStaticCaches() {
    std::lock_guard<std::mutex> lock(s_shaderDynMutex);
    s_shaderDynCache.clear();
}

static bool shaderLikelyDynamic(const std::string& shaderName,
                                WallpaperEngine::Assets::AssetLocator& assets) {

    if (shaderName.empty()) return false;
    {
        std::lock_guard<std::mutex> lock(s_shaderDynMutex);
        if (auto it = s_shaderDynCache.find(shaderName); it != s_shaderDynCache.end()) return it->second;
    }

    bool dynamic = false;
    // AssetLocator's shader accessors add the authored `shaders/` prefix and
    // know the fallback layout used by bundled workshop effects. Calling
    // readString(shaderName + ext) bypasses both rules and silently classified
    // every normal effect shader as static.
    try {
        dynamic = shaderSourceLikelyDynamic(assets.vertexShader(shaderName));
    } catch (...) {
    }
    if (!dynamic) {
        try {
            dynamic = shaderSourceLikelyDynamic(assets.fragmentShader(shaderName));
        } catch (...) {
        }
    }

    std::lock_guard<std::mutex> lock(s_shaderDynMutex);
    s_shaderDynCache[shaderName] = dynamic;
    return dynamic;
}

static bool sceneLikelyDynamic(SceneRuntime::SceneRuntime& scene,
                               WallpaperEngine::Assets::AssetLocator& assets) {
    if (!scene.videoControls.empty()) return true;
    if (!scene.particles.empty()) return true;
    if (scene.parallax.enabled) return true;

    auto passDynamic = [&](const auto& pass) {
        return shaderLikelyDynamic(pass.shaderName, assets);
    };

    for (const auto& obj : scene.objects) {
        for (const auto& pass : obj.materialPasses) {
            if (passDynamic(pass)) return true;
        }
        for (const auto& pass : obj.effectPasses) {
            if (passDynamic(pass)) return true;
        }
    }
    return false;
}

static TemporalStaticSceneFacts temporalStaticSceneFacts(
    const SceneRuntime::SceneRuntime& scene,
    WallpaperEngine::Assets::AssetLocator& assets,
    const Assets::TextureLoader* textures) {
    TemporalStaticSceneFacts facts;
    facts.hasVideo = !scene.videoControls.empty() ||
        (textures && textures->videoCount() != 0);
    facts.hasAudio = scene.audio.enabled;
    facts.hasParticles = !scene.particles.empty();
    facts.hasPuppet = !scene.puppetControllers.empty();
    facts.hasModels = !scene.models.empty();
    facts.hasScripts = !scene.capturedScripts.empty() ||
        scene.scriptRuntime != nullptr ||
        !scene.scriptTaskListEndEvents.empty() ||
        !scene.scriptEventForwards.empty();
    facts.hasAnimation = scene.cameraMatricesOverridden;

    auto noteTexture = [&](const std::string& name) {
        if (name.empty()) return;
        if (name == "previous" || name == "$mediaPreviousThumbnail" ||
            name == "$mediaThumbnail") {
            facts.hasAnimatedTexture = true;
            return;
        }
        if (!textures) return;
        const auto info = textures->spritesheetInfo(name);
        if (info && info->frames > 1) facts.hasAnimatedTexture = true;
    };

    auto notePass = [&](const SceneRuntime::ScenePass& pass) {
        if (!pass.shaderName.empty() &&
            shaderLikelyDynamic(pass.shaderName, assets)) {
            facts.hasShaderDynamics = true;
        }
        if (!pass.constantAnimations.empty() ||
            !pass.timeStageConstantNames.empty()) {
            facts.hasAnimation = true;
        }
        if (!pass.scriptSharedColorBindings.empty()) facts.hasScripts = true;
        for (const auto& binding : pass.textures) {
            noteTexture(binding.name);
            noteTexture(binding.fallbackName);
        }
        for (const auto& [slot, name] : pass.binds) {
            (void)slot;
            noteTexture(name);
        }
        if (pass.source) noteTexture(*pass.source);
    };

    for (const auto& object : scene.objects) {
        facts.hasPuppet = facts.hasPuppet ||
            !object.puppetFile.empty() || object.puppetController != nullptr ||
            !object.puppetAnimationLayers.empty();
        facts.hasAudio = facts.hasAudio || object.audioScale.has_value() ||
            object.audioAnglesZ.has_value() ||
            !object.audioConstantBindings.empty();
        facts.hasAnimation = facts.hasAnimation ||
            object.alphaAnimation.has_value() ||
            object.originAnimation.has_value() ||
            object.scaleAnimation.has_value() ||
            object.timeStageVisibility !=
                SceneRuntime::TimeStageVisibilityBinding::None ||
            object.timeStageAlpha !=
                SceneRuntime::TimeStageAlphaBinding::None;
        facts.hasScripts = facts.hasScripts || !object.textScript.empty() ||
            object.scriptSharedBackgroundColorController;
        for (const auto& pass : object.materialPasses) notePass(pass);
        for (const auto& pass : object.effectPasses) notePass(pass);
    }
    for (const auto& [id, node] : scene.nodeTransforms) {
        (void)id;
        facts.hasAudio = facts.hasAudio || node.audioScale.has_value();
        facts.hasAnimation = facts.hasAnimation ||
            node.originAnimation.has_value() ||
            node.scaleAnimation.has_value() ||
            node.timeStageVisibility !=
                SceneRuntime::TimeStageVisibilityBinding::None;
    }
    return facts;
}

struct EffectQualityAutoCandidate {
    bool eligible = false;
    double savedScreenEquivalents = 0.0;
    int dynamicObjects = 0;
    int dynamicPasses = 0;
    int maskedObjects = 0;
};

static bool effectQualityAutoMaskName(const std::string& name) {
    return name.rfind("masks/", 0) == 0 || name.find("/masks/") != std::string::npos;
}

static bool effectQualityAutoPassHasFileMask(const SceneRuntime::ScenePass& pass) {
    for (const auto& texture : pass.textures) {
        if (effectQualityAutoMaskName(texture.name) ||
            effectQualityAutoMaskName(texture.fallbackName)) {
            return true;
        }
    }
    for (const auto& [slot, name] : pass.binds) {
        (void)slot;
        if (effectQualityAutoMaskName(name)) return true;
    }
    return false;
}

static EffectQualityAutoCandidate analyzeEffectQualityAutoCandidate(
    SceneRuntime::SceneRuntime& scene,
    WallpaperEngine::Assets::AssetLocator& assets) {
    EffectQualityAutoCandidate result;
    const double scenePixels = std::max(
        1.0,
        (double)std::max(1.0f, scene.orthoSize.x) *
            (double)std::max(1.0f, scene.orthoSize.y));
    double dynamicUnmaskedPassPixels = 0.0;

    for (const auto& obj : scene.objects) {
        if (obj.effectPasses.empty() || obj.textLayer || !obj.puppetFile.empty()) continue;

        bool hasFileMask = false;
        for (const auto& pass : obj.materialPasses) {
            hasFileMask = hasFileMask || effectQualityAutoPassHasFileMask(pass);
        }
        for (const auto& pass : obj.effectPasses) {
            hasFileMask = hasFileMask || effectQualityAutoPassHasFileMask(pass);
        }
        if (hasFileMask) {
            result.maskedObjects += 1;
            continue;
        }

        int dynamicPasses = 0;
        for (const auto& pass : obj.effectPasses) {
            if (pass.type != SceneRuntime::PassType::Material ||
                !SceneRuntime::scenePassEffectVisible(pass)) {
                continue;
            }
            if (shaderLikelyDynamic(pass.shaderName, assets)) dynamicPasses += 1;
        }
        if (dynamicPasses == 0) continue;

        const bool sceneSized = obj.fullscreen || obj.size.x <= 0.0f || obj.size.y <= 0.0f;
        const double objectPixels = sceneSized
            ? scenePixels
            : std::min(scenePixels,
                       (double)std::max(1.0f, obj.size.x) *
                           (double)std::max(1.0f, obj.size.y));
        dynamicUnmaskedPassPixels += objectPixels * (double)dynamicPasses;
        result.dynamicObjects += 1;
        result.dynamicPasses += dynamicPasses;
    }

    // Medium renders eligible effect RTs at 0.75 per axis.  The theoretical
    // pixel reduction is therefore 1 - 0.75^2 = 43.75%.  Only spend startup
    // frames on scenes with at least a quarter-screen-equivalent opportunity.
    result.savedScreenEquivalents =
        dynamicUnmaskedPassPixels * (1.0 - 0.75 * 0.75) / scenePixels;
    result.eligible = result.dynamicPasses > 0 && result.savedScreenEquivalents >= 0.25;
    if (SceneRuntime::envFlag("SCENE_EFFECT_QUALITY_AUTO_FORCE_CANDIDATE", false)) {
        result.eligible = true;
    }
    return result;
}

static std::string sanitizeFilenameComponent(std::string s) {
    for (char& c : s) {
        if (c == '/' || c == '\\' || c == ':') c = '_';
        else if ((unsigned char)c < 0x20) c = '_';
    }
    return s;
}

static bool writeTightlyPackedRows(const std::string& outPath,
                                   int width,
                                   int height,
                                   std::size_t bytesPerPixel,
                                   std::size_t sourceBytesPerRow,
                                   const std::uint8_t* bytes) {
    if (!bytes || width <= 0 || height <= 0 || bytesPerPixel == 0) {
        return false;
    }
    const std::size_t tightRowBytes =
        static_cast<std::size_t>(width) * bytesPerPixel;
    if (sourceBytesPerRow < tightRowBytes) return false;
    std::ofstream output(outPath, std::ios::binary | std::ios::trunc);
    if (!output) return false;
    for (int y = 0; y < height; ++y) {
        output.write(
            reinterpret_cast<const char*>(
                bytes + static_cast<std::size_t>(y) * sourceBytesPerRow),
            static_cast<std::streamsize>(tightRowBytes));
        if (!output) return false;
    }
    return true;
}

static bool writeTextFile(const std::string& outPath,
                          const std::string& text) {
    std::ofstream output(outPath, std::ios::binary | std::ios::trunc);
    if (!output) return false;
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(output);
}

static bool writeBGRA8PNG(const std::string& outPath, int w, int h, size_t bytesPerRow, const uint8_t* bytes) {
    if (!bytes || w <= 0 || h <= 0 || bytesPerRow < (size_t)w * 4) return false;

    CFURLRef url = CFURLCreateFromFileSystemRepresentation(kCFAllocatorDefault,
                                                           (const UInt8*)outPath.data(),
                                                           (CFIndex)outPath.size(),
                                                           false);
    if (!url) return false;

    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    if (!cs) {
        CFRelease(url);
        return false;
    }

    const CGBitmapInfo bmi = (CGBitmapInfo)(kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst);
    CGDataProviderRef provider = CGDataProviderCreateWithData(nullptr, bytes, bytesPerRow * (size_t)h, nullptr);
    if (!provider) {
        CGColorSpaceRelease(cs);
        CFRelease(url);
        return false;
    }

    CGImageRef img = CGImageCreate((size_t)w, (size_t)h,
                                  8, 32,
                                  bytesPerRow,
                                  cs,
                                  bmi,
                                  provider,
                                  nullptr,
                                  false,
                                  kCGRenderingIntentDefault);
    if (!img) {
        CGDataProviderRelease(provider);
        CGColorSpaceRelease(cs);
        CFRelease(url);
        return false;
    }

    CGImageDestinationRef dst = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
    if (!dst) {
        CGImageRelease(img);
        CGDataProviderRelease(provider);
        CGColorSpaceRelease(cs);
        CFRelease(url);
        return false;
    }

    CGImageDestinationAddImage(dst, img, nullptr);
    const bool ok = CGImageDestinationFinalize(dst);

    CFRelease(dst);
    CGImageRelease(img);
    CGDataProviderRelease(provider);
    CGColorSpaceRelease(cs);
    CFRelease(url);
    return ok;
}

static uint64_t fnv1a64_update(uint64_t h, const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ull;
    }
    return h;
}

static double effectQualityAutoMedian(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    if ((values.size() & 1u) != 0u) return values[middle];
    return (values[middle - 1] + values[middle]) * 0.5;
}

static NSString* effectQualityAutoCacheKey(uint64_t fingerprint) {
    return [NSString stringWithFormat:@"scene_macos.effectQualityAuto.v2.%016llx",
                                      (unsigned long long)fingerprint];
}

uint64_t MetalRenderer::effectQualityAutoFingerprint() const {
    uint64_t hash = 1469598103934665603ull;
    auto appendBytes = [&](const void* bytes, size_t size) {
        hash = fnv1a64_update(hash, static_cast<const uint8_t*>(bytes), size);
    };
    auto appendValue = [&](const auto& value) {
        appendBytes(&value, sizeof(value));
    };
    auto appendString = [&](const std::string& value) {
        const uint64_t size = (uint64_t)value.size();
        appendValue(size);
        if (!value.empty()) appendBytes(value.data(), value.size());
    };

    appendString("effect-quality-auto-v2");
    NSString* deviceName = m_device.name ?: @"unknown";
    appendString(deviceName.UTF8String ? deviceName.UTF8String : "unknown");
    appendValue(m_w);
    appendValue(m_h);
    appendValue(m_renderW);
    appendValue(m_renderH);
    appendValue(m_scene.orthoSize.x);
    appendValue(m_scene.orthoSize.y);
    appendValue(m_options.enableAggressiveOptimization);
    appendValue(m_options.outputScalingMode);
    appendValue(m_options.enableDeferredFinalRoi);
    appendValue(m_options.enableLazyImagePingRts);
    appendValue(m_options.enablePuppetEffectCompaction);
    appendValue(m_options.enablePuppetSparseTemporalEffects);
    appendValue(m_options.msaaSampleCount);
    appendValue(m_options.metalfxPolicy);
    appendValue(m_options.metalfxScale);
    appendValue(m_options.enableDynamicResolution);
    appendValue(m_options.enableLoadActionDontCare);
    appendValue(m_options.enableGodraysSamplePairing);
    appendValue(m_options.enableTextSupersampling);
    appendValue(m_options.maskBoundaryReconstructionQuality);
    for (const char* envName : {
             "SCENE_EFFECT_RT_SCALE",
             "SCENE_SHINE_RT_SCALE",
             "SCENE_DEFERRED_FINAL_RT_SCALE",
             "SCENE_DEFERRED_FINAL_LOCAL_RT",
         }) {
        const char* value = ::getenv(envName);
        appendString(envName);
        appendString(value ? value : "");
    }

    const uint64_t objectCount = (uint64_t)m_scene.objects.size();
    appendValue(objectCount);
    for (const auto& obj : m_scene.objects) {
        appendValue(obj.id);
        appendString(obj.name);
        appendValue(obj.size.x);
        appendValue(obj.size.y);
        appendValue(obj.fullscreen);
        appendValue(obj.textLayer);
        appendString(obj.puppetFile);
        const uint64_t passCount = (uint64_t)obj.effectPasses.size();
        appendValue(passCount);
        for (const auto& pass : obj.effectPasses) {
            appendString(pass.shaderName);
            appendValue(pass.type);
            for (const auto& texture : pass.textures) {
                appendValue(texture.index);
                appendString(texture.name);
                appendString(texture.fallbackName);
            }
            for (const auto& [slot, name] : pass.binds) {
                appendValue(slot);
                appendString(name);
            }
        }
    }
    return hash;
}

void MetalRenderer::resetEffectQualityAutoCalibration() {
    m_effectQualityAuto = std::make_shared<EffectQualityAutoState>();
    m_needsRedraw = true;
    invalidateTemporalMotionHistory(
        TemporalHistoryInvalidationReason::RouteChange);
    m_fiSchedule.reset();
    m_fiHistoryResetPending = true;
}

void MetalRenderer::prepareEffectQualityAutoIfNeeded() {
    if (m_options.dynamicDistortionQuality != DynamicDistortionQuality::Auto ||
        m_w <= 0 || m_h <= 0 || m_renderW <= 0 || m_renderH <= 0) {
        return;
    }
    if (!m_effectQualityAuto) resetEffectQualityAutoCalibration();

    auto state = m_effectQualityAuto;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->initialized) return;
    }

    const auto candidate = analyzeEffectQualityAutoCandidate(m_scene, m_assets);
    const uint64_t fingerprint = effectQualityAutoFingerprint();
    const bool cacheEnabled =
        SceneRuntime::envFlag("SCENE_EFFECT_QUALITY_AUTO_CACHE", true) &&
        !SceneRuntime::envFlag("SCENE_EFFECT_QUALITY_AUTO_FORCE_CANDIDATE", false);

    if (cacheEnabled) {
        id cached = [[NSUserDefaults standardUserDefaults]
            objectForKey:effectQualityAutoCacheKey(fingerprint)];
        if ([cached isKindOfClass:[NSNumber class]]) {
            const NSInteger raw = [(NSNumber*)cached integerValue];
            if (raw == 0 || raw == 1) {
                std::lock_guard<std::mutex> lock(state->mutex);
                state->initialized = true;
                state->completed = true;
                state->candidate = candidate.eligible;
                state->cacheEnabled = true;
                state->fingerprint = fingerprint;
                state->savedScreenEquivalents = candidate.savedScreenEquivalents;
                state->dynamicObjects = candidate.dynamicObjects;
                state->dynamicPasses = candidate.dynamicPasses;
                state->effective = raw == 1
                    ? DynamicDistortionQuality::Balanced
                    : DynamicDistortionQuality::Off;
                sLog.out("[EffectQualityAuto] cacheHit=1 decision=",
                         raw == 1 ? "medium" : "high",
                         " fingerprint=0x", std::hex, fingerprint, std::dec);
                return;
            }
        }
    }

    bool staticReject = false;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->initialized) return;
        state->initialized = true;
        state->candidate = candidate.eligible;
        state->cacheEnabled = cacheEnabled;
        state->fingerprint = fingerprint;
        state->savedScreenEquivalents = candidate.savedScreenEquivalents;
        state->dynamicObjects = candidate.dynamicObjects;
        state->dynamicPasses = candidate.dynamicPasses;
        if (!candidate.eligible) {
            state->completed = true;
            state->effective = DynamicDistortionQuality::Off;
            staticReject = true;
        }
    }

    sLog.out("[EffectQualityAuto] candidate=", candidate.eligible ? 1 : 0,
             " dynamicObjects=", candidate.dynamicObjects,
             " dynamicPasses=", candidate.dynamicPasses,
             " maskedObjects=", candidate.maskedObjects,
             " savedScreenEq=", candidate.savedScreenEquivalents,
             " fingerprint=0x", std::hex, fingerprint, std::dec);
    if (staticReject) {
        if (cacheEnabled) {
            [[NSUserDefaults standardUserDefaults]
                setObject:@0 forKey:effectQualityAutoCacheKey(fingerprint)];
        }
        sLog.out("[EffectQualityAuto] decision=high reason=static_prefilter");
    }
}

bool MetalRenderer::effectQualityAutoCalibrationActive() const {
    if (m_options.dynamicDistortionQuality != DynamicDistortionQuality::Auto) return false;
    auto state = m_effectQualityAuto;
    if (!state) return true;
    std::lock_guard<std::mutex> lock(state->mutex);
    return !state->completed;
}

DynamicDistortionQuality MetalRenderer::effectQualityForNextRealFrame(
    bool& collectSample,
    std::shared_ptr<EffectQualityAutoState>& sampleState) {
    collectSample = false;
    sampleState.reset();
    if (m_options.dynamicDistortionQuality != DynamicDistortionQuality::Auto) {
        return m_options.dynamicDistortionQuality;
    }

    prepareEffectQualityAutoIfNeeded();
    finishEffectQualityAutoIfReady();
    auto state = m_effectQualityAuto;
    if (!state) return DynamicDistortionQuality::Off;

    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->completed || !state->candidate) return state->effective;

    const int frame = state->scheduleIndex++;
    DynamicDistortionQuality quality = DynamicDistortionQuality::Off;
    // A-B-B-A layout with one unmeasured warm-up after every tier switch:
    // H(warm), Hx2, M(warm), Mx4, H(warm), Hx2.
    if (frame == 0 || frame == 3 || frame == 8) {
        quality = (frame == 3)
            ? DynamicDistortionQuality::Balanced
            : DynamicDistortionQuality::Off;
    } else if ((frame >= 1 && frame <= 2) || (frame >= 9 && frame <= 10)) {
        quality = DynamicDistortionQuality::Off;
        collectSample = true;
    } else if (frame >= 4 && frame <= 7) {
        quality = DynamicDistortionQuality::Balanced;
        collectSample = true;
    } else if (state->highSamples.size() < 4) {
        quality = DynamicDistortionQuality::Off;
        collectSample = true;
    } else if (state->mediumSamples.size() < 4) {
        quality = DynamicDistortionQuality::Balanced;
        collectSample = true;
    }
    if (collectSample) sampleState = state;
    return quality;
}

void MetalRenderer::finishEffectQualityAutoIfReady() {
    auto state = m_effectQualityAuto;
    if (!state || m_options.dynamicDistortionQuality != DynamicDistortionQuality::Auto) return;

    bool finished = false;
    bool cacheEnabled = false;
    uint64_t fingerprint = 0;
    bool accepted = false;
    const char* reason = "gpu_gain_below_threshold";
    double highGpu = 0.0;
    double mediumGpu = 0.0;
    double highCpu = 0.0;
    double mediumCpu = 0.0;
    double highRender = 0.0;
    double mediumRender = 0.0;
    double highEffect = 0.0;
    double mediumEffect = 0.0;
    size_t highSampleCount = 0;
    size_t mediumSampleCount = 0;

    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->completed || state->highSamples.size() < 4 ||
            state->mediumSamples.size() < 4) {
            return;
        }

        auto metric = [](const auto& samples, auto getter) {
            std::vector<double> values;
            values.reserve(samples.size());
            for (const auto& sample : samples) values.push_back((double)getter(sample));
            return effectQualityAutoMedian(std::move(values));
        };
        highGpu = metric(state->highSamples, [](const auto& s) { return s.gpuMs; });
        mediumGpu = metric(state->mediumSamples, [](const auto& s) { return s.gpuMs; });
        highCpu = metric(state->highSamples, [](const auto& s) { return s.cpuMs; });
        mediumCpu = metric(state->mediumSamples, [](const auto& s) { return s.cpuMs; });
        highRender = metric(state->highSamples, [](const auto& s) { return s.renderEncoders; });
        mediumRender = metric(state->mediumSamples, [](const auto& s) { return s.renderEncoders; });
        highEffect = metric(state->highSamples, [](const auto& s) { return s.effectEncoders; });
        mediumEffect = metric(state->mediumSamples, [](const auto& s) { return s.effectEncoders; });
        highSampleCount = state->highSamples.size();
        mediumSampleCount = state->mediumSamples.size();

        const bool topologySafe = mediumRender <= highRender && mediumEffect <= highEffect;
        const double absoluteGain = highGpu - mediumGpu;
        const double relativeGain = highGpu > 0.0 ? absoluteGain / highGpu : 0.0;
        const bool gpuWin = absoluteGain >= 0.25 && relativeGain >= 0.08;
        // CPU encode time is noisier than command-buffer GPU time during the
        // first few live frames. Allow a sub-0.5ms fluctuation, or up to 5% of
        // the measured GPU saving, while still rejecting material regressions.
        // The independent encoder-topology gate remains exact.
        const double cpuRegression = std::max(0.0, mediumCpu - highCpu);
        const double cpuTolerance = std::max(0.50, absoluteGain * 0.05);
        const bool cpuSafe = mediumCpu <= highCpu * 1.25 ||
                             cpuRegression <= cpuTolerance;
        accepted = topologySafe && cpuSafe && gpuWin;
        if (!topologySafe) reason = "encoder_topology_regression";
        else if (!cpuSafe) reason = "cpu_regression";
        else if (gpuWin) reason = "measured_gpu_win";

        state->effective = accepted
            ? DynamicDistortionQuality::Balanced
            : DynamicDistortionQuality::Off;
        state->completed = true;
        cacheEnabled = state->cacheEnabled;
        fingerprint = state->fingerprint;
        finished = true;
    }

    if (!finished) return;
    if (cacheEnabled) {
        [[NSUserDefaults standardUserDefaults]
            setObject:(accepted ? @1 : @0)
               forKey:effectQualityAutoCacheKey(fingerprint)];
    }
    invalidateTemporalMotionHistory(
        TemporalHistoryInvalidationReason::RouteChange);
    m_fiSchedule.reset();
    m_fiHistoryResetPending = true;
    m_dynResEmaMs = 0.0;
    m_lastGpuMs.store(0.0, std::memory_order_relaxed);
    m_needsRedraw = true;
    sLog.out("[EffectQualityAuto] decision=", accepted ? "medium" : "high",
             " reason=", reason,
             " gpuMs{high=", highGpu, " medium=", mediumGpu, "}",
             " cpuMs{high=", highCpu, " medium=", mediumCpu, "}",
             " renderEnc{high=", highRender, " medium=", mediumRender, "}",
             " effectEnc{high=", highEffect, " medium=", mediumEffect, "}",
             " samples{high=", highSampleCount,
             " medium=", mediumSampleCount, "}");
}

static bool textureStatsEnabled() {
    const char* s = ::getenv("SCENE_TEXTURE_STATS");
    return s && s[0] != '\0' && !(s[0] == '0' && s[1] == '\0');
}

static double textureStatsIntervalSeconds() {
    const char* s = ::getenv("SCENE_TEXTURE_STATS_INTERVAL");
    if (!s || !s[0]) return 2.0;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s || v < 0.0) return 2.0;
    return v;
}

static std::string textureStatsSummary(const TextureMemoryStats& stats) {
    std::ostringstream oss;
    oss << "total=" << stats.totalTextureCount
        << " file=" << stats.fileTextureCount
        << " video=" << stats.videoTextureCount
        << " rt=" << stats.renderTargetCount
        << " resolve=" << stats.resolveTextureCount
        << " missing=" << stats.missingTextureCount
        << " estMiB=" << std::fixed << std::setprecision(1) << bytesToMiB(stats.totalEstimatedBytes);
    return oss.str();
}

static std::string textureFormatBreakdown(const TextureMemoryStats& stats, size_t limit = 8) {
    std::vector<std::pair<std::string, size_t>> formats;
    formats.reserve(stats.bytesByPixelFormat.size());
    for (const auto& [format, bytes] : stats.bytesByPixelFormat) {
        formats.emplace_back(format, bytes);
    }
    std::sort(formats.begin(), formats.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });

    std::ostringstream oss;
    size_t emitted = 0;
    for (const auto& [format, bytes] : formats) {
        if (emitted >= limit) {
            oss << " ...";
            break;
        }
        const auto countIt = stats.countByPixelFormat.find(format);
        const size_t count = (countIt != stats.countByPixelFormat.end()) ? countIt->second : 0;
        if (emitted > 0) oss << " | ";
        oss << format << ":n=" << count
            << ",MiB=" << std::fixed << std::setprecision(1) << bytesToMiB(bytes);
        emitted += 1;
    }
    if (formats.empty()) {
        oss << "none";
    }
    return oss.str();
}

static std::string textureTopRecords(const TextureMemoryStats& stats, size_t limit = 8) {
    std::vector<TextureMemoryRecord> records = stats.records;
    std::sort(records.begin(), records.end(), [](const auto& a, const auto& b) {
        if (a.estimatedBytes != b.estimatedBytes) return a.estimatedBytes > b.estimatedBytes;
        return a.name < b.name;
    });

    std::ostringstream oss;
    size_t emitted = 0;
    for (const auto& record : records) {
        if (emitted >= limit) {
            oss << " ...";
            break;
        }
        if (emitted > 0) oss << " | ";
        oss << record.category << ":" << record.name
            << " " << record.width << "x" << record.height;
        if (record.sampleCount > 1) {
            oss << "xMSAA" << record.sampleCount;
        }
        oss << " " << record.pixelFormat
            << " " << std::fixed << std::setprecision(1) << bytesToMiB(record.estimatedBytes) << "MiB";
        emitted += 1;
    }
    if (records.empty()) {
        oss << "none";
    }
    return oss.str();
}

static std::string videoResourceSummary(const TextureMemoryStats& stats) {
    const VideoResourceMemoryStats& video = stats.videoResources;
    std::ostringstream oss;
    oss << "inflight=" << video.inFlightConversionCount
        << " uniqueBGRA=" << stats.videoTextureCount
        << " decoderSurfaces=" << video.decoderSurfaceCount
        << " decoderMiB=" << bytesToMiB(video.decoderSurfaceEstimatedBytes)
        << " loaderAccountedMiB="
        << (bytesToMiB(stats.totalEstimatedBytes) +
            bytesToMiB(video.decoderSurfaceEstimatedBytes))
        << " planeViews=" << video.planeViewCount
        << " planeLogicalMiB="
        << bytesToMiB(video.planeLogicalEstimatedBytes)
        << " pixelBuffers=" << video.pixelBufferReferenceCount
        << " cvCaches=" << video.textureCacheCount
        << " roleRefs=" << video.roleReferenceCount
        << " identityAliases=" << video.sharedIdentityAliasCount
        << " invalid=" << video.invalidDescriptorCount
        << " conflicts=" << video.descriptorConflictCount
        << " overflow=" << (video.estimatedBytesOverflowed ? 1 : 0);
    return oss.str();
}

static std::uint32_t temporalMotionBoundedItemCount(std::size_t count) {
    return count > static_cast<std::size_t>(
                       std::numeric_limits<std::uint32_t>::max())
        ? std::numeric_limits<std::uint32_t>::max()
        : static_cast<std::uint32_t>(count);
}

// The first dedicated Puppet slice intentionally does not claim object-level
// transforms, parallax, models, particles, or script-authored geometry. Bone
// deformation and supported shader-domain effects are painter-ordered by
// SceneRenderer; every unsupported shader path is observed after the render
// and turns the interval into DiscardHistory. The older global shader-motion
// switch is diagnostic and retains its broader contract.
static bool dedicatedPuppetMotionSceneCompatible(
    const SceneRuntime::SceneRuntime& scene,
    bool particlesIsolatedToLateOverlay) {
    if ((scene.parallax.enabled &&
         std::abs(scene.parallax.amount) > 1.0e-6f) ||
        scene.scriptRuntime != nullptr ||
        !scene.models.empty() ||
        (!scene.particles.empty() && !particlesIsolatedToLateOverlay) ||
        !scene.videoControls.empty() || !scene.composeGroups.empty()) {
        return false;
    }
    for (const auto& object : scene.objects) {
        if (object.originAnimation || object.scaleAnimation ||
            object.audioScale || object.audioAnglesZ) {
            return false;
        }
    }
    for (const auto& [id, node] : scene.nodeTransforms) {
        (void)id;
        if (node.originAnimation || node.scaleAnimation || node.audioScale) {
            return false;
        }
    }
    return true;
}

static TemporalTransientSplitFacts temporalTransientSplitFacts(
    const SceneRuntime::SceneRuntime& scene,
    bool requested,
    bool rendererAvailable,
    std::vector<TemporalTransientParticleFacts>& particleFacts) {
    TemporalTransientSplitFacts facts;
    particleFacts.clear();
    particleFacts.reserve(scene.particles.size());
    facts.requested = requested;
    facts.rendererAvailable = rendererAvailable;
    facts.particleSystems =
        temporalMotionBoundedItemCount(scene.particles.size());
    facts.modelObjects = temporalMotionBoundedItemCount(scene.models.size());
    facts.composeGroups =
        temporalMotionBoundedItemCount(scene.composeGroups.size());
    facts.capturedScripts =
        temporalMotionBoundedItemCount(scene.capturedScripts.size());
    facts.videoContentPresent = !scene.videoControls.empty();
    facts.sceneBloomPresent = scene.bloom.enabled;

    for (const auto& object : scene.objects) {
        facts.maximumImageSceneIndex =
            std::max(facts.maximumImageSceneIndex, object.sceneIndex);
    }

    std::unordered_set<int> particleIds;
    particleIds.reserve(scene.particles.size());
    for (const auto& particle : scene.particles) {
        particleIds.insert(particle.id);
    }
    std::unordered_set<int> scriptBoundParticleIds;
    scriptBoundParticleIds.reserve(scene.particles.size());
    for (const auto& script : scene.capturedScripts) {
        if (particleIds.contains(script.objId)) {
            scriptBoundParticleIds.insert(script.objId);
        }
        if (temporalTransientScriptHasCrossLayerRisk(script.source)) {
            facts.crossLayerRiskScripts = temporalMotionBoundedItemCount(
                static_cast<std::size_t>(facts.crossLayerRiskScripts) + 1u);
        }
    }
    facts.scriptBoundParticleSystems = temporalMotionBoundedItemCount(
        scriptBoundParticleIds.size());
    facts.scriptContentPresent = facts.crossLayerRiskScripts != 0;
    std::unordered_set<int> relationshipParticipants;
    relationshipParticipants.reserve(scene.particles.size());
    auto noteParticleRelationship = [&](int sourceId, int referencedId) {
        relationshipParticipants.insert(sourceId);
        if (particleIds.contains(referencedId)) {
            relationshipParticipants.insert(referencedId);
        }
    };
    for (const auto& particle : scene.particles) {
        if (particle.parentId >= 0) {
            noteParticleRelationship(particle.id, particle.parentId);
        }
        if (particle.visibilitySourceParticleId >= 0) {
            noteParticleRelationship(
                particle.id, particle.visibilitySourceParticleId);
        }
        if (particle.spawnerSourceId >= 0 ||
            particle.emitAtSpawnerParents) {
            noteParticleRelationship(particle.id, particle.spawnerSourceId);
        }
        for (const int dependency : particle.dependencies) {
            noteParticleRelationship(particle.id, dependency);
        }
    }
    // Fail closed when another renderable treats a particle as its parent or
    // dependency. Moving that particle across Temporal/FI would otherwise
    // separate a scene-graph pair even though the particle itself carries no
    // outward reference.
    auto noteExternalParticleReferences = [&](const auto& renderable) {
        if (particleIds.contains(renderable.parentId)) {
            relationshipParticipants.insert(renderable.parentId);
        }
        for (const int dependency : renderable.dependencies) {
            if (particleIds.contains(dependency)) {
                relationshipParticipants.insert(dependency);
            }
        }
    };
    for (const auto& object : scene.objects) {
        noteExternalParticleReferences(object);
    }
    for (const auto& model : scene.models) {
        noteExternalParticleReferences(model);
    }
    auto particleUsesPointerLock = [&](const auto& self,
                                       const SceneRuntime::SceneParticleObject& particle,
                                       int depth) -> bool {
        if (depth > 32) return true;
        const auto locked = [](const auto& points) {
            return std::any_of(
                points.begin(), points.end(),
                [](const auto& point) { return point.lockToPointer; });
        };
        if (locked(particle.controlPoints) ||
            locked(particle.instanceControlPoints)) {
            return true;
        }
        for (const auto& child : particle.children) {
            if (child.definition && self(self, *child.definition, depth + 1)) {
                return true;
            }
        }
        return false;
    };
    for (const auto& particle : scene.particles) {
        facts.minimumParticleSceneIndex =
            std::min(facts.minimumParticleSceneIndex, particle.sceneIndex);
        const bool unsupported =
            particle.composeTintEnabled || particle.composeMaskEnabled ||
            particle.normalmapEnabled || particle.refractEnabled ||
            particle.lightingEnabled || particle.fogEnabled ||
            particle.usesPerspectiveProjection || particle.alphaToCoverage ||
            particle.hasParallaxDepth ||
            scriptBoundParticleIds.contains(particle.id) ||
            relationshipParticipants.contains(particle.id) ||
            particle.rendererType ==
                SceneRuntime::SceneParticleObject::RendererType::Unknown;
        const bool pointerLinked = particleUsesPointerLock(
            particleUsesPointerLock, particle, 0);
        particleFacts.push_back({
            .id = particle.id,
            .sceneIndex = particle.sceneIndex,
            .lateOverlayCompatible = !unsupported,
            .pointerLinked = pointerLinked,
        });
        if (pointerLinked) {
            facts.pointerLinkedParticleSystems = temporalMotionBoundedItemCount(
                static_cast<std::size_t>(
                    facts.pointerLinkedParticleSystems) + 1u);
        }
        if (unsupported) {
            facts.unsupportedParticleSystems = temporalMotionBoundedItemCount(
                static_cast<std::size_t>(facts.unsupportedParticleSystems) + 1u);
        }
    }
    return facts;
}

// P2 sources remain structural. The opt-in P3 ordinary-object provider replaces
// its transform disposition/count with renderer-authored sparse geometry and a
// display-pixel coverage estimate. Puppet/model sources stay explicit unknowns
// until their own providers land. Particle content is stronger: until P5 can
// retain stable identities or split it into a late overlay, every real frame
// discards Temporal history instead of sampling an unverifiable previous state.
static TemporalMotionSourceSummary summarizeTemporalMotionSources(
    const SceneRuntime::SceneRuntime& scene,
    bool temporalMotionConsumersActive,
    bool temporalShaderMotionActive,
    bool shaderMotionUnsupported,
    bool puppetMotionProviderActive,
    const TemporalPuppetMotionFrameObservation* puppetMotionObservation,
    bool objectMotionProviderEnabled,
    bool objectMotionProviderEncodeReady,
    const TemporalObjectMotionFrame* objectMotionFrame,
    std::uint32_t historyParticleSystems,
    std::uint32_t lateOverlayParticleSystems,
    TemporalMotionValidity historyParticleValidity) {
    TemporalMotionSourceSummary summary;
    summary.temporalMotionConsumersActive = temporalMotionConsumersActive;
    summary.globalParallaxPresent = scene.parallax.enabled;

    std::size_t transformCandidates = scene.models.size();
    std::size_t puppetCandidates = 0;
    for (const auto& object : scene.objects) {
        if (object.originAnimation ||
            object.scaleAnimation ||
            object.audioScale ||
            object.audioAnglesZ) {
            ++transformCandidates;
        }
        if (!object.puppetFile.empty()) ++puppetCandidates;
    }
    for (const auto& [id, node] : scene.nodeTransforms) {
        (void)id;
        if (node.originAnimation || node.scaleAnimation || node.audioScale) {
            ++transformCandidates;
        }
    }
    summary.objectTransformCandidates =
        temporalMotionBoundedItemCount(transformCandidates);
    if (objectMotionProviderEnabled && objectMotionFrame != nullptr) {
        summary.objectTransformCandidates = std::max(
            summary.objectTransformCandidates,
            objectMotionFrame->candidateCount);
        summary.objectTransformValidity =
            objectMotionFrame->aggregateValidity();
        summary.objectTransformPixelSamples =
            objectMotionFrame->pixelSampleCount;
        if (objectMotionFrame->candidateCount == 0 &&
            transformCandidates != 0 &&
            summary.objectTransformValidity ==
                TemporalMotionValidity::Valid) {
            summary.objectTransformValidity =
                TemporalMotionValidity::Unknown;
        }
        // SceneModelObject does not yet emit final clip geometry through the
        // P3 image provider. Keep the combined source fail-open-for-render but
        // explicitly unknown in the coverage ledger rather than claiming full
        // transform coverage because ordinary image count happens to be larger.
        if (!scene.models.empty() &&
            summary.objectTransformValidity ==
                TemporalMotionValidity::Valid) {
            summary.objectTransformValidity =
                TemporalMotionValidity::Unknown;
        }
        if (!objectMotionProviderEncodeReady &&
            summary.objectTransformValidity ==
                TemporalMotionValidity::Valid) {
            // A structurally valid sparse frame is still unusable if a source
            // index/object/texture binding is missing. Keep the ledger honest
            // and let the established legacy pass handle this interval.
            summary.objectTransformValidity =
                TemporalMotionValidity::Unknown;
        }
    }
    summary.puppetCandidates =
        temporalMotionBoundedItemCount(puppetCandidates);
    if (puppetMotionProviderActive && puppetMotionObservation != nullptr) {
        summary.puppetCandidates = std::max(
            summary.puppetCandidates,
            puppetMotionObservation->candidateObjects);
        summary.puppetValidity = puppetMotionObservation->representable()
            ? TemporalMotionValidity::Valid
            : TemporalMotionValidity::DiscardHistory;
    }
    summary.shaderDomainPresent = scene.sceneHasShaderDomainMotion;
    summary.shaderMotionActive = temporalShaderMotionActive;
    summary.shaderMotionUnsupported = shaderMotionUnsupported;
    summary.particleSystems = historyParticleSystems;
    summary.lateOverlayParticleSystems = lateOverlayParticleSystems;
    if (summary.particleSystems != 0) {
        summary.particleValidity = historyParticleValidity;
    }

    // A live script runtime can mutate typed transform/effect bindings beyond
    // the authored keyframe fields counted above. P3 will replace this generic
    // marker with per-object previous/current transform providers.
    summary.unclassifiedRuntimeMotion = scene.scriptRuntime != nullptr;
    return summary;
}

MetalRenderer::MetalRenderer(CAMetalLayer* layer,
                             SceneRuntime::SceneRuntime& scene,
                                                         WallpaperEngine::Assets::AssetLocator& assets,
                                                         const MetalRendererOptions& options)
    : m_layer(layer),
      m_device(MTLCreateSystemDefaultDevice()),
      m_queue([m_device newCommandQueue]),
      m_scene(scene),
            m_assets(assets),
            m_options(options) {

    m_metalfxAuto = std::make_shared<MetalFXAutoPolicy>();
    m_gpuTimingAccumulator = std::make_shared<GpuTimingAccumulator>();

    m_layer.device = m_device;
    m_layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    // R7 opt-in: FI and Temporal still blit into the drawable and therefore
    // require framebufferOnly=NO. Plain rendering already presents through a
    // render pass; Spatial uses presentDisplayTexture() below.
    m_framebufferOnlyPresent =
        framebufferOnlyPresentRequested() &&
        !m_options.enableFrameInterpolation &&
        !metalfxTemporalRequested();
    m_layer.framebufferOnly = m_framebufferOnlyPresent ? YES : NO;
    if (framebufferOnlyPresentRequested()) {
        sLog.out("[Present-R7] framebufferOnly=", m_framebufferOnlyPresent ? 1 : 0,
                 " enableFI=", m_options.enableFrameInterpolation ? 1 : 0,
                 " temporal=", metalfxTemporalRequested() ? 1 : 0);
    }

    m_rts = std::make_unique<RenderTargetPool>(m_device, m_scene.rts);
    // Each MetalRenderer owns its own pipeline cache so that destroying
    // the renderer fully releases all compiled pipelines from the old wallpaper.
    m_pso = std::make_shared<MetalPipelineCache>(m_device);
    m_textures = std::make_unique<Assets::TextureLoader>(m_device, m_queue);
    m_sceneRenderer = std::make_unique<SceneRuntime::SceneRenderer>(m_device, *m_rts, *m_pso, *m_textures);
    SceneRuntime::setLoadActionDontCareEnabled(m_options.enableLoadActionDontCare);
    m_sceneRenderer->setGodraysSamplePairingEnabled(m_options.enableGodraysSamplePairing);
    m_sceneRenderer->setShaderMotionInjectionEnabled(
        shaderMotionInjectionEnabled() || temporalPuppetMotionEnabled() ||
        temporalParticleReactiveEnabled() ||
        temporalParticleMotionEnabled());
    m_sceneLikelyDynamic = sceneLikelyDynamic(m_scene, m_assets) ||
        SceneRuntime::envFlag("SCENE_CONTENT_QUIET_FORCE_DYNAMIC", false);
    m_contentQuiet = newContentAwareQuietState(
        m_device, m_scene, m_sceneLikelyDynamic.load(std::memory_order_relaxed));
    m_temporalMotionPlan = m_temporalMotionHistory.reset(
        TemporalHistoryInvalidationReason::WallpaperChange);
    m_sceneHasPuppetMotion = std::any_of(
        m_scene.objects.begin(),
        m_scene.objects.end(),
        [](const auto& object) {
            return !object.puppetFile.empty() ||
                   object.puppetController != nullptr;
        });
    m_sceneParticleSystemCount =
        temporalMotionBoundedItemCount(m_scene.particles.size());
    std::vector<TemporalTransientParticleFacts> transientParticleFacts;
    const TemporalTransientSplitFacts transientSplitFacts =
        temporalTransientSplitFacts(
            m_scene,
            SceneRuntime::envFlag(
                "SCENE_TEMPORAL_TRANSIENT_SPLIT", false),
            m_sceneRenderer != nullptr,
            transientParticleFacts);
    m_transientSplitPlan =
        planTemporalTransientSplit(
            transientSplitFacts, transientParticleFacts);
    m_temporalParticleReactiveIds.reserve(
        m_transientSplitPlan.historyParticleSystems);
    for (const auto& particle : m_scene.particles) {
        if (!std::binary_search(
                m_transientSplitPlan.lateOverlayParticleIds.begin(),
                m_transientSplitPlan.lateOverlayParticleIds.end(),
                particle.id)) {
            m_temporalParticleReactiveIds.push_back(particle.id);
        }
    }
    std::sort(m_temporalParticleReactiveIds.begin(),
              m_temporalParticleReactiveIds.end());
    if (m_transientSplitPlan.requested ||
        SceneRuntime::envFlag(
            "SCENE_TEMPORAL_TRANSIENT_SPLIT_TRACE", false)) {
        sLog.out("[TemporalTransientSplit] requested=",
                 m_transientSplitPlan.requested ? 1 : 0,
                 " active=", m_transientSplitPlan.active ? 1 : 0,
                 " reason=",
                 temporalTransientSplitBlockReasonName(
                     m_transientSplitPlan.blockReason),
                 " particleSystems=",
                 m_transientSplitPlan.particleSystems,
                 " unsupportedParticles=",
                 m_transientSplitPlan.unsupportedParticleSystems,
                 " pointerLinkedParticles=",
                 transientSplitFacts.pointerLinkedParticleSystems,
                 " models=",
                 transientSplitFacts.modelObjects,
                 " composeGroups=",
                 transientSplitFacts.composeGroups,
                 " capturedScripts=",
                 transientSplitFacts.capturedScripts,
                 " crossLayerRiskScripts=",
                 transientSplitFacts.crossLayerRiskScripts,
                 " scriptBoundParticles=",
                 transientSplitFacts.scriptBoundParticleSystems,
                 " video=",
                 transientSplitFacts.videoContentPresent ? 1 : 0,
                 " sceneBloom=",
                 transientSplitFacts.sceneBloomPresent ? 1 : 0,
                 " historyParticles=",
                 m_transientSplitPlan.historyParticleSystems,
                 " lateOverlayParticles=",
                 m_transientSplitPlan.lateOverlayParticleSystems,
                 " lateOverlayPointerLinked=",
                 m_transientSplitPlan.lateOverlayPointerLinkedParticleSystems,
                 " minParticleSceneIndex=",
                 transientSplitFacts.minimumParticleSceneIndex,
                 " maxImageSceneIndex=",
                 transientSplitFacts.maximumImageSceneIndex);
    }
    m_needsRedraw = true;

    m_startTime = CFAbsoluteTimeGetCurrent();
    m_lastInteractionTime = m_startTime;

    if (cacheDebugEnabled()) {
        sLog.out("[CacheDebug] MetalRenderer ctor metal pipelines=", (m_pso ? m_pso->pipelineCount() : 0),
                 " textureCache=", (m_textures ? m_textures->cacheSize() : 0),
                 " videoCache=", (m_textures ? m_textures->videoCount() : 0),
                 " videoProbeCache=", (m_textures ? m_textures->videoProbeCount() : 0),
                 " missingTextureCache=", (m_textures ? m_textures->missingTextureCount() : 0));
    }
}

MetalRenderer::~MetalRenderer() {
    @autoreleasepool {
        if (cacheDebugEnabled()) {
            sLog.out("[CacheDebug] MetalRenderer dtor beforeReset metal pipelines=", (m_pso ? m_pso->pipelineCount() : 0),
                     " textureCache=", (m_textures ? m_textures->cacheSize() : 0),
                     " videoCache=", (m_textures ? m_textures->videoCount() : 0),
                     " videoProbeCache=", (m_textures ? m_textures->videoProbeCount() : 0),
                     " missingTextureCache=", (m_textures ? m_textures->missingTextureCount() : 0));
        }

        // Drain the command queue: commit an empty buffer and wait for it.
        if (m_queue) {
            id<MTLCommandBuffer> drain = [m_queue commandBuffer];
            if (drain) {
                [drain commit];
                [drain waitUntilCompleted];
            }
        }

        if (m_layer) {
            m_layer.drawableSize = CGSizeZero;
            m_layer.device = nil;
        }

        clearMetalRendererStaticCaches();

        m_sceneRenderer.reset();
        m_rts.reset();
        m_textures.reset();
        m_pso.reset();

        m_mfxSpatialScaler = nil;
        m_mfxTemporalScaler = nil;
        m_mfxInput = nil;
        m_mfxOutput = nil;
        m_mfxTemporalDepth = nil;
        m_mfxTemporalMotion = nil;
        m_mfxTemporalMvPipeline = nil;
        m_objectMotionPipeline = nil;
        m_objectMotionDepthPipeline = nil;
        m_objectDepthPipeline = nil;
        m_objectDepthReactiveFarPipeline = nil;
        m_mfxFrameInterpolator = nil;
        m_fiPrevColor = nil;
        m_fiCurColor = nil;
        m_fiDepth = nil;
        m_fiMotion = nil;
        m_fiOutput = nil;
        m_contentQuiet.reset();
        m_readback = nil;
        m_maskReadbacks.clear();
        m_queue = nil;
        m_device = nil;
        m_layer = nil;

        malloc_zone_pressure_relief(nullptr, 0);
    }
}

void MetalRenderer::invalidateTemporalMotionHistory(
    TemporalHistoryInvalidationReason reason) {
    m_temporalMotionPlan = m_temporalMotionHistory.reset(reason);
    m_temporalJitterSequence.reset();
    m_temporalStaticShortcut.reset();
    m_temporalStaticShortcutNeedsFrame.store(
        false, std::memory_order_relaxed);
    m_temporalStaticShortcutLastTraceMask = ~std::uint32_t{0};
    m_temporalObjectMotionHistory.reset();
    m_mfxTemporalHistoryResetPending = true;
    // FI color pairs share the same temporal interval contract. Any history
    // invalidation must also drop both the pending replay and the logical
    // prev/current pair; resetting only the MetalFX internal state would still
    // allow a stale color pair to cross the discontinuity.
    m_fiSchedule.reset();
    m_fiParticleMotionAdmission.reset();
    m_fiHistoryResetPending = true;
}

void MetalRenderer::traceTemporalMotionPlan(
    bool temporalActive,
    bool frameInterpolationActive) {
    static const bool kTrace =
        SceneRuntime::envFlag("SCENE_TEMPORAL_MOTION_TRACE", false);
    if (!kTrace) return;

    const TemporalMotionTraceKey key = makeTemporalMotionTraceKey(
        m_temporalMotionPlan,
        temporalActive,
        frameInterpolationActive);
    if (m_lastTemporalMotionTraceKey &&
        *m_lastTemporalMotionTraceKey == key) {
        return;
    }
    m_lastTemporalMotionTraceKey = key;

    const auto& coverage = m_temporalMotionPlan.coverage;
    const std::span<const SceneRuntime::SceneObjectMotionCoverageSource>
        objectCoverageSources = m_sceneRenderer
            ? std::span<const SceneRuntime::SceneObjectMotionCoverageSource>(
                  m_sceneRenderer->lastFrameObjectMotionCoverageSources())
            : std::span<const
                  SceneRuntime::SceneObjectMotionCoverageSource>{};
    const bool objectMotionEncodeReady = objectMotionFrameResourcesReady(
        m_temporalObjectMotionHistory.frame(), objectCoverageSources);
    sLog.out("[TemporalMotion] frame=", m_temporalMotionPlan.currentRealFrameId,
             " prev=", m_temporalMotionPlan.previousRealFrameId,
             " epoch=", m_temporalMotionPlan.historyEpoch,
             " hasPrevious=", m_temporalMotionPlan.hasPreviousRealFrame ? 1 : 0,
             " invalidation=",
             temporalHistoryInvalidationReasonName(
                 m_temporalMotionPlan.invalidationReasons),
             " invalidationMask=",
             static_cast<std::uint32_t>(
                 m_temporalMotionPlan.invalidationReasons),
             " interval=",
             temporalMotionValidityName(
                 m_temporalMotionPlan.intervalValidity),
             " effective=",
             temporalMotionValidityName(
                 m_temporalMotionPlan.effectiveValidity()),
             " sources{valid=", coverage.validSourceMask,
             " unknown=", coverage.unknownSourceMask,
             " discard=", coverage.discardSourceMask,
             "}",
             " items{parallax=",
             coverage.sourceItemCount(
                 TemporalMotionSource::GlobalParallax),
             " transform=",
             coverage.sourceItemCount(
                 TemporalMotionSource::ObjectTransform),
             " puppet=",
             coverage.sourceItemCount(TemporalMotionSource::Puppet),
             " shader=",
             coverage.sourceItemCount(
                 TemporalMotionSource::ShaderDomain),
             " particle=",
             coverage.sourceItemCount(TemporalMotionSource::Particle),
             " lateOverlay=",
             coverage.sourceItemCount(TemporalMotionSource::LateOverlay),
             " other=",
             coverage.sourceItemCount(TemporalMotionSource::Unknown),
             " total=", coverage.totalItems(),
             " pixelSamples=", coverage.totalPixelSamples(),
             "}",
             " objectFrame{candidates=",
             m_temporalObjectMotionHistory.frame().candidateCount,
             " valid=", m_temporalObjectMotionHistory.frame().validCount,
             " unknown=",
             m_temporalObjectMotionHistory.frame().unknownCount,
             " discontinuity=",
             m_temporalObjectMotionHistory.frame().discontinuityCount,
             " duplicate=",
             m_temporalObjectMotionHistory.frame().duplicateCount,
             " quads=", m_temporalObjectMotionHistory.frame().quads.size(),
             " encodeReady=",
             objectMotionEncodeReady ? 1 : 0,
             " complete=",
             m_temporalObjectMotionHistory.frame().observationComplete ? 1 : 0,
             "}",
             " puppetFrame{active=",
             m_lastPuppetMotionObservation.providerActive ? 1 : 0,
             " candidates=",
             m_lastPuppetMotionObservation.candidateObjects,
             " poseReady=",
             m_lastPuppetMotionObservation.poseReadyObjects,
             " encoded=",
             m_lastPuppetMotionObservation.encodedObjects,
             " complete=",
             m_lastPuppetMotionObservation.observationComplete ? 1 : 0,
             " unsupported=",
             m_lastPuppetMotionObservation.shaderMotionUnsupported ? 1 : 0,
             " representable=",
             m_lastPuppetMotionObservation.representable() ? 1 : 0,
             "}",
             " temporalActive=", temporalActive ? 1 : 0,
             " fiActive=", frameInterpolationActive ? 1 : 0);
}

void MetalRenderer::updateOptions(const MetalRendererOptions& options) {
    const bool psteChanged =
        m_options.enablePuppetSparseTemporalEffects !=
        options.enablePuppetSparseTemporalEffects;
    const bool wasEffectQualityAuto =
        m_options.dynamicDistortionQuality == DynamicDistortionQuality::Auto;
    const bool willEffectQualityAuto =
        options.dynamicDistortionQuality == DynamicDistortionQuality::Auto;
    const bool effectQualityAutoConfigChanged =
        m_options.dynamicDistortionQuality != options.dynamicDistortionQuality ||
        m_options.outputScalingMode != options.outputScalingMode ||
        m_options.enableAggressiveOptimization != options.enableAggressiveOptimization ||
        m_options.enableDeferredFinalRoi != options.enableDeferredFinalRoi ||
        m_options.enableLazyImagePingRts != options.enableLazyImagePingRts ||
        m_options.enablePuppetEffectCompaction !=
            options.enablePuppetEffectCompaction ||
        m_options.enablePuppetSparseTemporalEffects !=
            options.enablePuppetSparseTemporalEffects ||
        m_options.msaaSampleCount != options.msaaSampleCount ||
        m_options.metalfxPolicy != options.metalfxPolicy ||
        std::fabs(m_options.metalfxScale - options.metalfxScale) > 0.0001f ||
        m_options.enableDynamicResolution != options.enableDynamicResolution ||
        m_options.enableLoadActionDontCare != options.enableLoadActionDontCare ||
        m_options.enableGodraysSamplePairing != options.enableGodraysSamplePairing ||
        m_options.enableTextSupersampling != options.enableTextSupersampling ||
        m_options.maskBoundaryReconstructionQuality !=
            options.maskBoundaryReconstructionQuality;
    const bool fiChanged = (m_options.enableFrameInterpolation != options.enableFrameInterpolation);
    const bool shaderMotionChanged =
        (m_options.enableShaderMotionInjection != options.enableShaderMotionInjection);
    const bool dynResChanged = (m_options.enableDynamicResolution != options.enableDynamicResolution);
    const bool wasMetalFXAuto =
        m_options.metalfxPolicy == MetalFXRoutingPolicy::Automatic;
    const bool willMetalFXAuto =
        options.metalfxPolicy == MetalFXRoutingPolicy::Automatic;
    const bool wasMetalFXAutoSpatial = wasMetalFXAuto && m_metalfxAuto &&
        m_metalfxAuto->effectiveRoute() == MetalFXAutoRoute::Spatial075;
    const bool metalfxAutoConfigChanged =
        m_options.maxFps != options.maxFps ||
        m_options.enableAdaptiveFrameRate != options.enableAdaptiveFrameRate ||
        effectQualityAutoConfigChanged ||
        m_options.enableFrameInterpolation != options.enableFrameInterpolation ||
        m_options.enableShaderMotionInjection != options.enableShaderMotionInjection;
    bool spatialChanged = (m_options.metalfxPolicy != options.metalfxPolicy) ||
                          (std::fabs(m_options.metalfxScale - options.metalfxScale) > 0.0001f);
    m_options.maxFps = std::max(0.0, options.maxFps);
    m_options.enableAdaptiveFrameRate = options.enableAdaptiveFrameRate;
    m_options.metalfxPolicy = options.metalfxPolicy;
    m_options.metalfxScale = options.metalfxScale;
    m_options.outputScalingMode = options.outputScalingMode;
    m_options.enableAggressiveOptimization = options.enableAggressiveOptimization;
    m_options.dynamicDistortionQuality = options.dynamicDistortionQuality;
    m_options.enableDeferredFinalRoi = options.enableDeferredFinalRoi;
    m_options.enableLazyImagePingRts = options.enableLazyImagePingRts;
    m_options.enablePuppetEffectCompaction =
        options.enablePuppetEffectCompaction;
    m_options.enablePuppetSparseTemporalEffects =
        options.enablePuppetSparseTemporalEffects;
    m_options.msaaSampleCount = options.msaaSampleCount;
    m_options.enableFrameInterpolation = options.enableFrameInterpolation;
    m_options.enableShaderMotionInjection = options.enableShaderMotionInjection;
    m_options.enableDynamicResolution = options.enableDynamicResolution;
    m_options.enableLoadActionDontCare = options.enableLoadActionDontCare;
    m_options.enableGodraysSamplePairing = options.enableGodraysSamplePairing;
    m_options.enableTextSupersampling = options.enableTextSupersampling;
    m_options.maskBoundaryReconstructionQuality =
        options.maskBoundaryReconstructionQuality;
    if ((wasMetalFXAuto || willMetalFXAuto) && metalfxAutoConfigChanged) {
        if (!m_metalfxAuto) {
            m_metalfxAuto = std::make_shared<MetalFXAutoPolicy>();
        } else {
            m_metalfxAuto->reset();
        }
        m_loggedMetalFXAutoDecisionEpoch = 0;
        // A resolved Auto route may currently own 0.75-sized RTs. Rebuild
        // even when the user-visible policy itself did not change so the new
        // A-B-A starts from its fail-closed Native baseline.
        spatialChanged = spatialChanged || wasMetalFXAutoSpatial;
    }
    const bool newFramebufferOnlyPresent =
        framebufferOnlyPresentRequested() &&
        !m_options.enableFrameInterpolation &&
        !metalfxTemporalRequested();
    const bool framebufferOnlyPresentChanged =
        m_framebufferOnlyPresent != newFramebufferOnlyPresent;
    if (framebufferOnlyPresentChanged && m_layer) {
        m_framebufferOnlyPresent = newFramebufferOnlyPresent;
        m_layer.framebufferOnly = m_framebufferOnlyPresent ? YES : NO;
        sLog.out("[Present-R7] framebufferOnly changed=", m_framebufferOnlyPresent ? 1 : 0);
    }
    SceneRuntime::setLoadActionDontCareEnabled(m_options.enableLoadActionDontCare);
    if (m_sceneRenderer) {
        m_sceneRenderer->setGodraysSamplePairingEnabled(m_options.enableGodraysSamplePairing);
        m_sceneRenderer->setShaderMotionInjectionEnabled(
            shaderMotionInjectionEnabled() || temporalPuppetMotionEnabled() ||
            temporalParticleReactiveEnabled());
    }
    if ((wasEffectQualityAuto || willEffectQualityAuto) && effectQualityAutoConfigChanged) {
        resetEffectQualityAutoCalibration();
    }
    if (shaderMotionChanged) {
        invalidateTemporalMotionHistory(
            TemporalHistoryInvalidationReason::RouteChange);
    }
    if (psteChanged && m_sceneRenderer) {
        m_sceneRenderer->purgePuppetSparseEffectCache();
    }
    // Reset the controller when dynamic resolution is toggled so it
    // starts from native and re-converges from a known state.
    if (dynResChanged) {
        m_dynResScale = 1.0f;
        m_dynResEmaMs = 0.0;
        m_dynResLastAdjust = -1.0;
    }
    // Toggling FI, dynamic resolution, or MetalFX spatial at runtime requires
    // rebuilding the interpolator / spatial scaler + RTs.
    if ((fiChanged || dynResChanged || spatialChanged || framebufferOnlyPresentChanged) &&
        m_w > 0 && m_h > 0) {
        drawableSizeChanged(m_w, m_h);
    }
    // A user-visible setting change gets a fresh active grace window. This is
    // intentionally separate from markDirty(): animation/video dirtiness must
    // not permanently prevent a dynamic wallpaper from reaching idle.
    markInteraction();
}

bool MetalRenderer::metalfxTemporalRequested() const {
    const bool uiTemporal =
        m_options.metalfxPolicy == MetalFXRoutingPolicy::Temporal;
    return uiTemporal || SceneRuntime::envFlag("SCENE_METALFX_TEMPORAL", false);
}

bool MetalRenderer::metalfxAutoRequested() const {
    // Diagnostic overrides and independently variable routes cannot be
    // labelled as the fixed Native/Spatial-0.75 experiment.
    return m_options.metalfxPolicy == MetalFXRoutingPolicy::Automatic &&
           !m_options.enableDynamicResolution &&
           !m_options.enableFrameInterpolation &&
           !SceneRuntime::envFlag("SCENE_METALFX_TEMPORAL", false);
}

bool MetalRenderer::metalfxAutoCalibrationActive() const {
    return metalfxAutoRequested() && m_metalfxAuto &&
           m_metalfxAuto->calibrationActive();
}

bool MetalRenderer::spatialUpscaleEnabled() const {
    switch (m_options.metalfxPolicy) {
        case MetalFXRoutingPolicy::Automatic:
            return metalfxAutoRequested() && m_metalfxAuto &&
                   m_metalfxAuto->effectiveRoute() ==
                       MetalFXAutoRoute::Spatial075;
        case MetalFXRoutingPolicy::Native:
            return false;
        case MetalFXRoutingPolicy::Spatial:
        case MetalFXRoutingPolicy::Temporal:
            return true;
    }
    return false;
}

float MetalRenderer::effectiveMetalFXScale() const {
    if (m_options.enableDynamicResolution &&
        (m_options.metalfxPolicy == MetalFXRoutingPolicy::Spatial ||
         m_options.metalfxPolicy == MetalFXRoutingPolicy::Temporal)) {
        return std::clamp(m_dynResScale, 0.6f, 1.0f);
    }
    if (m_options.metalfxPolicy == MetalFXRoutingPolicy::Automatic &&
        spatialUpscaleEnabled()) {
        return 0.75f;
    }
    if (m_options.metalfxPolicy == MetalFXRoutingPolicy::Spatial ||
        m_options.metalfxPolicy == MetalFXRoutingPolicy::Temporal) {
        return std::clamp(m_options.metalfxScale, 0.1f, 1.0f);
    }
    return 1.0f;
}

bool MetalRenderer::metalfxSpatialRouteReady() const {
#if SCENE_HAVE_METALFX
    if (@available(macOS 13.0, *)) {
        // The display-sized fallback output is intentionally lazy. A route is
        // available once its scaler and input exist; drawFrame allocates the
        // fallback only when the scaler cannot write directly into FI history.
        return m_mfxSpatialScaler && m_mfxInput;
    }
#endif
    return false;
}

bool MetalRenderer::metalfxFallbackOutputCompatible(
    MTLTextureUsage requiredUsage) const {
#if SCENE_HAVE_METALFX
    if (@available(macOS 13.0, *)) {
        return m_mfxOutput && m_layer &&
               static_cast<int>(m_mfxOutput.width) == m_w &&
               static_cast<int>(m_mfxOutput.height) == m_h &&
               m_mfxOutput.pixelFormat == m_layer.pixelFormat &&
               (m_mfxOutput.usage & requiredUsage) == requiredUsage;
    }
#else
    (void)requiredUsage;
#endif
    return false;
}

bool MetalRenderer::ensureMetalFXFallbackOutput(
    MTLTextureUsage requiredUsage,
    const char* reason) {
#if SCENE_HAVE_METALFX
    if (@available(macOS 13.0, *)) {
        if (metalfxFallbackOutputCompatible(requiredUsage)) {
            m_mfxFallbackOutputAllocationSuppressed = false;
            return true;
        }
        // One failed private-texture allocation disables this optional route
        // until the next display-resource epoch. Repeating an allocation that
        // just failed on every real frame adds CPU/log pressure exactly when
        // the process is already memory constrained; the native/FI target is
        // the stable fail-closed route in the meantime.
        if (m_mfxFallbackOutputAllocationSuppressed) return false;

        const auto allocationStart = std::chrono::steady_clock::now();
        if (SceneRuntime::envFlag(
                "SCENE_METALFX_FORCE_FALLBACK_ALLOCATION_FAILURE", false)) {
            ++m_mfxFallbackOutputAllocationFailureCount;
            m_mfxFallbackOutputAllocationSuppressed = true;
            sLog.error("[MetalFX-Fallback] allocation forced to fail reason=",
                       reason ? reason : "unknown",
                       " size=", m_w, "x", m_h,
                       " usage=", static_cast<unsigned long long>(requiredUsage));
            return false;
        }
        if (!m_device || !m_layer || m_w <= 0 || m_h <= 0) {
            ++m_mfxFallbackOutputAllocationFailureCount;
            m_mfxFallbackOutputAllocationSuppressed = true;
            sLog.error("[MetalFX-Fallback] allocation precondition failed reason=",
                       reason ? reason : "unknown",
                       " size=", m_w, "x", m_h);
            return false;
        }

        MTLTextureDescriptor* descriptor =
            [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:m_layer.pixelFormat
                                             width:static_cast<NSUInteger>(m_w)
                                            height:static_cast<NSUInteger>(m_h)
                                         mipmapped:NO];
        descriptor.storageMode = MTLStorageModePrivate;
        descriptor.usage = requiredUsage;
        id<MTLTexture> output =
            [m_device newTextureWithDescriptor:descriptor];
        const double allocationMs =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - allocationStart).count();
        if (!output) {
            ++m_mfxFallbackOutputAllocationFailureCount;
            m_mfxFallbackOutputAllocationSuppressed = true;
            sLog.error("[MetalFX-Fallback] allocation failed reason=",
                       reason ? reason : "unknown",
                       " size=", m_w, "x", m_h,
                       " usage=", static_cast<unsigned long long>(requiredUsage),
                       " latencyMs=", allocationMs);
            return false;
        }

        output.label = @"metalfx_fallback_output";
        m_mfxOutput = output;
        m_mfxFallbackOutputAllocationSuppressed = false;
        ++m_mfxFallbackOutputAllocationCount;
        m_mfxFallbackOutputAllocationTotalMs += allocationMs;
        m_mfxFallbackOutputAllocationMaxMs = std::max(
            m_mfxFallbackOutputAllocationMaxMs, allocationMs);
        const std::uint64_t estimatedBytes =
            static_cast<std::uint64_t>(m_w) *
            static_cast<std::uint64_t>(m_h) * 4u;
        sLog.out("[MetalFX-Fallback] allocated reason=",
                 reason ? reason : "unknown",
                 " size=", m_w, "x", m_h,
                 " usage=", static_cast<unsigned long long>(requiredUsage),
                 " bytes=", estimatedBytes,
                 " latencyMs=", allocationMs,
                 " allocations=", m_mfxFallbackOutputAllocationCount);
        return true;
    }
#else
    (void)requiredUsage;
    (void)reason;
#endif
    return false;
}

void MetalRenderer::invalidateMetalFXAutoCalibration() {
    if (m_options.metalfxPolicy != MetalFXRoutingPolicy::Automatic) return;
    const bool wasSpatial = m_metalfxAuto &&
        m_metalfxAuto->effectiveRoute() == MetalFXAutoRoute::Spatial075;
    if (!m_metalfxAuto) {
        m_metalfxAuto = std::make_shared<MetalFXAutoPolicy>();
    } else {
        m_metalfxAuto->reset();
    }
    m_loggedMetalFXAutoDecisionEpoch = 0;
    m_needsRedraw = true;
    invalidateTemporalMotionHistory(
        TemporalHistoryInvalidationReason::RouteChange);
    m_fiSchedule.reset();
    m_fiHistoryResetPending = true;
    if (wasSpatial && m_w > 0 && m_h > 0) {
        drawableSizeChanged(m_w, m_h);
    }
}

std::optional<MetalFXAutoSampleTicket>
MetalRenderer::prepareMetalFXAutoForNextFrame() {
    const bool trace =
        SceneRuntime::envFlag("SCENE_METALFX_AUTO_TRACE", false);
    if (!metalfxAutoRequested() || !m_metalfxAuto) {
        if (trace) {
            static bool s_loggedUnavailable = false;
            if (!s_loggedUnavailable) {
                s_loggedUnavailable = true;
                sLog.out("[MetalFXAuto] inactive policy=",
                         (int)m_options.metalfxPolicy,
                         " dynamicResolution=",
                         m_options.enableDynamicResolution ? 1 : 0,
                         " frameInterpolation=",
                         m_options.enableFrameInterpolation ? 1 : 0,
                         " temporalOverride=",
                         SceneRuntime::envFlag("SCENE_METALFX_TEMPORAL", false) ? 1 : 0,
                         " hasState=", m_metalfxAuto ? 1 : 0);
            }
        }
        return std::nullopt;
    }
    if (effectQualityAutoCalibrationActive()) {
        return std::nullopt;
    }

    MetalFXAutoFramePlan plan = m_metalfxAuto->nextFrame();
    if (trace && (plan.routeChanged || plan.sample.has_value())) {
        sLog.out("[MetalFXAuto] phase=", metalFXAutoPhaseName(plan.phase),
                 " route=", metalFXAutoRouteName(plan.route),
                 " attempt=", plan.attempt + 1,
                 " routeChanged=", plan.routeChanged ? 1 : 0,
                 " sample=", plan.sample ? plan.sample->sampleId : 0,
                 " epoch=", m_metalfxAuto->epoch());
    }
    if (plan.routeChanged && m_w > 0 && m_h > 0) {
        drawableSizeChanged(m_w, m_h);
    }

    if (plan.route == MetalFXAutoRoute::Spatial075 &&
        !metalfxSpatialRouteReady()) {
        m_metalfxAuto->spatialRouteUnavailable();
        plan = m_metalfxAuto->nextFrame();
        if (plan.routeChanged && m_w > 0 && m_h > 0) {
            drawableSizeChanged(m_w, m_h);
        }
    }

    const MetalFXAutoDecision decision = m_metalfxAuto->decision();
    const uint64_t epoch = m_metalfxAuto->epoch();
    if (decision.resolved && m_loggedMetalFXAutoDecisionEpoch != epoch) {
        m_loggedMetalFXAutoDecisionEpoch = epoch;
        sLog.out("[MetalFXAuto] decision=", metalFXAutoRouteName(decision.route),
                 " reason=", metalFXAutoDecisionReasonName(decision.reason),
                 " gpuMs{native=", decision.nativeGpuMedianMs,
                 " spatial075=", decision.spatialGpuMedianMs, "}",
                 " cpuMs{native=", decision.nativeCpuMedianMs,
                 " spatial075=", decision.spatialCpuMedianMs, "}",
                 " nativeDrift=", decision.nativeLegDrift,
                 " relativeMad{native=", decision.nativeRelativeMad,
                 " spatial075=", decision.spatialRelativeMad, "}",
                 " stabilityRetries=", decision.stabilityRetries,
                 " cacheable=", decision.cacheable ? 1 : 0);
    }
    if (plan.calibrationActive) m_needsRedraw = true;
    return plan.sample;
}

bool MetalRenderer::metalfxTemporalHistoryEnabled() const {
    return metalfxTemporalRequested() ||
           SceneRuntime::envFlag("SCENE_METALFX_TEMPORAL_HISTORY", false);
}

bool MetalRenderer::shaderMotionInjectionEnabled() const {
    return (metalfxTemporalRequested() && m_options.enableShaderMotionInjection) ||
           SceneRuntime::envFlag("SCENE_SHADER_MOTION_INJECT", false);
}

bool MetalRenderer::shaderMotionAllowTemporalEnabled() const {
    return shaderMotionInjectionEnabled() ||
           temporalPuppetMotionEnabled() ||
           SceneRuntime::envFlag("SCENE_SHADER_MOTION_ALLOW_TEMPORAL", false);
}

bool MetalRenderer::temporalPuppetMotionEnabled() const {
    return SceneRuntime::envFlag("SCENE_TEMPORAL_PUPPET_MOTION", false);
}

bool MetalRenderer::temporalParticleReactiveEnabled() const {
    return SceneRuntime::envFlag(
        "SCENE_TEMPORAL_PARTICLE_REACTIVE", false);
}

bool MetalRenderer::temporalParticleMotionEnabled() const {
    return SceneRuntime::envFlag("SCENE_FI_PARTICLE_MOTION", false);
}

float MetalRenderer::textSupersampleScale() const {
    if (!m_options.enableTextSupersampling) {
        return 1.0f;
    }
    if (m_w <= 0 || m_h <= 0 || m_renderW <= 0 || m_renderH <= 0) return 1.0f;
    const float sx = (float)m_renderW / (float)m_w;
    const float sy = (float)m_renderH / (float)m_h;
    const float effectiveRenderScale = std::clamp(std::min(sx, sy), 0.1f, 1.0f);
    return 1.0f / effectiveRenderScale;
}

void MetalRenderer::resetContentAwareQuiet(const char* reason) {
    auto state = m_contentQuiet;
    if (!state || !state->requested) return;
    const int previousLevel = state->level.exchange(
        (int)ContentAwareQuietLevel::Full, std::memory_order_acq_rel);
    state->wakeGeneration.fetch_add(1, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        state->stableSamples = 0;
        state->previous.clear();
        state->reference.clear();
    }
    if (state->trace || previousLevel != (int)ContentAwareQuietLevel::Full) {
        sLog.out("[ContentQuiet] wake reason=", reason ? reason : "unknown",
                 " previousLevel=",
                 contentAwareQuietLevelName((ContentAwareQuietLevel)previousLevel));
    }
}

bool MetalRenderer::contentAwareQuietActive() const {
    const auto state = m_contentQuiet;
    if (!state || !state->requested || !state->eligible) return false;
    // V0 stays deliberately narrow. FI/Temporal own frame history, while
    // dynamic resolution changes the sampled image when its budget changes;
    // neither is a safe basis for deciding that a scene is visually quiet.
    if (!(m_options.maxFps > 0.0) ||
        m_options.enableFrameInterpolation ||
        m_options.enableDynamicResolution ||
        metalfxTemporalRequested() ||
        effectQualityAutoCalibrationActive() ||
        metalfxAutoCalibrationActive()) {
        return false;
    }
    const double currentScale = m_playbackScale.load(std::memory_order_relaxed);
    const double targetScale = m_playbackScaleTarget.load(std::memory_order_relaxed);
    return std::fabs(currentScale - targetScale) <= 1e-6;
}

void MetalRenderer::encodeContentAwareQuietSummary(id<MTLCommandBuffer> cmd,
                                                   id<MTLTexture> sourceTexture,
                                                   double now,
                                                   bool motionReliable) {
    auto state = m_contentQuiet;
    const bool controlsPacing = contentAwareQuietActive();
    const bool observesOnly = state && state->requested && state->jndShadow;
    if ((!controlsPacing && !observesOnly) ||
        !cmd || !sourceTexture || !state->pipeline) {
        return;
    }
    if ((sourceTexture.usage & MTLTextureUsageShaderRead) == 0) {
        if (state->trace) {
            sLog.out("[ContentQuiet] summary skipped reason=source_not_shader_readable");
        }
        return;
    }

    size_t slot = state->buffers.size();
    id<MTLBuffer> buffer = nil;
    const uint64_t generation = state->wakeGeneration.load(std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        for (size_t attempt = 0; attempt < state->buffers.size(); ++attempt) {
            const size_t candidate = (state->nextBuffer + attempt) % state->buffers.size();
            if (!state->busy[candidate] && state->buffers[candidate]) {
                slot = candidate;
                state->busy[slot] = true;
                state->nextBuffer = (slot + 1) % state->buffers.size();
                buffer = state->buffers[slot];
                break;
            }
        }
    }
    if (slot >= state->buffers.size() || !buffer) {
        if (state->trace) sLog.out("[ContentQuiet] summary skipped reason=no_free_slot");
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
    [encoder setLabel:@"content_quiet_summary"];
    [encoder setComputePipelineState:state->pipeline];
    [encoder setTexture:sourceTexture atIndex:0];
    const bool motionAvailable = state->jndShadow && motionReliable &&
        m_mfxTemporalMotion != nil &&
        (m_mfxTemporalMotion.usage & MTLTextureUsageShaderRead) != 0;
    const bool reactiveAvailable = state->jndShadow &&
        m_mfxTemporalReactiveMask != nil &&
        (m_mfxTemporalReactiveMask.usage & MTLTextureUsageShaderRead) != 0;
    // Metal requires all declared texture arguments to be bound even when a
    // uniform branch does not sample them. The color source is a legal dummy.
    [encoder setTexture:(motionAvailable ? m_mfxTemporalMotion : sourceTexture) atIndex:1];
    [encoder setTexture:(reactiveAvailable ? m_mfxTemporalReactiveMask : sourceTexture) atIndex:2];
    [encoder setBuffer:buffer offset:0 atIndex:0];
    const std::array<uint32_t, 4> controls = {
        state->jndShadow ? 1u : 0u,
        motionAvailable ? 1u : 0u,
        reactiveAvailable ? 1u : 0u,
        0u,
    };
    [encoder setBytes:controls.data() length:sizeof(controls) atIndex:1];
    [encoder dispatchThreads:MTLSizeMake(kContentQuietSummarySide,
                                         kContentQuietSummarySide, 1)
          threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [encoder endEncoding];

    [cmd addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        std::lock_guard<std::mutex> lock(state->mutex);
        state->busy[slot] = false;
        if (generation != state->wakeGeneration.load(std::memory_order_acquire)) return;
        if (completed.status == MTLCommandBufferStatusError || !buffer.contents) {
            state->stableSamples = 0;
            state->previous.clear();
            state->reference.clear();
            state->level.store((int)ContentAwareQuietLevel::Full,
                               std::memory_order_release);
            if (state->trace) {
                sLog.out("[ContentQuiet] summary failed status=", (int)completed.status);
            }
            return;
        }

        const auto* current =
            static_cast<const ContentAwareQuietTileSummary*>(buffer.contents);
        if (state->previous.size() != kContentQuietSummaryTiles) {
            state->previous.assign(current, current + kContentQuietSummaryTiles);
            state->reference.assign(current, current + kContentQuietSummaryTiles);
            state->stableSamples = 0;
            state->summarySamples += 1;
            return;
        }

        // Keep a stable-episode anchor in addition to the immediately
        // previous rendered sample.  Without it, a long sequence of tiny
        // deltas can stay below every per-step threshold while accumulating a
        // clearly different appearance relative to the cache entry point.
        if (state->reference.size() != kContentQuietSummaryTiles) {
            state->reference.assign(state->previous.begin(), state->previous.end());
        }
        const auto stepMetrics = contentAwareQuietMeasureRawDelta(
            state->previous.data(), current, kContentQuietSummaryTiles,
            state->tileDeltaThreshold);
        const auto referenceMetrics = contentAwareQuietMeasureRawDelta(
            state->reference.data(), current, kContentQuietSummaryTiles,
            state->tileDeltaThreshold);
        const ContentAwareQuietDeltaThresholds thresholds{
            state->meanThreshold,
            state->changedTileFractionThreshold,
            state->worstAverageThreshold,
            state->worstRangeThreshold,
        };
        const bool stepQuiet = contentAwareQuietDeltaWithinThresholds(
            stepMetrics, thresholds);
        const bool referenceQuiet = contentAwareQuietDeltaWithinThresholds(
            referenceMetrics, thresholds);
        const bool quiet = contentAwareQuietSampleStable(
            stepMetrics, referenceMetrics, thresholds);

        ContentAwareQuietPerceptualMetrics jndStepMetrics;
        ContentAwareQuietPerceptualMetrics jndReferenceMetrics;
        bool jndStepQuiet = false;
        bool jndReferenceQuiet = false;
        bool jndWouldQuiet = false;
        bool motionMaskedStepQuiet = false;
        bool motionMaskedReferenceQuiet = false;
        bool motionMaskedWouldQuiet = false;
        if (state->jndShadow) {
            jndStepMetrics = contentAwareQuietMeasurePerceptualDelta(
                state->previous.data(), current, kContentQuietSummaryTiles);
            jndReferenceMetrics = contentAwareQuietMeasurePerceptualDelta(
                state->reference.data(), current, kContentQuietSummaryTiles);
            const ContentAwareQuietPerceptualThresholds jndThresholds{
                state->jndMeanRiskThreshold,
                state->jndChangedTileFractionThreshold,
                state->jndWorstRiskThreshold,
            };
            jndStepQuiet = contentAwareQuietPerceptualWithinThresholds(
                jndStepMetrics, jndThresholds);
            jndReferenceQuiet = contentAwareQuietPerceptualWithinThresholds(
                jndReferenceMetrics, jndThresholds);
            jndWouldQuiet = jndStepQuiet && jndReferenceQuiet;
            motionMaskedStepQuiet = contentAwareQuietMotionMaskedWithinThresholds(
                jndStepMetrics, jndThresholds);
            motionMaskedReferenceQuiet = contentAwareQuietMotionMaskedWithinThresholds(
                jndReferenceMetrics, jndThresholds);
            motionMaskedWouldQuiet =
                motionMaskedStepQuiet && motionMaskedReferenceQuiet;
            if (jndWouldQuiet) state->jndQuietSamples += 1;
            if (motionMaskedWouldQuiet) state->motionMaskedQuietSamples += 1;
            if (motionMaskedWouldQuiet && !jndWouldQuiet) {
                state->motionMaskedPromotions += 1;
            }
            if (jndWouldQuiet != quiet) state->jndDisagreements += 1;
        }

        if (quiet) {
            state->stableSamples = std::min(state->stableSamples + 1, 1000000);
        } else {
            if (stepQuiet && !referenceQuiet) state->referenceRejects += 1;
            state->stableSamples = 0;
            state->changedSamples += 1;
            // A rejected sample starts the next stable episode.  This bounds
            // accumulated drift while still allowing genuinely static content
            // to progress through half/quarter/probe levels.
            state->reference.assign(current, current + kContentQuietSummaryTiles);
        }
        state->summarySamples += 1;
        state->previous.assign(current, current + kContentQuietSummaryTiles);

        const ContentAwareQuietLevel oldLevel =
            (ContentAwareQuietLevel)state->level.load(std::memory_order_relaxed);
        const ContentAwareQuietLevel newLevel = controlsPacing && quiet
            ? contentAwareQuietLevelForStableSamples(
                  state->stableSamples,
                  state->halfThreshold,
                  state->quarterThreshold,
                  state->probeThreshold)
            : ContentAwareQuietLevel::Full;
        state->level.store((int)newLevel, std::memory_order_release);

        if (state->trace || oldLevel != newLevel) {
            sLog.out("[ContentQuiet] sample=", state->summarySamples,
                     " t=", now,
                     " quiet=", quiet ? 1 : 0,
                     " stepQuiet=", stepQuiet ? 1 : 0,
                     " referenceQuiet=", referenceQuiet ? 1 : 0,
                     " stable=", state->stableSamples,
                     " stepMeanDelta=", stepMetrics.meanDelta,
                     " referenceMeanDelta=", referenceMetrics.meanDelta,
                     " stepChangedTiles=", (uint32_t)std::lround(
                         stepMetrics.changedTileFraction * kContentQuietSummaryTiles),
                     "/", kContentQuietSummaryTiles,
                     " referenceChangedTiles=", (uint32_t)std::lround(
                         referenceMetrics.changedTileFraction * kContentQuietSummaryTiles),
                     "/", kContentQuietSummaryTiles,
                     " stepWorstAverage=", stepMetrics.worstAverage,
                     " referenceWorstAverage=", referenceMetrics.worstAverage,
                     " stepWorstRange=", stepMetrics.worstRange,
                     " referenceWorstRange=", referenceMetrics.worstRange,
                     " referenceRejects=", state->referenceRejects,
                     " level=", contentAwareQuietLevelName(newLevel));
        }
        if (state->jndShadow &&
            (state->trace || jndWouldQuiet != quiet ||
             motionMaskedWouldQuiet != jndWouldQuiet)) {
            sLog.out("[ContentQuiet-JND] sample=", state->summarySamples,
                     " t=", now,
                     " rawQuiet=", quiet ? 1 : 0,
                     " wouldQuiet=", jndWouldQuiet ? 1 : 0,
                     " stepQuiet=", jndStepQuiet ? 1 : 0,
                     " referenceQuiet=", jndReferenceQuiet ? 1 : 0,
                     " motionMaskedWouldQuiet=", motionMaskedWouldQuiet ? 1 : 0,
                     " motionMaskedStepQuiet=", motionMaskedStepQuiet ? 1 : 0,
                     " motionMaskedReferenceQuiet=", motionMaskedReferenceQuiet ? 1 : 0,
                     " stepMeanRisk=", jndStepMetrics.meanRisk,
                     " referenceMeanRisk=", jndReferenceMetrics.meanRisk,
                     " stepMotionMaskedMeanRisk=", jndStepMetrics.motionMaskedMeanRisk,
                     " referenceMotionMaskedMeanRisk=",
                         jndReferenceMetrics.motionMaskedMeanRisk,
                     " stepChangedFraction=", jndStepMetrics.changedTileFraction,
                     " referenceChangedFraction=", jndReferenceMetrics.changedTileFraction,
                     " stepWorstRisk=", jndStepMetrics.worstRisk,
                     " referenceWorstRisk=", jndReferenceMetrics.worstRisk,
                     " stepMotionMaskedWorstRisk=",
                         jndStepMetrics.motionMaskedWorstRisk,
                     " referenceMotionMaskedWorstRisk=",
                         jndReferenceMetrics.motionMaskedWorstRisk,
                     " meanMotion=", jndStepMetrics.meanMotion,
                     " motionCoverage=", jndStepMetrics.motionCoverage,
                     " reactiveFraction=", jndStepMetrics.reactiveFraction,
                     " quietSamples=", state->jndQuietSamples,
                     " motionMaskedQuietSamples=", state->motionMaskedQuietSamples,
                     " motionMaskedPromotions=", state->motionMaskedPromotions,
                     " disagreements=", state->jndDisagreements);
        }
    }];
}

void MetalRenderer::markDirty() {
    m_temporalStaticShortcutExternalRevision.fetch_add(
        1, std::memory_order_relaxed);
    m_needsRedraw = true;
    resetContentAwareQuiet("dirty");
}

void MetalRenderer::markInteraction() {
    m_temporalStaticShortcutExternalRevision.fetch_add(
        1, std::memory_order_relaxed);
    m_lastInteractionTime = CFAbsoluteTimeGetCurrent();
    m_needsRedraw = true;
    resetContentAwareQuiet("interaction");
}

static const char* memoryPressureName(MemoryPressureLevel level) {
    switch (level) {
        case MemoryPressureLevel::Normal: return "normal";
        case MemoryPressureLevel::Warning: return "warn";
        case MemoryPressureLevel::Critical: return "critical";
    }
    return "unknown";
}

static void logTransientRtTrim(const char* reason,
                               const TransientRtTrimResult& result) {
    sLog.out("[TransientRT] reason=", reason ? reason : "unknown",
             " stateChanged=", result.stateChanged ? 1 : 0,
             " beforeCount=", result.beforeCount,
             " beforeMiB=", bytesToMiB(result.beforeAllocatedBytes),
             " releasedCount=", result.releasedCount,
             " releasedMiB=", bytesToMiB(result.releasedAllocatedBytes),
             " afterCount=", result.afterCount,
             " afterMiB=", bytesToMiB(result.afterAllocatedBytes),
             " budgetMiB=", bytesToMiB(result.budgetAllocatedBytes),
             " countLimit=", result.countLimit);
}

void MetalRenderer::handleMemoryPressure(MemoryPressureLevel level,
                                         bool releaseDisplayResources) {
    const bool critical = level == MemoryPressureLevel::Critical;
    if (m_rts) {
        logTransientRtTrim(memoryPressureName(level),
                           m_rts->setTransientMemoryPressure(level));
    }
    if (level == MemoryPressureLevel::Normal) {
        sLog.out("[MemoryPressure] level=normal transientBudgetRestored=1");
        return;
    }

    if (metalfxAutoCalibrationActive() && m_metalfxAuto) {
        m_metalfxAuto->reset();
        m_loggedMetalFXAutoDecisionEpoch = 0;
        m_needsRedraw = true;
    }

    resetContentAwareQuiet("memory_pressure");
    const size_t readbackCount = (m_readback ? 1u : 0u) + m_maskReadbacks.size();
    const size_t readbackBytes = m_readbackSizeBytes * readbackCount;
    m_readback = nil;
    m_readbackBytesPerRow = 0;
    m_readbackSizeBytes = 0;
    m_readbackW = 0;
    m_readbackH = 0;
    m_maskReadbacks.clear();
    m_proofSuppressedUntil = CFAbsoluteTimeGetCurrent() + (critical ? 120.0 : 30.0);

    size_t displayResourceCount = 0;
    if (releaseDisplayResources) {
        auto drop = [&](auto& resource) {
            if (resource) displayResourceCount += 1;
            resource = nil;
        };
        drop(m_mfxSpatialScaler);
        drop(m_mfxTemporalScaler);
        drop(m_mfxInput);
        drop(m_mfxOutput);
        drop(m_mfxTemporalDepth);
        drop(m_mfxTemporalMotion);
        drop(m_mfxTemporalReactiveMask);
        drop(m_mfxTemporalMvPipeline);
        drop(m_objectMotionPipeline);
        drop(m_objectMotionDepthPipeline);
        drop(m_objectDepthPipeline);
        drop(m_objectDepthReactiveFarPipeline);
        drop(m_mfxFrameInterpolator);
        drop(m_fiPrevColor);
        drop(m_fiCurColor);
        drop(m_fiDepth);
        drop(m_fiMotion);
        drop(m_fiOutput);
        drop(m_fiMvPipeline);
        m_fiSchedule.reset();
        m_fiHistoryResetPending = true;
        invalidateTemporalMotionHistory(
            TemporalHistoryInvalidationReason::MemoryPressure);
        m_rebuildDisplayResourcesAfterPressure =
            m_rebuildDisplayResourcesAfterPressure || displayResourceCount > 0;
    }

    malloc_zone_pressure_relief(nullptr, 0);
    sLog.out("[MemoryPressure] level=", memoryPressureName(level),
             " releasedReadbacks=", readbackCount,
             " releasedReadbackMiB=", (double)readbackBytes / (1024.0 * 1024.0),
             " releasedDisplayResources=", displayResourceCount,
             " rebuildOnVisibleFrame=", m_rebuildDisplayResourcesAfterPressure ? 1 : 0);
}

bool MetalRenderer::needsFrame() const {
    const bool playbackTransitionActive = PlaybackTransition::active(
        m_playbackScale.load(std::memory_order_relaxed),
        m_playbackScaleTarget.load(std::memory_order_relaxed));
    return m_sceneLikelyDynamic.load() || m_needsRedraw.load() ||
           m_temporalStaticShortcutNeedsFrame.load(
               std::memory_order_relaxed) ||
           playbackTransitionActive || effectQualityAutoCalibrationActive() ||
           metalfxAutoCalibrationActive();
}

void MetalRenderer::setPlaybackScaleTarget(double target) {
    const double clamped = PlaybackTransition::clampScale(target);
    const double previousTarget = m_playbackScaleTarget.exchange(
        clamped, std::memory_order_relaxed);
    const double current = m_playbackScale.load(std::memory_order_relaxed);
    if (PlaybackTransition::atEndpoint(previousTarget, clamped)) return;

    if (clamped > current &&
        PlaybackTransition::atEndpoint(current, 0.0)) {
        // No drawFrame calls occur during the stopped steady state. Make the
        // first resumed frame consume zero wall time and render the exact stop
        // frame before motion begins accelerating. Temporal histories are
        // restarted so they cannot interpolate across the stopped gap.
        reanchorAfterSuspension();
    }
    // Keep ticking through the ramp even if the scene would otherwise be
    // considered static, so the slow-down/speed-up actually plays out.
    m_needsRedraw = true;
    resetContentAwareQuiet("playback_scale");
}

void MetalRenderer::setPlaybackScaleImmediate(double value) {
    const double v = PlaybackTransition::clampScale(value);
    m_playbackScale.store(v, std::memory_order_relaxed);
    m_playbackScaleTarget.store(v, std::memory_order_relaxed);
    // A hard pause deliberately stops drawFrame, so the previous clock sample
    // becomes stale. Re-anchor both the scene clock and display pacing on the
    // first resumed frame; otherwise the generic 250 ms stall clamp would
    // still advance the supposedly paused scene on resume. Temporal histories
    // must not interpolate across an arbitrarily long suspension either.
    reanchorAfterSuspension();
    m_needsRedraw = true;
    resetContentAwareQuiet("playback_scale_immediate");
}

void MetalRenderer::reanchorAfterSuspension() {
    m_sceneClockPrev = -1.0;
    m_lastTickTime = -1.0;
    m_lastFrameStartTime = -1.0;
    m_frameAccumulator = 0.0;
    m_fiSchedule.reset();
    m_fiHistoryResetPending = true;
    invalidateTemporalMotionHistory(
        TemporalHistoryInvalidationReason::Reanchor);
    if (metalfxAutoCalibrationActive() && m_metalfxAuto) {
        m_metalfxAuto->reset();
        m_loggedMetalFXAutoDecisionEpoch = 0;
    }
    m_needsRedraw = true;
}

void MetalRenderer::setSurfaceSuspended(bool suspended) {
    if (m_sceneRenderer) {
        m_sceneRenderer->setVideoPlaybackPaused(suspended);
    }
    if (m_rts) {
        const TransientRtTrimResult result =
            m_rts->setTransientSurfaceSuspended(suspended);
        if (result.stateChanged) {
            logTransientRtTrim(suspended ? "suspended" : "resumed", result);
        }
    }
    m_needsRedraw = true;
}

void MetalRenderer::drawableSizeChanged(int w, int h) {
    const bool outputSizeChanged = (w != m_w || h != m_h);
    const int previousRenderW = m_renderW;
    const int previousRenderH = m_renderH;
    if (outputSizeChanged &&
        m_options.dynamicDistortionQuality == DynamicDistortionQuality::Auto) {
        resetEffectQualityAutoCalibration();
    }
    m_w = w;
    m_h = h;
    m_needsRedraw = true;
    if (outputSizeChanged) resetContentAwareQuiet("resize");

    if (outputSizeChanged &&
        m_options.metalfxPolicy == MetalFXRoutingPolicy::Automatic) {
        if (!m_metalfxAuto) {
            m_metalfxAuto = std::make_shared<MetalFXAutoPolicy>();
        } else {
            m_metalfxAuto->reset();
        }
        m_loggedMetalFXAutoDecisionEpoch = 0;
    }

    // Manual Spatial/Temporal use the saved slider; Auto owns one fixed 0.75
    // candidate and otherwise renders at native resolution.
    const float scale = effectiveMetalFXScale();

    m_renderW = std::max(1, (int)std::lround((double)w * (double)scale));
    m_renderH = std::max(1, (int)std::lround((double)h * (double)scale));
    const bool renderExtentChanged =
        m_renderW != previousRenderW || m_renderH != previousRenderH;
    if (outputSizeChanged || renderExtentChanged) {
        ++m_renderResolutionEpoch;
        invalidateTemporalMotionHistory(
            TemporalHistoryInvalidationReason::Resize);
    } else {
        // A same-extent call still rebuilds all MetalFX/FI resources and is
        // therefore a route epoch boundary rather than a no-op.
        invalidateTemporalMotionHistory(
            TemporalHistoryInvalidationReason::RouteChange);
    }

    m_rts->resize(m_renderW, m_renderH);
    if (m_sceneRenderer) {
        m_sceneRenderer->purgePuppetSparseEffectCache();
    }

#if SCENE_HAVE_METALFX
    // (Re)build MetalFX resources when size changes.
    if (@available(macOS 13.0, *)) {
        m_mfxSpatialScaler = nil;
        m_mfxTemporalScaler = nil;
        m_mfxInput = nil;
        m_mfxOutput = nil;
        m_mfxFallbackOutputAllocationSuppressed = false;
        m_mfxTemporalDepth = nil;
        m_mfxTemporalMotion = nil;
        m_mfxTemporalMvPipeline = nil;
        m_objectMotionPipeline = nil;
        m_objectMotionDepthPipeline = nil;
        m_objectDepthPipeline = nil;
        m_objectDepthReactiveFarPipeline = nil;
        m_mfxTemporalHistoryResetPending = true;

        if (spatialUpscaleEnabled() && m_renderW < m_w && m_renderH < m_h) {
            auto makeMetalFXTexture = [&](MTLPixelFormat pf,
                                          NSUInteger width,
                                          NSUInteger height,
                                          MTLTextureUsage usage,
                                          NSString* label) -> id<MTLTexture> {
                MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf
                                                                                              width:width
                                                                                             height:height
                                                                                      mipmapped:NO];
                td.storageMode = MTLStorageModePrivate;
                td.usage = usage;
                id<MTLTexture> t = [m_device newTextureWithDescriptor:td];
                t.label = label;
                return t;
            };

            bool temporalReady = false;
            if (metalfxTemporalRequested()) {
            #if SCENE_HAVE_METALFX_TEMPORAL
                if (![MTLFXTemporalScalerDescriptor supportsDevice:m_device]) {
                    sLog.error("[MetalFX-TAA] device does not support temporal scaler; falling back to spatial");
                } else {
                    MTLFXTemporalScalerDescriptor* desc = [[MTLFXTemporalScalerDescriptor alloc] init];
                    desc.colorTextureFormat = m_layer.pixelFormat;
                    desc.outputTextureFormat = m_layer.pixelFormat;
                    desc.depthTextureFormat = MTLPixelFormatR32Float;
                    desc.motionTextureFormat = MTLPixelFormatRG16Float;
                    desc.inputWidth = (NSUInteger)m_renderW;
                    desc.inputHeight = (NSUInteger)m_renderH;
                    desc.outputWidth = (NSUInteger)m_w;
                    desc.outputHeight = (NSUInteger)m_h;
                    desc.autoExposureEnabled = NO;
                    desc.inputContentPropertiesEnabled = NO;
                    m_mfxTemporalReactiveMaskEnabled = false;
#if SCENE_HAVE_METALFX_TEMPORAL_REACTIVE_MASK
                    if (@available(macOS 14.4, *)) {
                        if (SceneRuntime::envFlag("SCENE_METALFX_REACTIVE_MASK", true)) {
                            desc.reactiveMaskTextureEnabled = YES;
                            desc.reactiveMaskTextureFormat = MTLPixelFormatR8Unorm;
                            m_mfxTemporalReactiveMaskEnabled = true;
                        }
                    }
#endif

                    id<MTLFXTemporalScaler> scaler = [desc newTemporalScalerWithDevice:m_device];
                    m_mfxTemporalScaler = scaler;
                    if (!m_mfxTemporalScaler) {
                        sLog.error("[MetalFX-TAA] failed to create temporal scaler; falling back to spatial");
                    } else {
                        id<MTLFXTemporalScaler> s = (id<MTLFXTemporalScaler>)m_mfxTemporalScaler;
                        m_mfxInput = makeMetalFXTexture(m_layer.pixelFormat,
                                                        (NSUInteger)m_renderW,
                                                        (NSUInteger)m_renderH,
                                                        MTLTextureUsageRenderTarget | s.colorTextureUsage,
                                                        @"metalfx_temporal_input");
                        m_mfxTemporalDepth = makeMetalFXTexture(MTLPixelFormatR32Float,
                                                                (NSUInteger)m_renderW,
                                                                (NSUInteger)m_renderH,
                                                                MTLTextureUsageRenderTarget | s.depthTextureUsage,
                                                                @"metalfx_temporal_depth");
                        m_mfxTemporalMotion = makeMetalFXTexture(MTLPixelFormatRG16Float,
                                                                 (NSUInteger)m_renderW,
                                                                 (NSUInteger)m_renderH,
                                                                 MTLTextureUsageRenderTarget | s.motionTextureUsage,
                                                                 @"metalfx_temporal_motion");
                        m_mfxTemporalReactiveMask = nil;
#if SCENE_HAVE_METALFX_TEMPORAL_REACTIVE_MASK
                        if (m_mfxTemporalReactiveMaskEnabled) {
                            if (@available(macOS 14.4, *)) {
                                m_mfxTemporalReactiveMask =
                                    makeMetalFXTexture(MTLPixelFormatR8Unorm,
                                                       (NSUInteger)m_renderW,
                                                       (NSUInteger)m_renderH,
                                                       MTLTextureUsageRenderTarget | s.reactiveTextureUsage,
                                                       @"metalfx_temporal_reactive_mask");
                            }
                        }
#endif

                        temporalReady = m_mfxInput && m_mfxTemporalDepth && m_mfxTemporalMotion &&
                                        (!m_mfxTemporalReactiveMaskEnabled || m_mfxTemporalReactiveMask);
                        if (!temporalReady) {
                            sLog.error("[MetalFX-TAA] failed to allocate temporal textures; falling back to spatial");
                            m_mfxTemporalScaler = nil;
                            m_mfxInput = nil;
                            m_mfxOutput = nil;
                            m_mfxTemporalDepth = nil;
                            m_mfxTemporalMotion = nil;
                            m_mfxTemporalReactiveMask = nil;
                            m_mfxTemporalReactiveMaskEnabled = false;
                        } else {
                            id<MTLCommandBuffer> initCmd = [m_queue commandBuffer];
                            [initCmd setLabel:@"metalfx_temporal_init_clears"];
                            encodeClearColorTarget(initCmd, m_mfxTemporalDepth,
                                                   MTLClearColorMake(1.0, 0.0, 0.0, 0.0),
                                                   @"metalfx_temporal_depth_clear");
                            encodeClearColorTarget(initCmd, m_mfxTemporalMotion,
                                                   MTLClearColorMake(0.0, 0.0, 0.0, 0.0),
                                                   @"metalfx_temporal_motion_clear");
                            if (m_mfxTemporalReactiveMask) {
                                encodeClearColorTarget(initCmd, m_mfxTemporalReactiveMask,
                                                       MTLClearColorMake(0.0, 0.0, 0.0, 0.0),
                                                       @"metalfx_temporal_reactive_clear");
                            }
                            [initCmd commit];
                            m_mfxTemporalMvPipeline =
                                newMotionFillPipeline(m_device,
                                                      MTLPixelFormatRG16Float,
                                                      @"metalfx_temporal_mv_solid",
                                                      "[MetalFX-TAA]");

                            sLog.out("[MetalFX-TAA] enabled temporal scaler render=", m_renderW, "x", m_renderH,
                                     " output=", m_w, "x", m_h,
                                     " historyRequested=", metalfxTemporalHistoryEnabled() ? 1 : 0,
                                     " reactiveMask=", m_mfxTemporalReactiveMask ? 1 : 0,
                                     " fallbackOutput=lazy");
                        }
                    }
                }
            #else
                sLog.error("[MetalFX-TAA] SDK does not include temporal scaler; falling back to spatial");
            #endif
            }

            if (!temporalReady) {
                // Create spatial scaler.
                MTLFXSpatialScalerDescriptor* desc = [[MTLFXSpatialScalerDescriptor alloc] init];
                desc.colorTextureFormat = m_layer.pixelFormat;
                desc.outputTextureFormat = m_layer.pixelFormat;
                desc.inputWidth = (NSUInteger)m_renderW;
                desc.inputHeight = (NSUInteger)m_renderH;
                desc.outputWidth = (NSUInteger)m_w;
                desc.outputHeight = (NSUInteger)m_h;

                id<MTLFXSpatialScaler> scaler = [desc newSpatialScalerWithDevice:m_device];
                m_mfxSpatialScaler = scaler;

                if (!m_mfxSpatialScaler) {
                    sLog.error("[MetalFX] failed to create spatial scaler; disabling");
                } else {
                    // Create input texture with required usage.
                    id<MTLFXSpatialScaler> s = (id<MTLFXSpatialScaler>)m_mfxSpatialScaler;
                    m_mfxInput = makeMetalFXTexture(m_layer.pixelFormat,
                                                    (NSUInteger)m_renderW,
                                                    (NSUInteger)m_renderH,
                                                    MTLTextureUsageRenderTarget | s.colorTextureUsage,
                                                    @"metalfx_input");

                    if (!m_mfxInput) {
                        sLog.error("[MetalFX] failed to allocate spatial input; disabling");
                        m_mfxSpatialScaler = nil;
                    } else {
                        // m_mfxOutput is deliberately not allocated here. The
                        // first frame that cannot target FI history directly
                        // allocates a private fallback through
                        // ensureMetalFXFallbackOutput().
                        sLog.out("[MetalFX] enabled spatial scaler render=", m_renderW, "x", m_renderH,
                                 " output=", m_w, "x", m_h,
                                 " fallbackOutput=lazy");
                    }
                }
            }
        }
    }
#endif

#if SCENE_HAVE_METALFX_FI
    // (Re)build MetalFX Frame Interpolator resources when size changes or
    // when the user toggles FI.  All properties are fixed at descriptor
    // construction, so a resize always means "destroy and rebuild."
    if (@available(macOS 26.0, *)) {
        // Tear down any previous FI objects — safe to call repeatedly.
        m_mfxFrameInterpolator = nil;
        m_fiPrevColor = nil;
        m_fiCurColor = nil;
        m_fiDepth = nil;
        m_fiMotion = nil;
        m_fiOutput = nil;
        m_fiMvPipeline = nil;
        m_fiSchedule.reset();
        m_fiMotionBridgeSuppressed = false;
        m_fiUsesTemporalScaler = false;
        // New FI resources start with a fresh history by construction
        // (there are no prev/cur frames yet), but mark this pending so
        // that the very first interp encode after warm-up explicitly
        // signals shouldResetHistory=YES to the interpolator.
        m_fiHistoryResetPending = true;
        if (m_options.enableFrameInterpolation && m_w > 0 && m_h > 0) {
            if (![MTLFXFrameInterpolatorDescriptor supportsDevice:m_device]) {
                sLog.error("[MetalFX-FI] device does not support frame interpolation; disabling");
                m_options.enableFrameInterpolation = false;
            } else {
                const MTLPixelFormat colorFmt = m_layer.pixelFormat; // BGRA8Unorm
                const MTLPixelFormat depthFmt = MTLPixelFormatR32Float;
                const MTLPixelFormat motionFmt = MTLPixelFormatRG16Float;

                MTLFXFrameInterpolatorDescriptor* fd = [[MTLFXFrameInterpolatorDescriptor alloc] init];
                fd.colorTextureFormat = colorFmt;
                fd.outputTextureFormat = colorFmt;
                fd.depthTextureFormat = depthFmt;
                fd.motionTextureFormat = motionFmt;
                // Apple explicitly recommends attaching an existing Temporal
                // scaler for higher combined Temporal+FI performance. It also
                // lets FI consume the same internal-resolution motion/depth
                // guides rather than forcing a full-resolution bridge pass.
                const bool attachTemporalScaler =
                    m_mfxTemporalScaler != nil &&
                    SceneRuntime::envFlag(
                        "SCENE_FI_ATTACH_TEMPORAL_SCALER", true);
                if (attachTemporalScaler) {
                    fd.scaler =
                        (id<MTLFXFrameInterpolatableScaler>)
                            m_mfxTemporalScaler;
                }
                fd.inputWidth = (NSUInteger)(attachTemporalScaler
                    ? m_renderW : m_w);
                fd.inputHeight = (NSUInteger)(attachTemporalScaler
                    ? m_renderH : m_h);
                fd.outputWidth = (NSUInteger)m_w;
                fd.outputHeight = (NSUInteger)m_h;

                id<MTLFXFrameInterpolator> fi =
                    [fd newFrameInterpolatorWithDevice:m_device];
                bool temporalGuidesCompatible = false;
                if (fi && attachTemporalScaler) {
                    temporalGuidesCompatible =
                        m_mfxTemporalDepth && m_mfxTemporalMotion &&
                        (m_mfxTemporalDepth.usage & fi.depthTextureUsage) ==
                            fi.depthTextureUsage &&
                        (m_mfxTemporalMotion.usage & fi.motionTextureUsage) ==
                            fi.motionTextureUsage;
                    if (!temporalGuidesCompatible) {
                        // A future MetalFX implementation may ask FI for usage
                        // bits the already-created Temporal guides do not carry.
                        // Recreate the established standalone configuration
                        // rather than pairing low-resolution descriptor extents
                        // with newly allocated display-resolution guides.
                        sLog.out(
                            "[MetalFX-FI] temporal scaler guide usage incompatible; "
                            "falling back to standalone FI");
                        MTLFXFrameInterpolatorDescriptor* standalone =
                            [[MTLFXFrameInterpolatorDescriptor alloc] init];
                        standalone.colorTextureFormat = colorFmt;
                        standalone.outputTextureFormat = colorFmt;
                        standalone.depthTextureFormat = depthFmt;
                        standalone.motionTextureFormat = motionFmt;
                        standalone.inputWidth = (NSUInteger)m_w;
                        standalone.inputHeight = (NSUInteger)m_h;
                        standalone.outputWidth = (NSUInteger)m_w;
                        standalone.outputHeight = (NSUInteger)m_h;
                        fi = [standalone newFrameInterpolatorWithDevice:m_device];
                    }
                }
                if (!fi) {
                    sLog.error("[MetalFX-FI] failed to create frame interpolator; disabling");
                    m_options.enableFrameInterpolation = false;
                } else {
                    m_mfxFrameInterpolator = fi;

                    auto makePrivateTex = [&](MTLPixelFormat pf, MTLTextureUsage usage, NSString* label) -> id<MTLTexture> {
                        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf
                                                                                                    width:(NSUInteger)m_w
                                                                                                   height:(NSUInteger)m_h
                                                                                                mipmapped:NO];
                        td.storageMode = MTLStorageModePrivate;
                        td.usage = usage;
                        id<MTLTexture> t = [m_device newTextureWithDescriptor:td];
                        t.label = label;
                        return t;
                    };

                    // Both history textures ping-pong through the current slot,
                    // so each must accept direct Spatial/Temporal output. This
                    // removes an otherwise redundant full-resolution
                    // m_mfxOutput -> m_fiCurColor copy while retaining the
                    // intermediate fallback when a future scaler reports an
                    // incompatible usage requirement.
                    MTLTextureUsage colorUsage =
                        MTLTextureUsageRenderTarget | fi.colorTextureUsage;
#if SCENE_HAVE_METALFX
                    if (m_mfxSpatialScaler) {
                        id<MTLFXSpatialScaler> spatial =
                            (id<MTLFXSpatialScaler>)m_mfxSpatialScaler;
                        colorUsage |= spatial.outputTextureUsage;
                    }
#endif
#if SCENE_HAVE_METALFX_TEMPORAL
                    if (m_mfxTemporalScaler) {
                        id<MTLFXTemporalScaler> temporal =
                            (id<MTLFXTemporalScaler>)m_mfxTemporalScaler;
                        colorUsage |= temporal.outputTextureUsage;
                    }
#endif
                    m_fiPrevColor = makePrivateTex(colorFmt, colorUsage, @"fi_prev_color");
                    m_fiCurColor  = makePrivateTex(colorFmt, colorUsage, @"fi_cur_color");
                    if (temporalGuidesCompatible) {
                        m_fiDepth = m_mfxTemporalDepth;
                        m_fiMotion = m_mfxTemporalMotion;
                        m_fiUsesTemporalScaler = true;
                    } else {
                        m_fiDepth = makePrivateTex(
                            depthFmt,
                            MTLTextureUsageRenderTarget |
                                fi.depthTextureUsage,
                            @"fi_depth");
                        m_fiMotion = makePrivateTex(
                            motionFmt,
                            MTLTextureUsageRenderTarget |
                                fi.motionTextureUsage,
                            @"fi_motion_zero");
                    }
                    m_fiOutput    = makePrivateTex(colorFmt, fi.outputTextureUsage, @"fi_output");

                    // Seed guides before the first real-frame interval. Every
                    // later Temporal/FI pair either writes object depth+motion
                    // or clears unsupported depth to the non-reversed far plane.
                    id<MTLCommandBuffer> initCmd = [m_queue commandBuffer];
                    [initCmd setLabel:@"fi_init_clears"];
                    {
                        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor new];
                        rpd.colorAttachments[0].texture = m_fiDepth;
                        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
                        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                        rpd.colorAttachments[0].clearColor = MTLClearColorMake(1.0, 0.0, 0.0, 0.0);
                        id<MTLRenderCommandEncoder> enc = [initCmd renderCommandEncoderWithDescriptor:rpd];
                        [enc setLabel:@"fi_init_depth_clear"];
                        [enc endEncoding];
                    }
                    {
                        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor new];
                        rpd.colorAttachments[0].texture = m_fiMotion;
                        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
                        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                        rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                        id<MTLRenderCommandEncoder> enc = [initCmd renderCommandEncoderWithDescriptor:rpd];
                        [enc setLabel:@"fi_init_motion_clear"];
                        [enc endEncoding];
                    }
                    [initCmd commit];

                    // Build per-object motion-vector pipeline.  Vertex:
                    // fullscreen triangle covering whatever viewport is
                    // set; fragment: uniform float2 → RG16Float output.
                    {
                        NSString* src = @R"MSL(
#include <metal_stdlib>
using namespace metal;
struct VSOut { float4 position [[position]]; };
vertex VSOut vs_fi_mv(uint vid [[vertex_id]]) {
    float2 pos;
    if (vid == 0) pos = float2(-1.0, -1.0);
    else if (vid == 1) pos = float2( 3.0, -1.0);
    else              pos = float2(-1.0,  3.0);
    VSOut o; o.position = float4(pos, 0.0, 1.0); return o;
}
fragment float4 fs_fi_mv(constant float2& motion [[buffer(0)]]) {
    return float4(motion.x, motion.y, 0.0, 0.0);
}
)MSL";
                        NSError* err = nil;
                        id<MTLLibrary> lib = [m_device newLibraryWithSource:src options:nil error:&err];
                        if (!lib) {
                            sLog.error("[MetalFX-FI] MV library compile failed");
                        } else {
                            MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
                            pd.vertexFunction = [lib newFunctionWithName:@"vs_fi_mv"];
                            pd.fragmentFunction = [lib newFunctionWithName:@"fs_fi_mv"];
                            pd.colorAttachments[0].pixelFormat = motionFmt;
                            pd.colorAttachments[0].blendingEnabled = NO;
                            pd.label = @"fi_mv_solid";
                            m_fiMvPipeline = [m_device newRenderPipelineStateWithDescriptor:pd error:&err];
                            if (!m_fiMvPipeline) {
                                sLog.error("[MetalFX-FI] MV pipeline compile failed");
                            }
                        }
                    }

                    sLog.out("[MetalFX-FI] enabled frame interpolator ", m_w, "x", m_h,
                             " colorFmt=", (int)colorFmt,
                             " temporalScaler=",
                                 m_fiUsesTemporalScaler ? 1 : 0,
                             " guideExtent=",
                                 m_fiMotion
                                     ? static_cast<int>(m_fiMotion.width)
                                     : 0,
                             "x",
                                 m_fiMotion
                                     ? static_cast<int>(m_fiMotion.height)
                                     : 0);
                }
            }
        }
    } else {
        // Runtime is < macOS 26.  Force-disable if somehow requested.
        if (m_options.enableFrameInterpolation) {
            sLog.error("[MetalFX-FI] runtime < macOS 26; disabling FI");
            m_options.enableFrameInterpolation = false;
        }
    }
#else
    if (m_options.enableFrameInterpolation) {
        sLog.error("[MetalFX-FI] SDK < macOS 26; FI not compiled in; disabling");
        m_options.enableFrameInterpolation = false;
    }
#endif
    if ((temporalObjectMotionEnabled() || temporalCombinedDepthEnabled()) &&
        (m_mfxTemporalMotion != nil || m_fiMotion != nil)) {
        // One runtime MSL compilation feeds both PSOs. Resource rebuilds may
        // happen on resize/route changes, so compiling the same source twice
        // would be needless latency on a non-steady-state path.
        id<MTLLibrary> objectMotionLibrary =
            newObjectMotionLibrary(m_device);
        if (temporalObjectMotionEnabled()) {
            m_objectMotionPipeline = newObjectMotionPipeline(
                m_device,
                objectMotionLibrary,
                MTLPixelFormatRG16Float,
                MTLPixelFormatInvalid,
                false);
            m_objectMotionDepthPipeline = newObjectMotionPipeline(
                m_device,
                objectMotionLibrary,
                MTLPixelFormatRG16Float,
                MTLPixelFormatR32Float,
                true);
        }
        if (temporalCombinedDepthEnabled()) {
            m_objectDepthPipeline = newObjectDepthPipeline(
                m_device,
                objectMotionLibrary,
                MTLPixelFormatR32Float);
            m_objectDepthReactiveFarPipeline =
                newReactiveDepthFarPipeline(
                    m_device,
                    objectMotionLibrary,
                    MTLPixelFormatR32Float);
        }
    }
    if (m_options.metalfxPolicy == MetalFXRoutingPolicy::Automatic &&
        m_metalfxAuto) {
        m_metalfxAuto->acknowledgeRouteApplied();
    }
}

void MetalRenderer::encodeFrameInterpolation(id<MTLCommandBuffer> cmd) {
    Metal::OptionalSignpostScope spFiEncode(Metal::signpostProfileEnabled(), "frame.fi_encode");
#if SCENE_HAVE_METALFX_FI
    if (@available(macOS 26.0, *)) {
        id<MTLFXFrameInterpolator> fi = (id<MTLFXFrameInterpolator>)m_mfxFrameInterpolator;
        if (!fi) return;
        fi.colorTexture = m_fiCurColor;
        fi.prevColorTexture = m_fiPrevColor;
        fi.depthTexture = m_fiDepth;
        fi.motionTexture = m_fiMotion;
        fi.outputTexture = m_fiOutput;
        fi.motionVectorScaleX = 1.0f;
        fi.motionVectorScaleY = 1.0f;
        // Temporal produces a de-jittered display-resolution color before FI;
        // the standalone Spatial+FI route is also unjittered. Do not leak the
        // low-resolution Temporal input sample offset into the interpolator.
        fi.jitterOffsetX = 0.0f;
        fi.jitterOffsetY = 0.0f;
        // FI and Temporal consume the same previous-real -> current-real
        // interval. Interpolated display ticks never advance this plan, so
        // deltaTime remains stable across the real warm-up and visible
        // interpolation encodes for one color pair.
        const double realDelta =
            m_temporalMotionPlan.hasPreviousRealFrame &&
                    m_temporalMotionPlan.presentationDeltaSeconds > 0.0
                ? m_temporalMotionPlan.presentationDeltaSeconds
                : (1.0 / 60.0);
        fi.deltaTime = (float)std::max(1.0 / 240.0, realDelta);
        fi.nearPlane = 0.1f;
        fi.farPlane = 1000.0f;
        fi.fieldOfView = 60.0f;
        fi.aspectRatio = (m_h > 0) ? ((float)m_w / (float)m_h) : 1.0f;
        fi.depthReversed = NO;
        // Consume reset-pending flag: the first encode after a
        // rebuild/resize/scene-switch signals a hard history reset
        // so the interpolator doesn't bleed stale prev samples into
        // the new content.
        fi.shouldResetHistory = m_fiHistoryResetPending ? YES : NO;
        m_fiHistoryResetPending = false;
        [fi encodeToCommandBuffer:cmd];
    }
#else
    (void)cmd;
#endif
}

void MetalRenderer::drawFrame(double displayLinkTimeSeconds) {
    @autoreleasepool {
        if (!needsFrame()) {
            return;
        }
        const bool signpostProfile = Metal::signpostProfileEnabled();
        Metal::OptionalSignpostScope sp_frame(signpostProfile, "frame.total");

        // Phase 3.3 — programmatic MTLCapture.
        // SCENE_PROFILE_CAPTURE=<path.gputrace> starts on the very first
        // frame that actually renders (post pacing + post occlusion gate).
        // SCENE_PROFILE_CAPTURE_FRAMES (default 3) frames later, we stop
        // the capture and write the .gputrace document.  The user opens
        // it in Xcode → "Dependency Viewer" / "Performance" pane to get
        // per-pass GPU time, bandwidth (read/write), and tile memory
        // that MTLCounterSet cannot expose.
        //
        // Guard: only armed once per process — after the first capture
        // completes (countdown reaches 0) we set countdown=-2 so further
        // frames never re-arm it.  This keeps the perf HUD clean on
        // long sessions where the user forgot to unset the env var.
        static const std::string kCapturePath = []() {
            const char* s = ::getenv("SCENE_PROFILE_CAPTURE");
            return s ? std::string(s) : std::string();
        }();
        static const int kCaptureFrames = []() {
            const char* s = ::getenv("SCENE_PROFILE_CAPTURE_FRAMES");
            if (!s || !*s) return 3;
            int v = atoi(s);
            return (v >= 1 && v <= 120) ? v : 3;
        }();
        if (!kCapturePath.empty() && m_captureCountdown == -1) {
            MTLCaptureManager* mgr = [MTLCaptureManager sharedCaptureManager];
            if ([mgr supportsDestination:MTLCaptureDestinationGPUTraceDocument]) {
                MTLCaptureDescriptor* desc = [MTLCaptureDescriptor new];
                desc.captureObject = m_queue;
                desc.destination = MTLCaptureDestinationGPUTraceDocument;
                NSString* nsPath = [NSString stringWithUTF8String:kCapturePath.c_str()];
                desc.outputURL = [NSURL fileURLWithPath:nsPath];
                // MTLCaptureManager refuses to overwrite an existing
                // .gputrace file, so pre-clean the target path.  We
                // deliberately ignore the "not found" case (first run)
                // and only log if removal of an existing file fails.
                NSFileManager* fm = [NSFileManager defaultManager];
                if ([fm fileExistsAtPath:nsPath]) {
                    NSError* rmErr = nil;
                    if (![fm removeItemAtURL:desc.outputURL error:&rmErr]) {
                        const char* cs = rmErr.localizedDescription.UTF8String ?: "(unknown)";
                        sLog.out("[Profile] WARN could not remove existing capture at ", kCapturePath, ": ", cs);
                    }
                }
                NSError* err = nil;
                if ([mgr startCaptureWithDescriptor:desc error:&err]) {
                    m_captureCountdown = kCaptureFrames;
                    sLog.out("[Profile] MTLCapture started frames=", kCaptureFrames, " path=", kCapturePath);
                } else {
                    const char* cs = err.localizedDescription.UTF8String ?: "(unknown)";
                    sLog.out("[Profile] MTLCapture startCapture failed: ", cs,
                             " — hint: set METAL_CAPTURE_ENABLED=1 in the environment before launch");
                    m_captureCountdown = -2; // don't retry
                }
            } else {
                sLog.out("[Profile] MTLCapture destination=GPUTraceDocument not supported on this OS");
                m_captureCountdown = -2;
            }
        }

        const double now = CFAbsoluteTimeGetCurrent();
        const double pacingNow = displayLinkTimeSeconds >= 0.0
            ? displayLinkTimeSeconds
            : now;

        if (m_lastTickTime < 0.0) {
            m_lastTickTime = pacingNow;
        }

        const bool adaptiveActive = Metal::adaptiveFrameRateActive(
            m_options.enableAdaptiveFrameRate, m_options.maxFps);
        const bool adaptiveIdle = adaptiveActive &&
            m_lastInteractionTime >= 0.0 &&
            (now - m_lastInteractionTime) >= kAdaptiveFrameRateIdleGraceSeconds;
        const double adaptiveEffectiveMaxFps = Metal::adaptiveFrameRateEffectiveFps(
            m_options.enableAdaptiveFrameRate, m_options.maxFps, adaptiveIdle);
        const bool quietActive = contentAwareQuietActive();
        const ContentAwareQuietLevel quietLevel = quietActive
            ? (ContentAwareQuietLevel)m_contentQuiet->level.load(std::memory_order_acquire)
            : ContentAwareQuietLevel::Full;
        const double baseEffectiveMaxFps = quietActive
            ? contentAwareQuietEffectiveFps(
                  adaptiveEffectiveMaxFps, quietLevel, m_contentQuiet->probeFloorFps)
            : adaptiveEffectiveMaxFps;
        // Preserve the pre-video-pause pacing contract: playback rate neither
        // replaces nor multiplies the effective FPS cap selected above. Slow
        // pause/resume only scales the scene/video clock below; the controller
        // stops renderer entry after the exact zero-rate endpoint frame.
        const double effectiveMaxFps = baseEffectiveMaxFps;

        // Reset the pacing phase on every cap/state transition. Entering idle
        // waits one full idle period; a user interaction renders immediately.
        const bool adaptiveStateChanged = (adaptiveIdle != m_adaptiveIdle);
        const bool quietLevelChanged =
            m_contentQuietAppliedLevel != (int)quietLevel;
        const bool effectiveCapChanged =
            m_effectiveMaxFps < 0.0 ||
            std::fabs(effectiveMaxFps - m_effectiveMaxFps) > 1e-9;
        if (adaptiveStateChanged || quietLevelChanged || effectiveCapChanged) {
            const double previousEffectiveMaxFps = m_effectiveMaxFps;
            m_adaptiveIdle = adaptiveIdle;
            m_contentQuietAppliedLevel = (int)quietLevel;
            m_effectiveMaxFps = effectiveMaxFps;
            m_lastTickTime = pacingNow;
            const bool capIncreased = previousEffectiveMaxFps < 0.0 ||
                effectiveMaxFps > previousEffectiveMaxFps + 1e-9;
            if (effectiveMaxFps > 0.0 && capIncreased) {
                m_frameAccumulator = 1.0 / effectiveMaxFps;
            } else {
                m_frameAccumulator = 0.0;
            }
            if (adaptiveFrameRateDebugEnabled()) {
                const char* state = !adaptiveActive ? "inactive"
                    : (adaptiveIdle ? "idle" : "active");
                const char* reason = !adaptiveActive ? "disabled_or_threshold"
                    : (adaptiveIdle ? "idle_timeout" : "interaction_or_option");
                sLog.out("[AdaptiveFPS] enabled=", m_options.enableAdaptiveFrameRate ? 1 : 0,
                         " active=", adaptiveActive ? 1 : 0,
                         " state=", state,
                         " configuredFps=", m_options.maxFps,
                         " adaptiveEffectiveFps=", adaptiveEffectiveMaxFps,
                         " finalEffectiveFps=", effectiveMaxFps,
                         " idleGraceSeconds=", kAdaptiveFrameRateIdleGraceSeconds,
                         " reason=", reason);
            }
            if (quietActive && (quietLevelChanged || m_contentQuiet->trace)) {
                sLog.out("[ContentQuiet] pacing level=",
                         contentAwareQuietLevelName(quietLevel),
                         " baseFps=", adaptiveEffectiveMaxFps,
                         " effectiveFps=", effectiveMaxFps,
                         " configuredFps=", m_options.maxFps,
                         " adaptiveIdle=", adaptiveIdle ? 1 : 0);
            }
        }

        // FPS pacing stays independent of playback rate, matching the original
        // smooth-pause path. The controller stops entering this function only
        // after the final zero-rate frame, so the paused steady state renders
        // nothing.
        // - UI free slider remains authoritative (arbitrary target FPS supported)
        // - display link remains the only clock source
        // - use accumulated time instead of hard last-frame gating to avoid stuttery pacing
        {
            Metal::OptionalSignpostScope spPacing(signpostProfile, "frame.pacing");
            if (effectiveMaxFps > 0.0) {
                const double dt = std::max(0.0, pacingNow - m_lastTickTime);
                m_lastTickTime = pacingNow;

                const double framePeriod = 1.0 / effectiveMaxFps;
                if (m_lastFrameStartTime < 0.0) {
                    m_frameAccumulator = framePeriod;
                } else {
                    // Clamp accumulation to avoid huge bursts after pauses/stalls.
                    m_frameAccumulator = std::min(m_frameAccumulator + dt, framePeriod * 4.0);
                }

                if ((m_frameAccumulator + 1e-6) < framePeriod) {
                    return;
                }
                m_frameAccumulator = std::fmod(m_frameAccumulator, framePeriod);
            } else {
                m_lastTickTime = pacingNow;
                m_frameAccumulator = 0.0;
            }
        }
        m_lastFrameStartTime = now;

        if (!m_layer || !m_layer.device) {
            return;
        }

        if (m_rebuildDisplayResourcesAfterPressure && m_w > 0 && m_h > 0) {
            m_rebuildDisplayResourcesAfterPressure = false;
            drawableSizeChanged(m_w, m_h);
        }

        const CGSize sz = m_layer.drawableSize;
        const int w = (int)sz.width;
        const int h = (int)sz.height;
        if (w > 0 && h > 0 && (w != m_w || h != m_h)) {
            Metal::OptionalSignpostScope spResize(signpostProfile, "frame.drawable_resize");
            drawableSizeChanged(w, h);
        }

        prepareEffectQualityAutoIfNeeded();
        finishEffectQualityAutoIfReady();
        const bool effectQualityAutoCalibrating = effectQualityAutoCalibrationActive();
        const std::optional<MetalFXAutoSampleTicket> metalfxAutoSample =
            prepareMetalFXAutoForNextFrame();
        const std::shared_ptr<MetalFXAutoPolicy> metalfxAutoSampleState =
            metalfxAutoSample ? m_metalfxAuto : nullptr;

        // Route/resource switches stay on the serial render queue and happen
        // before acquiring a drawable, so calibration never holds scarce
        // CAMetalLayer buffers while rebuilding display-sized RTs/scalers.
        id<CAMetalDrawable> drawable = nil;
        {
            Metal::OptionalSignpostScope spNextDrawable(signpostProfile, "frame.next_drawable");
            drawable = [m_layer nextDrawable];
        }
        if (!drawable) {
            if (metalfxAutoSample && metalfxAutoSampleState) {
                (void)metalfxAutoSampleState->cancel(*metalfxAutoSample);
            }
            return;
        }

        const auto metalfxAutoCpuStart = std::chrono::steady_clock::now();

        id<MTLCommandBuffer> cmd = nil;
        {
            Metal::OptionalSignpostScope spCommandSetup(signpostProfile, "frame.command_setup");
            cmd = [m_queue commandBuffer];
            [cmd setLabel:@"scene_macos_frame"];
            if (m_sceneRenderer) {
                m_sceneRenderer->beginCommandBuffer(cmd);
            }
        }

        // --- Animation/video clock with playback time-scale -----------------
        if (m_sceneClockPrev < 0.0) {
            m_sceneClockPrev = now;
        }
        double realFrameDt = now - m_sceneClockPrev;
        m_sceneClockPrev = now;
        // Discard pathological gaps (occlusion wake, debugger stall, first
        // frame) so the animation doesn't lurch after the app was hidden.
        realFrameDt = std::clamp(realFrameDt, 0.0, 0.25);
        // Default-off deterministic integration hook. The bounded CAMetalLayer
        // harness uses this to make provider on/off captures evaluate identical
        // scene times even when GPU queueing changes wall-clock duration. One
        // value is consumed per display tick, so FI real frames still advance
        // by two fixed intervals and interpolated ticks do not evaluate scene
        // or physics state.
        static const double kDiagnosticFixedDt = []() {
            const char* s = ::getenv("SCENE_RENDERER_FIXED_DT");
            if (!s || !s[0]) return -1.0;
            char* end = nullptr;
            const double value = std::strtod(s, &end);
            return end && *end == '\0' && std::isfinite(value) &&
                    value > 0.0 && value <= 0.25
                ? value
                : -1.0;
        }();
        if (kDiagnosticFixedDt > 0.0) {
            realFrameDt = kDiagnosticFixedDt;
        }
        const double scaleForElapsedInterval =
            m_playbackScale.load(std::memory_order_relaxed);
        const double scaleNow = PlaybackTransition::advance(
            scaleForElapsedInterval,
            m_playbackScaleTarget.load(std::memory_order_relaxed),
            realFrameDt,
            m_playbackRampSeconds);
        m_playbackScale.store(scaleNow, std::memory_order_relaxed);
        // AVPlayer ran at scaleForElapsedInterval during the interval that just
        // ended. Integrating the scene with that same rate keeps material video
        // and visual simulation aligned through both playback-rate ramps.
        m_sceneTime += realFrameDt * scaleForElapsedInterval;
        const float timeSeconds = (float)m_sceneTime;

        // Frame Interpolation uses a one-real-color-ahead display schedule.
        // The first tick seeds and presents A. The next tick renders B and
        // presents midpoint(A,B); the following tick presents retained B
        // without advancing the scene. This preserves chronological order
        // A, A/B, B, B/C, C and halves steady-state scene renders.
        //
        // Scene-level video gate: if the current scene contains a
        // video (non-empty scene.videoControls), FI is silently
        // bypassed even if the user toggle is on.  Videos have their
        // own time axis; interpolating a "middle" frame between two
        // video frames produces a blend that is NOT equal to the
        // video's own intermediate frame, yielding very visible ghost
        // / double-exposure artifacts.  The UI layer is informed via
        // SceneAppController.currentSceneHasVideo so the toggle can be
        // grayed out with a tooltip; here we defensively enforce the
        // same rule at the render layer so stale UI state cannot
        // smuggle FI past the check.
        bool sceneHasVideo = false;
        bool sceneHasShaderMotion = false;
        bool fiActive = false;
        bool puppetMotionRepresentableAfterTemporal = false;
        bool particleMotionRepresentableAfterTemporal = false;
        TemporalPuppetMotionProviderPlan puppetMotionGatePlan;
        static const bool kForceMetalFXFallbackOutput =
            SceneRuntime::envFlag(
                "SCENE_METALFX_FORCE_FALLBACK_OUTPUT", false);
        {
            Metal::OptionalSignpostScope spFiGate(signpostProfile, "frame.fi_gate");
            sceneHasVideo = !m_scene.videoControls.empty();
            // Scenes whose visible content moves via shader-domain pixel
            // shifts (shake / waterwaves / etc) cannot describe their motion
            // through the per-object MV pass.  FI streaming with MV=0 over
            // those regions blends prev+cur shake states into a visible
            // ghost — opt out of FI entirely for these scenes.
            // SCENE_FI_FORCE=1 overrides for diagnostics.
            static const bool kFiForce = []() {
                const char* s = ::getenv("SCENE_FI_FORCE");
                return s && s[0] == '1' && s[1] == '\0';
            }();
            static const bool kFiAllowShaderMotion = []() {
                const char* s = ::getenv("SCENE_FI_ALLOW_SHADER_MOTION");
                return s && s[0] == '1' && s[1] == '\0';
            }();
            sceneHasShaderMotion = m_scene.sceneHasShaderDomainMotion;
            const bool temporalCanRepresentShaderMotion =
                !sceneHasShaderMotion || shaderMotionAllowTemporalEnabled();
            bool fiAfterTemporalUpscale = false;
#if SCENE_HAVE_METALFX_TEMPORAL
            if (@available(macOS 13.0, *)) {
                const bool temporalCoreAvailable =
                    spatialUpscaleEnabled() &&
                    metalfxTemporalRequested() &&
                    m_mfxTemporalScaler && m_mfxInput &&
                    m_mfxTemporalDepth && m_mfxTemporalMotion;
                puppetMotionGatePlan = planTemporalPuppetMotionProvider(
                    temporalPuppetMotionEnabled(),
                    shaderMotionInjectionEnabled(),
                    m_sceneHasPuppetMotion,
                    temporalCoreAvailable,
                    metalfxTemporalHistoryEnabled(),
                    sceneHasVideo,
                    dedicatedPuppetMotionSceneCompatible(
                        m_scene,
                        m_transientSplitPlan.isolatesParticleHistory()));
                if (temporalCoreAvailable &&
                    temporalCanRepresentShaderMotion) {
                    id<MTLFXTemporalScaler> temporal =
                        (id<MTLFXTemporalScaler>)m_mfxTemporalScaler;
                    const auto candidateRoute = planMetalFXUpscaleRoute(
                        true,
                        m_fiCurColor != nil &&
                            !kForceMetalFXFallbackOutput,
                        static_cast<std::uint64_t>(
                            m_fiCurColor ? m_fiCurColor.usage : 0),
                        static_cast<std::uint64_t>(
                            temporal.outputTextureUsage),
                        metalfxFallbackOutputCompatible(
                            temporal.outputTextureUsage));
                    fiAfterTemporalUpscale =
                        candidateRoute.canEncodeWithCurrentResources &&
                        !m_fiMotionBridgeSuppressed;
                }
                puppetMotionRepresentableAfterTemporal =
                    temporalPuppetMotionRepresentableForFi(
                        puppetMotionGatePlan,
                        m_lastPuppetMotionObservation,
                        fiAfterTemporalUpscale,
                        m_sceneRenderer != nullptr &&
                            !m_fiMotionBridgeSuppressed &&
                            m_fiMotion != nil &&
                            m_mfxTemporalMotion != nil);
                const SceneRuntime::TemporalParticleMotionObservation
                    particleMotionObservation = m_sceneRenderer
                        ? m_sceneRenderer
                              ->lastFrameTemporalParticleMotionObservation()
                        : SceneRuntime::TemporalParticleMotionObservation{};
                const bool particleMotionInfrastructureReady =
                    temporalParticleMotionEnabled() &&
                    fiAfterTemporalUpscale &&
                    !m_fiMotionBridgeSuppressed &&
                    m_fiMotion != nil && m_mfxTemporalMotion != nil;
                particleMotionRepresentableAfterTemporal =
                    m_fiParticleMotionAdmission.update(
                        m_transientSplitPlan.historyParticleSystems != 0 &&
                            particleMotionInfrastructureReady &&
                            particleMotionObservation.proofReady(),
                        particleMotionObservation.fallbackFraction());
            }
#endif
            const FrameInterpolationContentGate fiContentGate =
                classifyFrameInterpolationContentGate(
                    sceneHasShaderMotion,
                    fiAfterTemporalUpscale,
                    kFiAllowShaderMotion,
                    m_sceneHasPuppetMotion,
                    puppetMotionRepresentableAfterTemporal,
                    m_transientSplitPlan.historyParticleSystems,
                    particleMotionRepresentableAfterTemporal,
                    kFiForce);
    #if SCENE_HAVE_METALFX_FI
            if (@available(macOS 26.0, *)) {
                fiActive = m_options.enableFrameInterpolation
                         && !sceneHasVideo
                         && !fiContentGate.blocked()
                         && !m_fiMotionBridgeSuppressed
                         && m_mfxFrameInterpolator != nil
                         && m_fiPrevColor && m_fiCurColor
                         && m_fiDepth && m_fiMotion && m_fiOutput;
            }
    #endif
            // Calibration compares complete High and Medium scene renders.
            // Interpolated frames would contaminate those samples and halve
            // the number of real A/B observations, so FI resumes afterward.
            if (effectQualityAutoCalibrating) fiActive = false;
            static bool s_loggedFiGate = false;
            const bool traceFiParticleMotion =
                SceneRuntime::envFlag(
                    "SCENE_FI_PARTICLE_MOTION_TRACE", false);
            if (!s_loggedFiGate || traceFiParticleMotion) {
                s_loggedFiGate = true;
                const SceneRuntime::TemporalParticleMotionObservation
                    particleMotionObservation = m_sceneRenderer
                        ? m_sceneRenderer
                              ->lastFrameTemporalParticleMotionObservation()
                        : SceneRuntime::TemporalParticleMotionObservation{};
                sLog.out("[FI-Gate] enableFI=", m_options.enableFrameInterpolation ? 1 : 0,
                         " hasVideo=", sceneHasVideo ? 1 : 0,
                         " hasShaderMotion=", sceneHasShaderMotion ? 1 : 0,
                         " shaderMotionBlocked=",
                             fiContentGate.shaderMotionBlocked ? 1 : 0,
                         " hasPuppetMotion=", m_sceneHasPuppetMotion ? 1 : 0,
                         " puppetMotionBlocked=",
                             fiContentGate.puppetMotionBlocked ? 1 : 0,
                         " puppetMotionProvider=",
                             puppetMotionGatePlan.active ? 1 : 0,
                         " puppetMotionReady=",
                             m_lastPuppetMotionObservation.representable() ? 1 : 0,
                         " puppetMotionReason=",
                             temporalPuppetMotionBlockReasonName(
                                 puppetMotionGatePlan.blockReason),
                         " particleSystems=", m_sceneParticleSystemCount,
                         " particleLateOverlay=",
                             m_transientSplitPlan.lateOverlayParticleSystems,
                         " particleInHistory=",
                             m_transientSplitPlan.historyParticleSystems,
                         " particleMotionBlocked=",
                             fiContentGate.particleMotionBlocked ? 1 : 0,
                         " particleMotionProvider=",
                             temporalParticleMotionEnabled() ? 1 : 0,
                         " particleMotionReady=",
                             particleMotionRepresentableAfterTemporal ? 1 : 0,
                         " particleMotionAdmitted=",
                             m_fiParticleMotionAdmission.admitted() ? 1 : 0,
                         " particleExactQuads=",
                             particleMotionObservation.exactQuads,
                         " particleMotionResidentBytes=",
                             particleMotionObservation
                                 .residentVertexBufferBytes,
                         " particleFallbackFraction=",
                             particleMotionObservation.fallbackFraction(),
                         " forced=", fiContentGate.forced ? 1 : 0,
                         " afterTemporal=", fiAfterTemporalUpscale ? 1 : 0,
                         " motionBridgeSuppressed=",
                             m_fiMotionBridgeSuppressed ? 1 : 0,
                         " fiActive=", fiActive ? 1 : 0);
            }
        }
    #if SCENE_HAVE_METALFX
        // --- Dynamic resolution controller ------------------------------
        // Steer the internal render scale to keep GPU frame time under the
        // target budget, then MetalFX-spatial upscale back to native.
        // Mutually exclusive with FI (skipped while fiActive).  Bounds
        // [0.6, 1.0], 0.1 steps, hysteresis dead-band + ~0.4s rate limit so
        // the scaler/RT rebuild stays rare and the scale doesn't oscillate.
        {
            Metal::OptionalSignpostScope spDynRes(signpostProfile, "frame.dynamic_resolution");
            if (@available(macOS 13.0, *)) {
                if (m_options.enableDynamicResolution &&
                    (m_options.metalfxPolicy == MetalFXRoutingPolicy::Spatial ||
                     m_options.metalfxPolicy == MetalFXRoutingPolicy::Temporal) &&
                    !fiActive &&
                    !effectQualityAutoCalibrating) {
                    const double gpu = m_lastGpuMs.load(std::memory_order_relaxed);
                    if (gpu > 0.0) {
                        m_dynResEmaMs = (m_dynResEmaMs <= 0.0)
                            ? gpu : (m_dynResEmaMs * 0.85 + gpu * 0.15);
                    }
                    // Use the same effective cap as pacing. At adaptive idle,
                    // dynamic resolution therefore targets the halved cadence
                    // instead of continuing to optimize for configured maxFps.
                    const double budget = (effectiveMaxFps > 0.0)
                        ? (1000.0 / effectiveMaxFps) : (1000.0 / 60.0);
                    if (m_dynResEmaMs > 0.0 &&
                        (m_dynResLastAdjust < 0.0 || (now - m_dynResLastAdjust) >= 0.4)) {
                        float newScale = m_dynResScale;
                        if (m_dynResEmaMs > budget * 0.92 && m_dynResScale > 0.6f) {
                            newScale = m_dynResScale - 0.1f;   // over budget → shrink
                        } else if (m_dynResEmaMs < budget * 0.60 && m_dynResScale < 1.0f) {
                            newScale = m_dynResScale + 0.1f;   // headroom → recover
                        }
                        newScale = std::max(0.6f, std::min(1.0f, newScale));
                        newScale = std::round(newScale * 20.0f) / 20.0f;  // 0.05 grid
                        if (std::fabs(newScale - m_dynResScale) > 0.001f) {
                            m_dynResScale = newScale;
                            m_dynResLastAdjust = now;
                            drawableSizeChanged(m_w, m_h);  // rebuild RTs + scaler
                        }
                    }
                }
            }
        }
    #endif

        if (!fiActive &&
            (m_fiSchedule.realColorCount() != 0 ||
             m_fiSchedule.presentCurrentPending())) {
            m_fiSchedule.reset();
            m_fiHistoryResetPending = true;
        }
        const bool staticShortcutRequested =
            temporalStaticShortcutEnabled();
        const bool staticShortcutTrace =
            temporalStaticShortcutTraceEnabled();
        const bool staticShortcutRequiresExactObjectMotion =
            m_scene.parallax.enabled && m_scene.parallax.staticAutoEligible;
        const bool staticShortcutExactProviderCapable =
            !staticShortcutRequiresExactObjectMotion ||
            (temporalObjectMotionEnabled() &&
             m_objectMotionPipeline != nil &&
             m_objectMotionDepthPipeline != nil);
        bool staticSceneClassificationScannedThisTick = false;
        std::uint64_t staticSceneClassificationRevision = 0;
        auto staticShortcutBlockers = [&](bool temporalReady,
                                          bool retainedOutputReady) {
            if (!staticShortcutRequested) {
                return staticShortcutBlockerBit(
                    TemporalStaticShortcutBlocker::Disabled);
            }
            TemporalStaticShortcutBlockerMask blockers =
                m_temporalStaticSceneBlockers.load(
                    std::memory_order_relaxed);
            if (!m_temporalStaticSceneClassificationStable.load(
                    std::memory_order_relaxed) &&
                !staticSceneClassificationScannedThisTick) {
                blockers = classifyTemporalStaticScene(
                    temporalStaticSceneFacts(
                        m_scene, m_assets, m_textures.get()));
                m_temporalStaticSceneBlockers.store(
                    blockers, std::memory_order_relaxed);
                staticSceneClassificationRevision =
                    m_temporalStaticShortcutExternalRevision.load(
                        std::memory_order_relaxed);
                staticSceneClassificationScannedThisTick = true;
            }
            if (!temporalReady) {
                blockers |=
                    TemporalStaticShortcutBlocker::TemporalUnavailable;
            }
            if (!temporalJitterEnabled()) {
                blockers |=
                    TemporalStaticShortcutBlocker::JitterUnavailable;
            }
            if (!retainedOutputReady) {
                blockers |= TemporalStaticShortcutBlocker::
                    RetainedOutputUnavailable;
            }
            if (!staticShortcutExactProviderCapable) {
                blockers |= TemporalStaticShortcutBlocker::
                    ExactMotionProviderUnavailable;
            }
            if (m_scene.pointerButtonDown ||
                m_scene.pendingClick01.has_value() ||
                m_scene.pendingCursorDown01.has_value() ||
                m_scene.pendingCursorUp01.has_value() ||
                m_scene.pointerClickPulse != 0.0f ||
                PlaybackTransition::active(
                    m_playbackScale.load(std::memory_order_relaxed),
                    m_playbackScaleTarget.load(
                        std::memory_order_relaxed))) {
                blockers |=
                    TemporalStaticShortcutBlocker::PendingInteraction;
            }
            if (m_options.enableDynamicResolution) {
                blockers |=
                    TemporalStaticShortcutBlocker::DynamicResolution;
            }
            if (effectQualityAutoCalibrating || metalfxAutoSample.has_value()) {
                blockers |= TemporalStaticShortcutBlocker::Calibration;
            }
            return blockers;
        };

        bool staticShortcutTemporalReady = false;
#if SCENE_HAVE_METALFX_TEMPORAL
        if (@available(macOS 13.0, *)) {
            staticShortcutTemporalReady =
                spatialUpscaleEnabled() && metalfxTemporalRequested() &&
                metalfxTemporalHistoryEnabled() &&
                m_mfxTemporalScaler && m_mfxInput &&
                m_mfxTemporalDepth && m_mfxTemporalMotion &&
                !sceneHasVideo &&
                (!sceneHasShaderMotion ||
                 shaderMotionAllowTemporalEnabled());
        }
#endif
        id<MTLTexture> staticRetainedTexture =
            fiActive ? m_fiCurColor : m_mfxOutput;
        const bool staticRetainedTextureReady =
            staticRetainedTexture != nil &&
            staticRetainedTexture.width == (NSUInteger)m_w &&
            staticRetainedTexture.height == (NSUInteger)m_h &&
            staticRetainedTexture.pixelFormat == m_layer.pixelFormat;
        const TemporalStaticRetainedRoute staticRetainedRoute = fiActive
            ? TemporalStaticRetainedRoute::FrameInterpolationCurrent
            : TemporalStaticRetainedRoute::TemporalOutput;
        const TemporalStaticShortcutDecision staticShortcutDecision =
            m_temporalStaticShortcut.beginTick({
                .blockerMask = staticShortcutBlockers(
                    staticShortcutTemporalReady,
                    staticRetainedTextureReady),
                .historyEpoch = m_temporalMotionPlan.historyEpoch,
                .externalRevision =
                    m_temporalStaticShortcutExternalRevision.load(
                        std::memory_order_relaxed),
                .retainedRoute = staticRetainedRoute,
            });
        if (staticShortcutDecision.exited) {
            ++m_temporalStaticShortcutExitCount;
            if (staticShortcutTrace) {
                sLog.out("[TemporalStaticShortcut] exit reason=",
                         temporalStaticShortcutBlockerName(
                             staticShortcutDecision.reasonMask),
                         " mask=0x", std::hex,
                         staticShortcutDecision.reasonMask, std::dec,
                         " exits=", m_temporalStaticShortcutExitCount);
            }
            invalidateTemporalMotionHistory(
                TemporalHistoryInvalidationReason::StaticShortcutExit);
        }
        const bool staticRetainedFrame =
            staticShortcutDecision.reuseRetainedOutput;
        if (staticRetainedFrame) {
            ++m_temporalStaticShortcutReplayCount;
            if (staticShortcutTrace &&
                (m_temporalStaticShortcutReplayCount == 1 ||
                 (m_temporalStaticShortcutReplayCount % 120u) == 0u)) {
                sLog.out("[TemporalStaticShortcut] replay count=",
                         m_temporalStaticShortcutReplayCount,
                         " route=", fiActive ? "temporal-fi" : "temporal",
                         " output=", (int)staticRetainedTexture.width, "x",
                         (int)staticRetainedTexture.height);
            }
        }
        FrameInterpolationTickPlan fiTick = staticRetainedFrame
            ? FrameInterpolationTickPlan{
                  FrameInterpolationTickAction::PresentRetainedCurrent}
            : m_fiSchedule.beginTick(fiActive);
        const bool retainedCurrentFrame =
            fiTick.presentsRetainedCurrent();
        bool contentQuietMotionReliable = false;
        bool frameUsedTemporalMetalFX = false;
        bool frameUsedSpatialMetalFX = false;
        MetalFXUpscaleRoute frameUpscaleRoute{};

        if (fiTick.rendersScene()) {
            Metal::OptionalSignpostScope spRealFrame(signpostProfile, fiActive ? "frame.real_fi" : "frame.real");
            // --- REAL FRAME ---------------------------------------------
            // When FI is active, ping-pong the two history textures so
            // the previous frame is preserved in m_fiPrevColor while the
            // new render goes into m_fiCurColor.  Otherwise, the render
            // targets the drawable (optionally through MetalFX Spatial).
            id<MTLTexture> renderTarget = drawable.texture;
            if (fiActive) {
                std::swap(m_fiPrevColor, m_fiCurColor);
                renderTarget = m_fiCurColor;
            }
            id<MTLTexture> temporalShaderMotionTexture = nil;
            bool temporalShaderMotionActive = false;
            bool temporalParticleReactiveActive = false;
            bool temporalJitterActive = false;
            TemporalJitterSample temporalJitterSample{};
            TemporalPuppetMotionProviderPlan puppetMotionFramePlan;
            bool sceneRendersToMetalFXInput = false;
            bool sceneUsesTemporalMetalFX = false;
        #if SCENE_HAVE_METALFX
            // MetalFX upscaling may feed FI. In that chained mode the scene
            // renders into the low-resolution MetalFX input and a compatible
            // scaler writes display-resolution color directly into the current
            // FI history texture. The established m_mfxOutput+blit route remains
            // a fail-closed fallback for incompatible usage requirements.
            if (@available(macOS 13.0, *)) {
                bool temporalUpscaleForRender = false;
                bool spatialUpscaleForRender = false;

            #if SCENE_HAVE_METALFX_TEMPORAL
                const bool temporalCoreReady =
                    spatialUpscaleEnabled() &&
                    m_mfxTemporalScaler && m_mfxInput &&
                    m_mfxTemporalDepth && m_mfxTemporalMotion;
                if (temporalCoreReady) {
                    id<MTLFXTemporalScaler> temporal =
                        (id<MTLFXTemporalScaler>)m_mfxTemporalScaler;
                    frameUpscaleRoute = planMetalFXUpscaleRoute(
                        fiActive,
                        m_fiCurColor != nil &&
                            !kForceMetalFXFallbackOutput,
                        static_cast<std::uint64_t>(
                            m_fiCurColor ? m_fiCurColor.usage : 0),
                        static_cast<std::uint64_t>(
                            temporal.outputTextureUsage),
                        metalfxFallbackOutputCompatible(
                            temporal.outputTextureUsage));
                    bool routeReady =
                        frameUpscaleRoute.canEncodeWithCurrentResources;
                    if (frameUpscaleRoute.requiresFallbackOutput) {
                        routeReady = ensureMetalFXFallbackOutput(
                            temporal.outputTextureUsage,
                            fiActive
                                ? "temporal-fi-history"
                                : "temporal-present");
                        if (routeReady) {
                            frameUpscaleRoute.allocateFallbackOutput = false;
                            frameUpscaleRoute.canEncodeWithCurrentResources = true;
                        }
                    }
                    temporalUpscaleForRender = routeReady;
                }
            #endif

                const bool spatialCoreReady =
                    spatialUpscaleEnabled() &&
                    !temporalUpscaleForRender &&
                    m_mfxSpatialScaler && m_mfxInput;
                if (spatialCoreReady) {
                    id<MTLFXSpatialScaler> spatial =
                        (id<MTLFXSpatialScaler>)m_mfxSpatialScaler;
                    frameUpscaleRoute = planMetalFXUpscaleRoute(
                        fiActive,
                        m_fiCurColor != nil &&
                            !kForceMetalFXFallbackOutput,
                        static_cast<std::uint64_t>(
                            m_fiCurColor ? m_fiCurColor.usage : 0),
                        static_cast<std::uint64_t>(
                            spatial.outputTextureUsage),
                        metalfxFallbackOutputCompatible(
                            spatial.outputTextureUsage));
                    bool routeReady =
                        frameUpscaleRoute.canEncodeWithCurrentResources;
                    if (frameUpscaleRoute.requiresFallbackOutput) {
                        routeReady = ensureMetalFXFallbackOutput(
                            spatial.outputTextureUsage,
                            fiActive
                                ? "spatial-fi-history"
                                : "spatial-present");
                        if (routeReady) {
                            frameUpscaleRoute.allocateFallbackOutput = false;
                            frameUpscaleRoute.canEncodeWithCurrentResources = true;
                        }
                    }
                    spatialUpscaleForRender = routeReady;
                }

                const bool metalfxUpscaleActive =
                    temporalUpscaleForRender || spatialUpscaleForRender;
                if (metalfxUpscaleActive) {
                    renderTarget = m_mfxInput;
                    sceneRendersToMetalFXInput = true;
                    sceneUsesTemporalMetalFX = temporalUpscaleForRender;
                    frameUsedTemporalMetalFX = temporalUpscaleForRender;
                    frameUsedSpatialMetalFX = spatialUpscaleForRender;
                    const bool shaderMotionInject = shaderMotionInjectionEnabled();
                    puppetMotionFramePlan = planTemporalPuppetMotionProvider(
                        temporalPuppetMotionEnabled(),
                        shaderMotionInject,
                        m_sceneHasPuppetMotion,
                        temporalUpscaleForRender,
                        metalfxTemporalHistoryEnabled(),
                        sceneHasVideo,
                        dedicatedPuppetMotionSceneCompatible(
                            m_scene,
                            m_transientSplitPlan.isolatesParticleHistory()));
                    const bool shaderMotionAllowTemporal = shaderMotionAllowTemporalEnabled();
                    const bool shaderMotionBlocksTemporal =
                        sceneHasShaderMotion && !shaderMotionAllowTemporal;
                    const bool temporalHistoryAllowedForRender =
                        temporalUpscaleForRender &&
                        metalfxTemporalHistoryEnabled() &&
                        !sceneHasVideo &&
                        !shaderMotionBlocksTemporal;
                    temporalJitterActive =
                        temporalHistoryAllowedForRender &&
                        temporalJitterEnabled();
                    temporalShaderMotionActive =
                        temporalHistoryAllowedForRender &&
                        (shaderMotionInject || puppetMotionFramePlan.active);
                    temporalParticleReactiveActive =
                        temporalHistoryAllowedForRender &&
                        (temporalParticleReactiveEnabled() ||
                         temporalParticleMotionEnabled()) &&
                        m_mfxTemporalReactiveMask != nil &&
                        !m_temporalParticleReactiveIds.empty();
                    if (SceneRuntime::envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
                        static int s_lastTemporalShaderMotionRoute = -1;
                        const int routeState =
                            (temporalUpscaleForRender ? 1 : 0) |
                            (temporalHistoryAllowedForRender ? 2 : 0) |
                            (shaderMotionInject ? 4 : 0) |
                            (shaderMotionAllowTemporal ? 8 : 0) |
                            (sceneHasVideo ? 16 : 0) |
                            (sceneHasShaderMotion ? 32 : 0) |
                            (temporalShaderMotionActive ? 64 : 0) |
                            (puppetMotionFramePlan.active ? 128 : 0);
                        if (s_lastTemporalShaderMotionRoute != routeState) {
                            s_lastTemporalShaderMotionRoute = routeState;
                            sLog.out("[MetalFX-TAA] shader_motion_route temporalUpscale=",
                                     temporalUpscaleForRender ? 1 : 0,
                                     " historyAllowed=",
                                     temporalHistoryAllowedForRender ? 1 : 0,
                                     " inject=", shaderMotionInject ? 1 : 0,
                                     " allowTemporal=", shaderMotionAllowTemporal ? 1 : 0,
                                     " hasVideo=", sceneHasVideo ? 1 : 0,
                                     " hasShaderMotion=", sceneHasShaderMotion ? 1 : 0,
                                     " puppetProvider=",
                                         puppetMotionFramePlan.active ? 1 : 0,
                                     " puppetReason=",
                                         temporalPuppetMotionBlockReasonName(
                                             puppetMotionFramePlan.blockReason),
                                     " active=", temporalShaderMotionActive ? 1 : 0);
                        }
                    }
	                    if (temporalShaderMotionActive ||
	                        temporalParticleReactiveActive) {
	                        temporalShaderMotionTexture = m_mfxTemporalMotion;
	                    }
	                    if (temporalShaderMotionActive) {
	                        if (!SceneRuntime::envFlag("SCENE_SHADER_MOTION_DEFER_TEMPORAL_CLEAR", false)) {
	                            encodeClearColorTarget(cmd, m_mfxTemporalMotion,
	                                                   MTLClearColorMake(0.0, 0.0, 0.0, 0.0),
	                                                   @"metalfx_temporal_shader_motion_clear");
	                        }
	                    }
                    if (m_mfxTemporalReactiveMask) {
                        encodeClearColorTarget(cmd, m_mfxTemporalReactiveMask,
                                               MTLClearColorMake(0.0, 0.0, 0.0, 0.0),
                                               @"metalfx_temporal_reactive_clear");
                    }
                }
            }
        #endif

            bool collectEffectQualityAutoSample = false;
            std::shared_ptr<EffectQualityAutoState> effectQualityAutoSampleState;
            const DynamicDistortionQuality effectiveEffectQuality =
                effectQualityForNextRealFrame(collectEffectQualityAutoSample,
                                              effectQualityAutoSampleState);
            const auto effectQualityCpuStart = std::chrono::steady_clock::now();
            const bool maskBoundaryReconstructionEnabled =
                m_options.maskBoundaryReconstructionQuality !=
                MaskBoundaryReconstructionQuality::Off;
            const float maskBoundaryReconstructionScale =
                m_options.maskBoundaryReconstructionQuality ==
                        MaskBoundaryReconstructionQuality::Balanced
                    ? 0.75f
                    : 0.5f;
            if (temporalJitterActive) {
                temporalJitterSample = m_temporalJitterSequence.advance();
                if (SceneRuntime::envFlag(
                        "SCENE_METALFX_TEMPORAL_JITTER_TRACE", false)) {
                    sLog.out("[MetalFX-TAA] jitter realFramePhase=",
                             temporalJitterSample.phase,
                             " offsetPx=", temporalJitterSample.x, ",",
                             temporalJitterSample.y,
                             " input=", m_renderW, "x", m_renderH,
                             " fiActive=", fiActive ? 1 : 0);
                }
            }
            const SceneRuntime::RenderResolutionContext resolutionContext{
                .displayExtent = {m_w, m_h},
                .internalExtent = {
                    renderTarget ? (int)renderTarget.width : m_renderW,
                    renderTarget ? (int)renderTarget.height : m_renderH,
                },
                .upscalePath = sceneRendersToMetalFXInput
                    ? (sceneUsesTemporalMetalFX
                           ? SceneRuntime::UpscalePath::MetalFXTemporalExperimental
                           : SceneRuntime::UpscalePath::MetalFXSpatial)
                    : SceneRuntime::UpscalePath::Native,
                .epoch = m_renderResolutionEpoch,
                .temporalJitterPixels = {
                    temporalJitterSample.x,
                    temporalJitterSample.y,
                },
                .temporalJitterActive = temporalJitterActive,
            };
            const bool temporalMotionConsumersActive =
                sceneUsesTemporalMetalFX || fiActive;
            const bool objectMotionProviderEnabled =
                temporalObjectMotionEnabled() &&
                m_objectMotionPipeline != nil &&
                m_objectMotionDepthPipeline != nil &&
                temporalMotionConsumersActive &&
                !sceneHasVideo &&
                !temporalShaderMotionActive;
            const bool combinedDepthCaptureEnabled =
                temporalCombinedDepthEnabled() &&
                m_objectDepthPipeline != nil &&
                temporalShaderMotionActive &&
                frameUsedTemporalMetalFX &&
                !sceneHasVideo;
            TemporalObjectDepthFrame combinedDepthFrame;
            bool combinedDepthEncodeReady = false;
            static const bool kPreserveSimulationElapsedTimeDiagnostic =
                SceneRuntime::envFlag(
                    "SCENE_RENDERER_PRESERVE_ELAPSED_DT", false);
            m_sceneRenderer->render(
                m_scene, m_assets, cmd, renderTarget, timeSeconds,
                m_options.outputScalingMode, m_options.enableAggressiveOptimization,
                effectiveEffectQuality, m_options.msaaSampleCount,
                m_options.enableDeferredFinalRoi, m_options.enableLazyImagePingRts,
                m_options.enablePuppetEffectCompaction,
                m_options.enablePuppetSparseTemporalEffects,
                temporalShaderMotionTexture, temporalShaderMotionActive,
                puppetMotionFramePlan.active,
                objectMotionProviderEnabled,
                combinedDepthCaptureEnabled,
                (temporalShaderMotionActive ||
                 temporalParticleReactiveActive)
                    ? m_mfxTemporalReactiveMask
                    : nil,
                (float)scaleNow, textSupersampleScale(),
                maskBoundaryReconstructionEnabled,
                maskBoundaryReconstructionScale,
                resolutionContext,
                fiActive || kPreserveSimulationElapsedTimeDiagnostic,
                m_transientSplitPlan.lateOverlayParticleIds,
                temporalParticleReactiveActive
                    ? std::span<const int>(
                          m_temporalParticleReactiveIds.data(),
                          m_temporalParticleReactiveIds.size())
                    : std::span<const int>{});
            if (combinedDepthCaptureEnabled && m_sceneRenderer) {
                combinedDepthFrame = makeTemporalObjectDepthFrame(
                    m_sceneRenderer->lastFrameObjectMotionGeometries(),
                    m_sceneRenderer
                        ->lastFrameObjectMotionObservationComplete(),
                    temporalMaximumSceneIndex(m_scene));
                combinedDepthEncodeReady = objectDepthFrameResourcesReady(
                    combinedDepthFrame,
                    m_sceneRenderer
                        ->lastFrameObjectMotionCoverageSources());
                if (temporalParticleReactiveActive) {
                    combinedDepthEncodeReady =
                        combinedDepthEncodeReady &&
                        m_objectDepthReactiveFarPipeline != nil &&
                        m_mfxTemporalReactiveMask != nil;
                }
                if (temporalCombinedDepthTraceEnabled()) {
                    sLog.out(
                        "[TemporalCombinedDepth] frame=",
                        m_temporalMotionPlan.currentRealFrameId + 1,
                        " requested=1 complete=",
                        combinedDepthFrame.observationComplete ? 1 : 0,
                        " candidates=", combinedDepthFrame.candidateCount,
                        " valid=", combinedDepthFrame.validCount,
                        " invalid=", combinedDepthFrame.invalidCount,
                        " duplicate=", combinedDepthFrame.duplicateCount,
                        " particleFarMask=",
                        temporalParticleReactiveActive ? 1 : 0,
                        " ready=", combinedDepthEncodeReady ? 1 : 0);
                    if (!combinedDepthEncodeReady) {
                        const auto& geometries = m_sceneRenderer
                            ->lastFrameObjectMotionGeometries();
                        const auto& sources = m_sceneRenderer
                            ->lastFrameObjectMotionCoverageSources();
                        for (const auto& geometry : geometries) {
                            const bool finiteGeometry =
                                detail::finiteObjectMotionGeometry(geometry);
                            const bool finiteCoverage =
                                detail::finiteObjectMotionCoverage(geometry);
                            const bool sourceReady =
                                geometry.coverageSourceIndex < sources.size() &&
                                sources[geometry.coverageSourceIndex].objectId ==
                                    geometry.objectId &&
                                sources[geometry.coverageSourceIndex].texture != nil;
                            if (finiteGeometry && finiteCoverage && sourceReady) {
                                continue;
                            }
                            sLog.out(
                                "[TemporalCombinedDepth] invalid obj=",
                                geometry.objectId,
                                " sceneIndex=", geometry.sceneIndex,
                                " geometry=", finiteGeometry ? 1 : 0,
                                " coverage=", finiteCoverage ? 1 : 0,
                                " source=", sourceReady ? 1 : 0,
                                " topology=", geometry.topologyToken,
                                " coverageTopology=",
                                geometry.coverageTopologyToken,
                                " coverageIndex=",
                                geometry.coverageSourceIndex,
                                " sourceCount=", sources.size(),
                                " alpha=", geometry.coverageAlphaScale,
                                " mode=", static_cast<int>(
                                    geometry.coverageMode));
                        }
                    }
                }
            }
            // SceneRenderer resolves pointer-smoothed parallax during the real
            // render. Advance the shared interval only after that update so
            // Temporal and FI observe the same resolved previous/current
            // displacement. FI-only display ticks never enter this branch.
            m_temporalMotionPlan = m_temporalMotionHistory.advance(
                now,
                m_sceneTime,
                {
                    m_scene.parallaxDisplacement.x,
                    m_scene.parallaxDisplacement.y,
                });
            const double effectQualityCpuMs =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - effectQualityCpuStart).count();
            const SceneRuntime::FrameEncoderSummary effectQualityEncoderSummary =
                m_sceneRenderer->lastFrameEncoderSummary();
            if (collectEffectQualityAutoSample && effectQualityAutoSampleState) {
                const bool mediumSample =
                    effectiveEffectQuality == DynamicDistortionQuality::Balanced;
                auto sampleState = effectQualityAutoSampleState;
                const double cpuMs = effectQualityCpuMs;
                const int renderEncoders = effectQualityEncoderSummary.renderEncoders;
                const int effectEncoders = effectQualityEncoderSummary.effectEncoders;
                [cmd addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                    const double gpuMs =
                        (completed.GPUEndTime - completed.GPUStartTime) * 1000.0;
                    if (completed.status == MTLCommandBufferStatusError ||
                        !(gpuMs > 0.0) || gpuMs >= 1000.0) {
                        return;
                    }
                    std::lock_guard<std::mutex> lock(sampleState->mutex);
                    if (sampleState->completed) return;
                    auto& samples = mediumSample
                        ? sampleState->mediumSamples
                        : sampleState->highSamples;
                    // The render thread may submit a few extra frames before
                    // prior completion handlers arrive. Bound retained data.
                    if (samples.size() >= 16) return;
                    samples.push_back({gpuMs, cpuMs, renderEncoders, effectEncoders});
                    if (SceneRuntime::envFlag("SCENE_EFFECT_QUALITY_AUTO_TRACE", false)) {
                        sLog.out("[EffectQualityAuto] sample tier=",
                                 mediumSample ? "medium" : "high",
                                 " gpuMs=", gpuMs,
                                 " cpuMs=", cpuMs,
                                 " renderEnc=", renderEncoders,
                                 " effectEnc=", effectEncoders,
                                 " n=", samples.size());
                    }
                }];
            }
            const bool shaderMotionUnsupportedTemporalThisFrame =
                temporalShaderMotionActive &&
                m_sceneRenderer &&
                m_sceneRenderer->shaderMotionUnsupportedTemporalThisFrame();
            const TemporalPuppetMotionFrameObservation
                puppetMotionObservation = m_sceneRenderer
                    ? m_sceneRenderer->lastFramePuppetMotionObservation()
                    : TemporalPuppetMotionFrameObservation{};
            const SceneRuntime::TemporalParticleReactiveObservation
                particleReactiveObservation = m_sceneRenderer
                    ? m_sceneRenderer
                          ->lastFrameTemporalParticleReactiveObservation()
                    : SceneRuntime::TemporalParticleReactiveObservation{};
            const SceneRuntime::TemporalParticleMotionObservation
                particleMotionObservation = m_sceneRenderer
                    ? m_sceneRenderer
                          ->lastFrameTemporalParticleMotionObservation()
                    : SceneRuntime::TemporalParticleMotionObservation{};
            const bool hasHistoryParticles =
                m_transientSplitPlan.historyParticleSystems != 0;
            const bool particleMotionFrameRepresentable =
                !hasHistoryParticles ||
                m_fiParticleMotionAdmission.update(
                    temporalParticleMotionEnabled() &&
                        frameUsedTemporalMetalFX &&
                        !m_fiMotionBridgeSuppressed &&
                        particleMotionObservation.proofReady(),
                    particleMotionObservation.fallbackFraction());
            if (!hasHistoryParticles) {
                m_fiParticleMotionAdmission.reset();
            }
            const TemporalMotionValidity historyParticleValidity =
                m_transientSplitPlan.historyParticleSystems == 0
                    ? TemporalMotionValidity::Valid
                    : (temporalParticleReactiveActive &&
                       particleReactiveObservation.complete
                           ? TemporalMotionValidity::Valid
                           : TemporalMotionValidity::DiscardHistory);
            m_lastPuppetMotionObservation = puppetMotionObservation;
            const bool puppetMotionHistoryDiscard =
                puppetMotionFramePlan.active &&
                puppetMotionObservation.requiresHistoryDiscard();
            contentQuietMotionReliable =
                !sceneHasShaderMotion ||
                (temporalShaderMotionActive &&
                 !shaderMotionUnsupportedTemporalThisFrame);

            const TemporalObjectMotionFrame* objectMotionFrame = nullptr;
            if (objectMotionProviderEnabled) {
                const auto& frame = m_temporalObjectMotionHistory.advance(
                    m_temporalMotionPlan,
                    m_sceneRenderer->lastFrameObjectMotionGeometries(),
                    static_cast<float>(m_w),
                    static_cast<float>(m_h),
                    m_sceneRenderer
                        ->lastFrameObjectMotionObservationComplete());
                objectMotionFrame = &frame;
                if (frame.requiresHistoryDiscard() &&
                    m_temporalMotionPlan.intervalValidity ==
                        TemporalMotionValidity::Valid) {
                    if (m_temporalMotionHistory.reseedCurrent(
                            m_temporalMotionPlan,
                            TemporalHistoryInvalidationReason::ObjectDiscontinuity)) {
                        m_temporalObjectMotionHistory.reseedCurrent(
                            m_temporalMotionPlan);
                        objectMotionFrame =
                            &m_temporalObjectMotionHistory.frame();
                    }
                }
            } else {
                m_temporalObjectMotionHistory.reset();
            }
            TemporalHistoryInvalidationReason rendererMotionInvalidation =
                TemporalHistoryInvalidationReason::None;
            if (shaderMotionUnsupportedTemporalThisFrame) {
                rendererMotionInvalidation |=
                    TemporalHistoryInvalidationReason::UnsupportedMotion;
            }
            if (puppetMotionHistoryDiscard) {
                rendererMotionInvalidation |=
                    TemporalHistoryInvalidationReason::PuppetDiscontinuity;
            }
            if (rendererMotionInvalidation !=
                TemporalHistoryInvalidationReason::None) {
                if (m_temporalMotionHistory.reseedCurrent(
                        m_temporalMotionPlan,
                        rendererMotionInvalidation) &&
                    objectMotionProviderEnabled) {
                    m_temporalObjectMotionHistory.reseedCurrent(
                        m_temporalMotionPlan);
                    objectMotionFrame =
                        &m_temporalObjectMotionHistory.frame();
                }
            }
            bool objectMotionProviderEncodeReady =
                objectMotionProviderEnabled && objectMotionFrame != nullptr &&
                objectMotionFrameResourcesReady(
                    *objectMotionFrame,
                    m_sceneRenderer
                        ->lastFrameObjectMotionCoverageSources());
            m_temporalMotionPlan.coverage = classifyTemporalMotionSources(
                summarizeTemporalMotionSources(
                    m_scene,
                    temporalMotionConsumersActive,
                    temporalShaderMotionActive,
                    shaderMotionUnsupportedTemporalThisFrame,
                    puppetMotionFramePlan.active,
                    &puppetMotionObservation,
                    objectMotionProviderEnabled,
                    objectMotionProviderEncodeReady,
                    objectMotionFrame,
                    m_transientSplitPlan.historyParticleSystems,
                    m_transientSplitPlan.lateOverlayParticleSystems,
                    historyParticleValidity));
            const bool particleHistoryDiscard =
                (m_temporalMotionPlan.coverage.discardSourceMask &
                 temporalMotionSourceBit(TemporalMotionSource::Particle)) != 0u;
            if (particleHistoryDiscard &&
                m_temporalMotionHistory.reseedCurrent(
                    m_temporalMotionPlan,
                    TemporalHistoryInvalidationReason::ParticleDiscontinuity) &&
                objectMotionProviderEnabled) {
                // The color remains the new seed, but every sparse object entry
                // must carry the same incremented epoch. Otherwise the next
                // particle-free interval would falsely look discontinuous.
                m_temporalObjectMotionHistory.reseedCurrent(
                    m_temporalMotionPlan);
                objectMotionFrame =
                    &m_temporalObjectMotionHistory.frame();
                objectMotionProviderEncodeReady = false;
            }
            if (m_temporalMotionPlan.requiresHistoryDiscard()) {
                m_fiHistoryResetPending = true;
                // A pair that crosses a discontinuity is not a legal FI
                // interval. Keep the just-rendered current color as the new
                // one-frame seed and present it directly. The next real render
                // will form the first continuous prev/current pair.
                if (fiTick.encodesInterpolation()) {
                    fiTick.reseedWithRenderedCurrent();
                }
            }
            traceTemporalMotionPlan(sceneUsesTemporalMetalFX, fiActive);

        #if SCENE_HAVE_METALFX
            if (@available(macOS 13.0, *)) {
                const bool temporalUpscaleActive =
                    frameUsedTemporalMetalFX;
                const bool spatialUpscaleActive =
                    frameUsedSpatialMetalFX;

                if (temporalUpscaleActive) {
                #if SCENE_HAVE_METALFX_TEMPORAL
                    Metal::OptionalSignpostScope spTemporal(signpostProfile, "frame.temporal_encode");
                    id<MTLFXTemporalScaler> s = (id<MTLFXTemporalScaler>)m_mfxTemporalScaler;
                    const auto& upscaleRoute = frameUpscaleRoute;
                    if (SceneRuntime::envFlag("SCENE_METALFX_CHAIN_TRACE", false)) {
                        static int s_lastTemporalChainRoute = -1;
                        const int routeState =
                            (!fiActive
                                 ? 0
                                 : (upscaleRoute.writeDirectlyToFrameInterpolationHistory
                                        ? 1
                                        : 2)) |
                            (m_mfxOutput ? 4 : 0) |
                            (kForceMetalFXFallbackOutput ? 8 : 0);
                        if (routeState != s_lastTemporalChainRoute) {
                            s_lastTemporalChainRoute = routeState;
                            sLog.out("[MetalFX-Chain] scaler=temporal fiActive=",
                                     fiActive ? 1 : 0,
                                     " directHistory=",
                                     upscaleRoute.writeDirectlyToFrameInterpolationHistory ? 1 : 0,
                                     " fallbackCopy=",
                                     upscaleRoute.copyIntermediateToFrameInterpolationHistory ? 1 : 0,
                                     " fallbackRequired=",
                                     upscaleRoute.requiresFallbackOutput ? 1 : 0,
                                     " fallbackAllocated=", m_mfxOutput ? 1 : 0,
                                     " forcedFallback=",
                                     kForceMetalFXFallbackOutput ? 1 : 0,
                                     " historyUsage=",
                                     (unsigned long long)(m_fiCurColor ? m_fiCurColor.usage : 0),
                                     " outputUsage=",
                                     (unsigned long long)s.outputTextureUsage);
                        }
                    }
                    s.colorTexture = m_mfxInput;
                    s.depthTexture = m_mfxTemporalDepth;
                    s.motionTexture = m_mfxTemporalMotion;
                    s.outputTexture =
                        upscaleRoute.writeDirectlyToFrameInterpolationHistory
                            ? m_fiCurColor
                            : m_mfxOutput;
#if SCENE_HAVE_METALFX_TEMPORAL_REACTIVE_MASK
                    if (@available(macOS 14.4, *)) {
                        s.reactiveMaskTexture = m_mfxTemporalReactiveMask;
                    }
#endif
                    s.inputContentWidth = (NSUInteger)m_renderW;
                    s.inputContentHeight = (NSUInteger)m_renderH;
                    s.preExposure = 1.0f;
                    s.jitterOffsetX = temporalJitterSample.x;
                    s.jitterOffsetY = temporalJitterSample.y;
                    s.motionVectorScaleX = 1.0f;
                    s.motionVectorScaleY = 1.0f;
                    s.depthReversed = NO;

                    const bool shaderMotionAllowTemporal = shaderMotionAllowTemporalEnabled();
                    const bool shaderMotionBlocksTemporal =
                        sceneHasShaderMotion && !shaderMotionAllowTemporal;
                    const bool historyAllowed =
                        metalfxTemporalHistoryEnabled() && !sceneHasVideo && !shaderMotionBlocksTemporal;
                    const bool exactTemporalObjectGuides =
                        historyAllowed && !temporalShaderMotionActive &&
                        objectMotionProviderEncodeReady;
                    const bool exactTemporalCombinedDepth =
                        historyAllowed && temporalShaderMotionActive &&
                        combinedDepthCaptureEnabled &&
                        combinedDepthEncodeReady;
                    if (exactTemporalCombinedDepth) {
                        encodeObjectDepthTexture(
                            cmd,
                            m_mfxTemporalDepth,
                            m_objectDepthPipeline,
                            m_objectDepthReactiveFarPipeline,
                            combinedDepthFrame,
                            m_sceneRenderer
                                ->lastFrameObjectMotionCoverageSources(),
                            temporalJitterSample,
                            temporalParticleReactiveActive
                                ? m_mfxTemporalReactiveMask
                                : nil,
                            @"metalfx_temporal_combined_depth");
                    } else if (!exactTemporalObjectGuides) {
                        // Depth must describe this real color interval. A
                        // disabled/incomplete provider has no exact current
                        // ownership signal, so fail closed to far rather than
                        // reusing the previous frame's depth or exposing a
                        // partial foreground map.
                        encodeClearColorTarget(
                            cmd,
                            m_mfxTemporalDepth,
                            MTLClearColorMake(1.0, 0.0, 0.0, 0.0),
                            @"metalfx_temporal_depth_far_clear");
                    }
                    static bool s_loggedTemporalHistoryGate = false;
                    if (metalfxTemporalHistoryEnabled() && !historyAllowed && !s_loggedTemporalHistoryGate) {
                        s_loggedTemporalHistoryGate = true;
                        sLog.out("[MetalFX-TAA] temporal history gated off hasVideo=",
	                                 sceneHasVideo ? 1 : 0,
	                                 " hasShaderMotion=", sceneHasShaderMotion ? 1 : 0);
                    }
                    if (historyAllowed) {
                        if (shaderMotionUnsupportedTemporalThisFrame) {
                            static bool s_loggedTemporalUnsupportedReset = false;
                            if (!s_loggedTemporalUnsupportedReset) {
                                s_loggedTemporalUnsupportedReset = true;
                                sLog.out("[MetalFX-TAA] temporal history reset by unsupported shader-domain motion");
                            }
                        }
                        // When per-pixel shader-domain motion was
                        // injected this frame (temporalShaderMotionActive), the
                        // scene render has already composited a real per-pixel
                        // motion field into m_mfxTemporalMotion (full-frame
                        // passes write it directly; puppet/effect/compose layers
                        // composite their local motion RTs in via MotionCopy).
                        // This pass runs LAST with loadAction=Load and would
                        // overwrite every object's AABB with one flat (mvx,mvy)
                        // constant — collapsing the composited per-pixel field
                        // into solid-color rectangles (uniform direction + speed
                        // per object), which is exactly what breaks temporal
                        // reprojection.  Skip it so the per-pixel field reaches
                        // the scaler intact; the fallback still runs when no
                        // shader-domain motion is being produced.
                        {
                            Metal::OptionalSignpostScope spTemporalMotion(
                                signpostProfile, "frame.motion.temporal");
                            const bool legacyObjectMotionFillEnabled =
                                !SceneRuntime::envFlag(
                                    "SCENE_METALFX_DISABLE_OBJECT_MOTION", false);
                            if (!temporalShaderMotionActive &&
                                objectMotionProviderEncodeReady) {
                                encodeObjectMotionTexture(
                                    cmd,
                                    m_mfxTemporalMotion,
                                    m_mfxTemporalDepth,
                                    m_objectMotionPipeline,
                                    m_objectMotionDepthPipeline,
                                    m_temporalObjectMotionHistory.frame(),
                                    m_sceneRenderer
                                        ->lastFrameObjectMotionCoverageSources(),
                                    temporalJitterSample,
                                    @"metalfx_temporal_motion_object_quads");
                            } else if (!temporalShaderMotionActive &&
                                       legacyObjectMotionFillEnabled) {
                                // Phase-2.2 AABB/parallax fallback retained as
                                // the exact SCENE_TEMPORAL_OBJECT_MOTION=0
                                // rollback.
                                const float dx =
                                    m_temporalMotionPlan.parallaxDelta.x;
                                const float dy =
                                    m_temporalMotionPlan.parallaxDelta.y;

                                MTLRenderPassDescriptor* mrpd =
                                    [MTLRenderPassDescriptor new];
                                mrpd.colorAttachments[0].texture =
                                    m_mfxTemporalMotion;
                                mrpd.colorAttachments[0].loadAction =
                                    MTLLoadActionClear;
                                mrpd.colorAttachments[0].storeAction =
                                    MTLStoreActionStore;
                                mrpd.colorAttachments[0].clearColor =
                                    MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                                id<MTLRenderCommandEncoder> menc =
                                    [cmd renderCommandEncoderWithDescriptor:mrpd];
                                [menc setLabel:@"metalfx_temporal_motion_per_object"];

                                if (m_mfxTemporalMvPipeline &&
                                    m_scene.parallax.enabled) {
                                    [menc setRenderPipelineState:m_mfxTemporalMvPipeline];
                                    const float amount = m_scene.parallax.amount;
                                    const float orthoW =
                                        std::max(1.0f, m_scene.orthoSize.x);
                                    const float orthoH =
                                        std::max(1.0f, m_scene.orthoSize.y);
                                    const float sx = (float)m_renderW / orthoW;
                                    const float sy = (float)m_renderH / orthoH;
                                    for (const auto& obj : m_scene.objects) {
                                        if (obj.fullscreen) continue;
                                        if (obj.size.x <= 0.0f ||
                                            obj.size.y <= 0.0f) {
                                            continue;
                                        }

                                        const float mvx =
                                            -dx * (float)m_renderW * amount *
                                            obj.parallaxDepth.x;
                                        const float mvy =
                                            -dy * (float)m_renderH * amount *
                                            obj.parallaxDepth.y;

                                        const glm::vec3 o3 =
                                            SceneRuntime::vec3FromSetting(obj.origin)
                                                .value_or(glm::vec3(0.0f));
                                        const glm::vec3 s3 =
                                            SceneRuntime::vec3FromSetting(obj.scale)
                                                .value_or(glm::vec3(1.0f));
                                        const float hx =
                                            0.5f * obj.size.x * s3.x;
                                        const float hy =
                                            0.5f * obj.size.y * s3.y;
                                        const float cx = o3.x;
                                        const float cy = o3.y;

                                        float xMin = (cx - hx) * sx +
                                            temporalJitterSample.x;
                                        float xMax = (cx + hx) * sx +
                                            temporalJitterSample.x;
                                        float yMin = (orthoH - (cy + hy)) * sy +
                                            temporalJitterSample.y;
                                        float yMax = (orthoH - (cy - hy)) * sy +
                                            temporalJitterSample.y;
                                        if (xMax < 0 || yMax < 0 ||
                                            xMin >= (float)m_renderW ||
                                            yMin >= (float)m_renderH) {
                                            continue;
                                        }
                                        xMin = std::max(0.0f, xMin);
                                        yMin = std::max(0.0f, yMin);
                                        xMax = std::min((float)m_renderW, xMax);
                                        yMax = std::min((float)m_renderH, yMax);
                                        const double vw = (double)(xMax - xMin);
                                        const double vh = (double)(yMax - yMin);
                                        if (vw <= 0.0 || vh <= 0.0) continue;

                                        MTLViewport vp;
                                        vp.originX = xMin;
                                        vp.originY = yMin;
                                        vp.width = vw;
                                        vp.height = vh;
                                        vp.znear = 0.0;
                                        vp.zfar = 1.0;
                                        [menc setViewport:vp];
                                        float motion[2] = { mvx, mvy };
                                        [menc setFragmentBytes:motion
                                                        length:sizeof(motion)
                                                       atIndex:0];
                                        [menc drawPrimitives:MTLPrimitiveTypeTriangle
                                                 vertexStart:0
                                                 vertexCount:3];
                                    }
                                }
                                [menc endEncoding];
                            } else if (SceneRuntime::envFlag(
                                           "SCENE_SHADER_MOTION_TRACE", false)) {
                                static bool s_loggedObjectMotionFillSkipped = false;
                                if (!s_loggedObjectMotionFillSkipped) {
                                    s_loggedObjectMotionFillSkipped = true;
                                    sLog.out(
                                        "[MetalFX-TAA] object_motion_fill_skipped shaderMotionActive=",
                                        temporalShaderMotionActive ? 1 : 0,
                                        " objectMotionFillEnabled=",
                                        legacyObjectMotionFillEnabled ? 1 : 0,
                                        " objectProvider=",
                                        objectMotionProviderEnabled ? 1 : 0);
                                }
                            }
                        }
                    } else if (!temporalShaderMotionActive) {
                        // A gated/reset-only Temporal encode must never sample a
                        // stale motion texture from the previous allowed frame.
                        encodeClearColorTarget(
                            cmd, m_mfxTemporalMotion,
                            MTLClearColorMake(0.0, 0.0, 0.0, 0.0),
                            @"metalfx_temporal_motion_history_gated_clear");
                    }
                    s.reset = (!historyAllowed ||
                               m_mfxTemporalHistoryResetPending ||
                               m_temporalMotionPlan.requiresHistoryDiscard() ||
                               shaderMotionUnsupportedTemporalThisFrame) ? YES : NO;
                    m_mfxTemporalHistoryResetPending = false;
                    SceneRuntime::scheduleMotionVectorDump(cmd, m_mfxTemporalMotion,
                                                           "temporal_input_before_encode");
                    if (m_mfxTemporalReactiveMask) {
                        SceneRuntime::scheduleCoverageDump(cmd, m_mfxTemporalReactiveMask,
                                                           "temporal_reactive_before_encode");
                    }
                    [s encodeToCommandBuffer:cmd];
                    if (upscaleRoute.writeDirectlyToFrameInterpolationHistory) {
                        ++m_mfxDirectOutputUseCount;
                    } else {
                        ++m_mfxFallbackOutputUseCount;
                    }

                    if (!upscaleRoute.writeDirectlyToFrameInterpolationHistory) {
                        id<MTLTexture> upscaleTarget =
                            fiActive ? m_fiCurColor : drawable.texture;
                        id<MTLBlitCommandEncoder> b = [cmd blitCommandEncoder];
                        [b setLabel:upscaleRoute.copyIntermediateToFrameInterpolationHistory
                                        ? @"metalfx_temporal_to_fi_history_fallback_copy"
                                        : @"metalfx_temporal_present_copy"];
                        [b copyFromTexture:m_mfxOutput
                              sourceSlice:0
                              sourceLevel:0
                             sourceOrigin:MTLOriginMake(0, 0, 0)
                               sourceSize:MTLSizeMake((NSUInteger)m_w, (NSUInteger)m_h, 1)
                                toTexture:upscaleTarget
                         destinationSlice:0
                         destinationLevel:0
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
                        [b endEncoding];
                    }
                #endif
                } else if (spatialUpscaleActive) {
                    Metal::OptionalSignpostScope spSpatial(signpostProfile, "frame.spatial_encode");
                    id<MTLFXSpatialScaler> s = (id<MTLFXSpatialScaler>)m_mfxSpatialScaler;
                    const auto& upscaleRoute = frameUpscaleRoute;
                    if (SceneRuntime::envFlag("SCENE_METALFX_CHAIN_TRACE", false)) {
                        static int s_lastSpatialChainRoute = -1;
                        const int routeState =
                            (!fiActive
                                 ? 0
                                 : (upscaleRoute.writeDirectlyToFrameInterpolationHistory
                                        ? 1
                                        : 2)) |
                            (m_mfxOutput ? 4 : 0) |
                            (kForceMetalFXFallbackOutput ? 8 : 0);
                        if (routeState != s_lastSpatialChainRoute) {
                            s_lastSpatialChainRoute = routeState;
                            sLog.out("[MetalFX-Chain] scaler=spatial fiActive=",
                                     fiActive ? 1 : 0,
                                     " directHistory=",
                                     upscaleRoute.writeDirectlyToFrameInterpolationHistory ? 1 : 0,
                                     " fallbackCopy=",
                                     upscaleRoute.copyIntermediateToFrameInterpolationHistory ? 1 : 0,
                                     " fallbackRequired=",
                                     upscaleRoute.requiresFallbackOutput ? 1 : 0,
                                     " fallbackAllocated=", m_mfxOutput ? 1 : 0,
                                     " forcedFallback=",
                                     kForceMetalFXFallbackOutput ? 1 : 0,
                                     " historyUsage=",
                                     (unsigned long long)(m_fiCurColor ? m_fiCurColor.usage : 0),
                                     " outputUsage=",
                                     (unsigned long long)s.outputTextureUsage);
                        }
                    }
                    s.colorTexture = m_mfxInput;
                    s.outputTexture =
                        upscaleRoute.writeDirectlyToFrameInterpolationHistory
                            ? m_fiCurColor
                            : m_mfxOutput;
                    s.inputContentWidth = (NSUInteger)m_renderW;
                    s.inputContentHeight = (NSUInteger)m_renderH;
                    [s encodeToCommandBuffer:cmd];
                    if (upscaleRoute.writeDirectlyToFrameInterpolationHistory) {
                        ++m_mfxDirectOutputUseCount;
                    } else {
                        ++m_mfxFallbackOutputUseCount;
                    }

                    if (upscaleRoute.writeDirectlyToFrameInterpolationHistory) {
                        // m_fiCurColor is already the current history frame.
                    } else if (m_framebufferOnlyPresent && !fiActive) {
                        m_sceneRenderer->presentDisplayTexture(cmd, m_mfxOutput, drawable.texture);
                    } else {
                        // Established present path and fail-closed fallback if
                        // an FI history texture lacks a future scaler's output
                        // usage bits.
                        id<MTLTexture> upscaleTarget = fiActive ? m_fiCurColor : drawable.texture;
                        id<MTLBlitCommandEncoder> b = [cmd blitCommandEncoder];
                        [b setLabel:upscaleRoute.copyIntermediateToFrameInterpolationHistory
                                        ? @"metalfx_spatial_to_fi_history_fallback_copy"
                                        : @"metalfx_spatial_present_copy"];
                        [b copyFromTexture:m_mfxOutput
                              sourceSlice:0
                              sourceLevel:0
                             sourceOrigin:MTLOriginMake(0, 0, 0)
                               sourceSize:MTLSizeMake((NSUInteger)m_w, (NSUInteger)m_h, 1)
                                toTexture:upscaleTarget
                         destinationSlice:0
                         destinationLevel:0
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
                        [b endEncoding];
                    }
                }
            }
	        #endif

            // FI presentation is one real color ahead: after the seed color,
            // a real render produces B while the display receives midpoint
            // A/B. The following tick reuses B. This avoids the old
            // A, B, A/B time reversal while still rendering the scene once per
            // two display ticks.
            if (fiActive) {
                static const bool kFiDisableStream = []() {
                    const char* s = ::getenv("SCENE_FI_DISABLE_STREAM");
                    return s && s[0] == '1' && s[1] == '\0';
                }();
                const bool kFiStream = !kFiDisableStream;
                if (kFiStream && fiTick.encodesInterpolation()) {
                    Metal::OptionalSignpostScope spFiStreamReal(
                        signpostProfile, "frame.fi_stream_real");
                    bool fiMotionReady = true;
                    {
                        Metal::OptionalSignpostScope spFiMotion(
                            signpostProfile, "frame.motion.fi");
                        const bool reusesTemporalGuides =
                            m_fiUsesTemporalScaler &&
                            frameUsedTemporalMetalFX;
                        const bool exactStandaloneObjectGuides =
                            !reusesTemporalGuides &&
                            !temporalShaderMotionActive &&
                            objectMotionProviderEncodeReady;
                        if (!reusesTemporalGuides &&
                            !exactStandaloneObjectGuides) {
                            encodeClearColorTarget(
                                cmd,
                                m_fiDepth,
                                MTLClearColorMake(1.0, 0.0, 0.0, 0.0),
                                @"fi_depth_far_clear");
                        }
                        if (reusesTemporalGuides) {
                            // The combined descriptor consumes the exact same
                            // internal-resolution depth/motion pair that the
                            // Temporal scaler just used. Avoid rescaling that
                            // field to display resolution or drawing it twice.
                            fiMotionReady =
                                m_fiMotion == m_mfxTemporalMotion &&
                                m_fiDepth == m_mfxTemporalDepth;
                            if (fiMotionReady) {
                                ++m_fiTemporalGuideReuseCount;
                            }
                        } else if (temporalShaderMotionActive) {
                            // SceneRenderer already resolved Puppet triangles,
                            // shader-domain deformation, alpha holes and
                            // painter order into the Temporal input field. FI
                            // needs the same endpoints in display pixels, not a
                            // second CPU/optical-flow estimate.
                            const bool bridgeUsesBlit =
                                m_mfxTemporalMotion && m_fiMotion &&
                                m_mfxTemporalMotion.width == m_fiMotion.width &&
                                m_mfxTemporalMotion.height == m_fiMotion.height;
                            fiMotionReady = m_sceneRenderer &&
                                m_sceneRenderer->rescaleTemporalMotionToDisplay(
                                    cmd,
                                    m_mfxTemporalMotion,
                                    m_fiMotion,
                                    "temporal_motion_to_fi_display");
                            if (fiMotionReady) {
                                if (bridgeUsesBlit) {
                                    ++m_fiMotionBridgeBlitCount;
                                } else {
                                    ++m_fiMotionBridgeScaleCount;
                                }
                            } else {
                                ++m_fiMotionBridgeFailureCount;
                                m_fiMotionBridgeSuppressed = true;
                            }
                            if (SceneRuntime::envFlag(
                                    "SCENE_FI_MOTION_BRIDGE_TRACE", false)) {
                                const double scaleX =
                                    m_mfxTemporalMotion &&
                                            m_mfxTemporalMotion.width != 0
                                        ? static_cast<double>(m_fiMotion.width) /
                                              static_cast<double>(
                                                  m_mfxTemporalMotion.width)
                                        : 0.0;
                                const double scaleY =
                                    m_mfxTemporalMotion &&
                                            m_mfxTemporalMotion.height != 0
                                        ? static_cast<double>(m_fiMotion.height) /
                                              static_cast<double>(
                                                  m_mfxTemporalMotion.height)
                                        : 0.0;
                                sLog.out(
                                    "[FI-MotionBridge] source=",
                                    m_mfxTemporalMotion
                                        ? static_cast<int>(
                                              m_mfxTemporalMotion.width)
                                        : 0,
                                    "x",
                                    m_mfxTemporalMotion
                                        ? static_cast<int>(
                                              m_mfxTemporalMotion.height)
                                        : 0,
                                    " destination=",
                                    m_fiMotion
                                        ? static_cast<int>(m_fiMotion.width)
                                        : 0,
                                    "x",
                                    m_fiMotion
                                        ? static_cast<int>(m_fiMotion.height)
                                        : 0,
                                    " route=",
                                    bridgeUsesBlit ? "blit" : "scale",
                                    " vectorScale=", scaleX, ",", scaleY,
                                    " ready=", fiMotionReady ? 1 : 0,
                                    " suppressed=",
                                    m_fiMotionBridgeSuppressed ? 1 : 0);
                            }
                        } else if (objectMotionProviderEncodeReady) {
                            // Exact previous/current rendered quads cover local
                            // translation, scale, rotation, inherited transforms,
                            // and mouse parallax in one vector field. The same
                            // sparse frame already fed Temporal at internal extent.
                            encodeObjectMotionTexture(
                                cmd,
                                m_fiMotion,
                                m_fiDepth,
                                m_objectMotionPipeline,
                                m_objectMotionDepthPipeline,
                                m_temporalObjectMotionHistory.frame(),
                                m_sceneRenderer
                                    ->lastFrameObjectMotionCoverageSources(),
                                {},
                                @"fi_motion_object_quads");
                        } else {
                            // Legacy per-object parallax motion-vector pass.
                            // Each image object's motion in display pixels is
                            //   Δ = -(disp_cur - disp_prev) · m_w · amount · parallaxDepth
                            // We clear m_fiMotion to 0 then draw a solid-color
                            // quad per object at its display-pixel bounds with
                            // its own motion. Back-to-front order lets front
                            // objects overwrite back ones at overlapping pixels.
                            // Particles, puppets, and shader-domain pixel shifts
                            // (depthparallax, shake, waterflow) are NOT covered
                            // by this pass — they'll use FI's optical-flow
                            // fallback (MV=0).
                            const float dx =
                                m_temporalMotionPlan.parallaxDelta.x;
                            const float dy =
                                m_temporalMotionPlan.parallaxDelta.y;

                            MTLRenderPassDescriptor* mrpd =
                                [MTLRenderPassDescriptor new];
                            mrpd.colorAttachments[0].texture = m_fiMotion;
                            mrpd.colorAttachments[0].loadAction =
                                MTLLoadActionClear;
                            mrpd.colorAttachments[0].storeAction =
                                MTLStoreActionStore;
                            mrpd.colorAttachments[0].clearColor =
                                MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                            id<MTLRenderCommandEncoder> menc =
                                [cmd renderCommandEncoderWithDescriptor:mrpd];
                            [menc setLabel:@"fi_motion_per_object"];

                            if (m_fiMvPipeline && m_scene.parallax.enabled) {
                                [menc setRenderPipelineState:m_fiMvPipeline];
                                const float amount = m_scene.parallax.amount;
                                const float orthoW =
                                    std::max(1.0f, m_scene.orthoSize.x);
                                const float orthoH =
                                    std::max(1.0f, m_scene.orthoSize.y);
                                const float sx =
                                    (float)m_w / orthoW; // scene-px → display-px
                                const float sy = (float)m_h / orthoH;
                                // Walk objects in their scene order (roughly
                                // back-to-front).
                                for (const auto& obj : m_scene.objects) {
                                    if (obj.fullscreen) continue;
                                    // Need a finite quad extent; skip anything
                                    // with no authored size.
                                    if (obj.size.x <= 0.0f ||
                                        obj.size.y <= 0.0f) {
                                        continue;
                                    }
                                    // Motion in display pixels.
                                    const float mvx =
                                        -dx * (float)m_w * amount *
                                        obj.parallaxDepth.x;
                                    const float mvy =
                                        -dy * (float)m_h * amount *
                                        obj.parallaxDepth.y;
                                    // Object AABB in scene pixels (axis-aligned;
                                    // ignores rotation).
                                    const glm::vec3 o3 =
                                        SceneRuntime::vec3FromSetting(obj.origin)
                                            .value_or(glm::vec3(0.0f));
                                    const glm::vec3 s3 =
                                        SceneRuntime::vec3FromSetting(obj.scale)
                                            .value_or(glm::vec3(1.0f));
                                    const float hx =
                                        0.5f * obj.size.x * s3.x;
                                    const float hy =
                                        0.5f * obj.size.y * s3.y;
                                    const float cx = o3.x;
                                    const float cy = o3.y;
                                    // Convert scene-space AABB to display-pixel
                                    // viewport. Scene-y is bottom-up; display-y
                                    // is top-down.
                                    float xMin = (cx - hx) * sx;
                                    float xMax = (cx + hx) * sx;
                                    float yMin = (orthoH - (cy + hy)) * sy;
                                    float yMax = (orthoH - (cy - hy)) * sy;
                                    if (xMax < 0 || yMax < 0 ||
                                        xMin >= (float)m_w ||
                                        yMin >= (float)m_h) {
                                        continue;
                                    }
                                    xMin = std::max(0.0f, xMin);
                                    yMin = std::max(0.0f, yMin);
                                    xMax = std::min((float)m_w, xMax);
                                    yMax = std::min((float)m_h, yMax);
                                    const double vw = (double)(xMax - xMin);
                                    const double vh = (double)(yMax - yMin);
                                    if (vw <= 0.0 || vh <= 0.0) continue;
                                    MTLViewport vp;
                                    vp.originX = xMin;
                                    vp.originY = yMin;
                                    vp.width = vw;
                                    vp.height = vh;
                                    vp.znear = 0.0;
                                    vp.zfar = 1.0;
                                    [menc setViewport:vp];
                                    float motion[2] = { mvx, mvy };
                                    [menc setFragmentBytes:motion
                                                    length:sizeof(motion)
                                                   atIndex:0];
                                    [menc drawPrimitives:MTLPrimitiveTypeTriangle
                                             vertexStart:0
                                             vertexCount:3];
                                }
                            }
                            [menc endEncoding];
                        }
                    }

                    if (m_transientSplitPlan.historyParticleSystems != 0 &&
                        !particleMotionFrameRepresentable) {
                        fiMotionReady = false;
                    }

                    if (!fiMotionReady) {
                        // Do not let FI sample a stale display-domain field.
                        // Keep the rendered current color as the new seed; the
                        // pre-render capability gate will remain closed until
                        // a later real frame proves the bridge again.
                        m_fiHistoryResetPending = true;
                        fiTick.reseedWithRenderedCurrent();
                        m_lastPuppetMotionObservation.observationComplete = false;
                    }

                    // MetalFX FI needs two non-reset priming passes after a
                    // hard reset. The synthetic harness established that a
                    // reset pass plus two ordinary passes produces the first
                    // valid midpoint. Steady state needs exactly one encode
                    // per real-color pair.
                    if (fiMotionReady) {
                        const int fiEncodePasses =
                            m_fiHistoryResetPending ? 3 : 1;
                        for (int pass = 0; pass < fiEncodePasses; ++pass) {
                            encodeFrameInterpolation(cmd);
                        }
                    }
                }

                id<MTLTexture> presentTexture = m_fiCurColor;
                NSString* presentLabel = @"fi_warmup_current_blit";
                if (fiTick.presentsInterpolation()) {
                    if (kFiStream) {
                        presentTexture = m_fiOutput;
                        presentLabel = @"fi_midpoint_stream_blit";
                    } else {
                        // Chronological no-stream fallback: duplicate the
                        // previous color in the midpoint slot, then replay the
                        // current color on the next display tick (A,A,B,B).
                        presentTexture = m_fiPrevColor;
                        presentLabel = @"fi_midpoint_shortcut_previous_blit";
                        m_fiHistoryResetPending = false;
                    }
                }

                Metal::OptionalSignpostScope spFiPresent(
                    signpostProfile, "frame.fi_present_blit");
                id<MTLBlitCommandEncoder> b = [cmd blitCommandEncoder];
                [b setLabel:presentLabel];
                [b copyFromTexture:presentTexture
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(
                           (NSUInteger)m_w, (NSUInteger)m_h, 1)
                        toTexture:drawable.texture
                 destinationSlice:0
                 destinationLevel:0
                destinationOrigin:MTLOriginMake(0, 0, 0)];
                [b endEncoding];
            }

            // The scaler output encoded above becomes reusable only after one
            // complete zero-motion Halton cycle. Autonomous scene sources were
            // classified before the frame; exact object vectors prove that a
            // parallax scene has actually settled rather than merely receiving
            // no new host pointer event.
            if (staticShortcutRequested) {
                id<MTLTexture> retainedOutputAfterRender =
                    fiActive ? m_fiCurColor : m_mfxOutput;
                const bool retainedOutputAfterRenderReady =
                    retainedOutputAfterRender != nil &&
                    retainedOutputAfterRender.width == (NSUInteger)m_w &&
                    retainedOutputAfterRender.height == (NSUInteger)m_h &&
                    retainedOutputAfterRender.pixelFormat == m_layer.pixelFormat;
                const TemporalStaticShortcutBlockerMask observationBlockers =
                    staticShortcutBlockers(
                        frameUsedTemporalMetalFX,
                        retainedOutputAfterRenderReady);
                const bool staticMotionEvidenceReady =
                    observationBlockers == 0u &&
                    (!staticShortcutRequiresExactObjectMotion ||
                     objectMotionProviderEncodeReady);
                const double staticMaxMotionPixels =
                    observationBlockers == 0u &&
                            staticShortcutRequiresExactObjectMotion &&
                            objectMotionProviderEncodeReady
                        ? temporalObjectMotionMaxMagnitudePixels(
                              m_temporalObjectMotionHistory.frame(),
                              static_cast<float>(m_renderW),
                              static_cast<float>(m_renderH))
                        : 0.0;
                const std::uint32_t previousStaticPhaseMask =
                    m_temporalStaticShortcut.phaseMask();
                const TemporalStaticShortcutObservationResult staticObservation =
                    m_temporalStaticShortcut.observeRealFrame({
                        .blockerMask = observationBlockers,
                        .historyReady =
                            frameUsedTemporalMetalFX && temporalJitterActive &&
                            m_temporalMotionPlan.hasPreviousRealFrame &&
                            m_temporalMotionPlan.invalidationReasons ==
                                TemporalHistoryInvalidationReason::None &&
                            m_temporalMotionPlan.effectiveValidity() ==
                                TemporalMotionValidity::Valid,
                        .motionEvidenceReady = staticMotionEvidenceReady,
                        .maxMotionPixels = staticMaxMotionPixels,
                        .motionEpsilonPixels =
                            temporalStaticShortcutMotionEpsilonPixels(),
                        .jitterPhase = temporalJitterSample.phase,
                        .historyEpoch = m_temporalMotionPlan.historyEpoch,
                        .externalRevision =
                            m_temporalStaticShortcutExternalRevision.load(
                                std::memory_order_relaxed),
                        .retainedRoute = fiActive
                            ? TemporalStaticRetainedRoute::
                                  FrameInterpolationCurrent
                            : TemporalStaticRetainedRoute::TemporalOutput,
                    });
                if (staticSceneClassificationScannedThisTick &&
                    m_temporalStaticShortcutExternalRevision.load(
                        std::memory_order_relaxed) ==
                        staticSceneClassificationRevision) {
                    // Texture metadata is synchronously resolved by the real
                    // scene render above. SceneRuntime's source graph is fixed
                    // for this renderer lifetime (scripts that can add dynamic
                    // content are themselves a blocker), so retained and mouse
                    // ticks never need to rescan every object/pass/texture.
                    m_temporalStaticSceneClassificationStable.store(
                        true, std::memory_order_relaxed);
                }
                m_temporalStaticShortcutNeedsFrame.store(
                    staticObservation.wantsMoreFrames,
                    std::memory_order_relaxed);
                if (staticShortcutTrace &&
                    staticObservation.reasonMask !=
                        m_temporalStaticShortcutLastTraceMask) {
                    m_temporalStaticShortcutLastTraceMask =
                        staticObservation.reasonMask;
                    sLog.out("[TemporalStaticShortcut] status reason=",
                             temporalStaticShortcutBlockerName(
                                 staticObservation.reasonMask),
                             " mask=0x", std::hex,
                             staticObservation.reasonMask, std::dec,
                             " wantsMore=",
                             staticObservation.wantsMoreFrames ? 1 : 0,
                             " phaseMask=0x", std::hex,
                             staticObservation.phaseMask, std::dec);
                }
                if (staticObservation.entered) {
                    ++m_temporalStaticShortcutEntryCount;
                    if (staticShortcutTrace) {
                        sLog.out("[TemporalStaticShortcut] enter epoch=",
                                 m_temporalMotionPlan.historyEpoch,
                                 " phaseMask=0x", std::hex,
                                 staticObservation.phaseMask, std::dec,
                                 " maxMotionPx=", staticMaxMotionPixels,
                                 " epsilonPx=",
                                 temporalStaticShortcutMotionEpsilonPixels(),
                                 " route=",
                                 fiActive ? "temporal-fi" : "temporal",
                                 " entries=",
                                 m_temporalStaticShortcutEntryCount);
                    }
                } else if (staticShortcutTrace &&
                           staticObservation.reasonMask == 0u &&
                           staticObservation.phaseMask != previousStaticPhaseMask) {
                    sLog.out("[TemporalStaticShortcut] converge phase=",
                             temporalJitterSample.phase,
                             " phaseMask=0x", std::hex,
                             staticObservation.phaseMask, std::dec,
                             " maxMotionPx=", staticMaxMotionPixels);
                } else if (staticShortcutTrace &&
                           previousStaticPhaseMask != 0u &&
                           staticObservation.phaseMask == 0u) {
                    sLog.out("[TemporalStaticShortcut] convergence-reset reason=",
                             temporalStaticShortcutBlockerName(
                                 staticObservation.reasonMask),
                             " maxMotionPx=", staticMaxMotionPixels);
                }
            } else {
                m_temporalStaticShortcutNeedsFrame.store(
                    false, std::memory_order_relaxed);
            }
        } else {
            // FI replay publishes its retained current real color. The static
            // Temporal shortcut uses the same display-only branch after all
            // jitter phases have converged, but can source either the current FI
            // history texture or the retained non-FI Temporal output.
            Metal::OptionalSignpostScope spReplayFrame(
                signpostProfile,
                staticRetainedFrame
                    ? "frame.temporal_static_replay"
                    : "frame.fi_replay");
            id<MTLTexture> retainedTexture = staticRetainedFrame
                ? staticRetainedTexture
                : m_fiCurColor;
            id<MTLBlitCommandEncoder> b = [cmd blitCommandEncoder];
            [b setLabel:staticRetainedFrame
                    ? @"temporal_static_retained_blit"
                    : @"fi_replay_current_blit"];
            [b copyFromTexture:retainedTexture
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(
                       (NSUInteger)m_w, (NSUInteger)m_h, 1)
                    toTexture:drawable.texture
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
            [b endEncoding];
            if (staticRetainedFrame && m_sceneRenderer) {
                m_sceneRenderer->noteRetainedOutputPresentation(timeSeconds);
            }
        }

        // P5c: re-render the compatible topmost particle suffix into the final
        // display texture after Temporal upscale and FI presentation. Any
        // interleaved/unsafe prefix remains in the base pass and therefore
        // continues to fail closed in the motion/history ledger.
        // This executes on every display tick, so pointer-locked trails and
        // particle simulation advance once per presented frame while object,
        // script, Puppet and temporal histories remain real-frame-only.
        if (m_transientSplitPlan.hasLateOverlay()) {
            const float overlayDtSeconds = static_cast<float>(
                realFrameDt * std::max(0.0, scaleForElapsedInterval));
            const bool overlayRendered =
                m_sceneRenderer &&
                m_sceneRenderer->renderLateParticleOverlay(
                    m_scene,
                    m_assets,
                    cmd,
                    drawable.texture,
                    timeSeconds,
                    overlayDtSeconds,
                    m_options.outputScalingMode,
                    m_transientSplitPlan.lateOverlayParticleIds,
                    SceneRuntime::RenderResolutionContext{
                        .displayExtent = {m_w, m_h},
                        .internalExtent = {m_w, m_h},
                        .upscalePath = SceneRuntime::UpscalePath::Native,
                        .epoch = m_renderResolutionEpoch,
                    });
            if (overlayRendered) {
                ++m_lateParticleOverlayDrawCount;
                if (m_lateParticleOverlayDrawCount == 1 &&
                    SceneRuntime::envFlag(
                        "SCENE_TEMPORAL_TRANSIENT_SPLIT_TRACE", false)) {
                    sLog.out("[TemporalTransientSplit] first overlay encoded",
                             " display=", m_w, "x", m_h,
                             " dt=", overlayDtSeconds,
                             " particleSystems=",
                             m_transientSplitPlan.lateOverlayParticleSystems,
                             " historyParticles=",
                             m_transientSplitPlan.historyParticleSystems);
                }
            } else {
                ++m_lateParticleOverlayFailureCount;
                if (SceneRuntime::envFlag(
                        "SCENE_TEMPORAL_TRANSIENT_SPLIT_TRACE", false)) {
                    sLog.out("[TemporalTransientSplit] overlay failure count=",
                             m_lateParticleOverlayFailureCount,
                             " display=", m_w, "x", m_h);
                }
            }
        }

        if (!staticRetainedFrame) {
            m_fiSchedule.completeTick(fiTick);
        }
        const bool synthesizedDisplayFrame =
            fiTick.presentsInterpolation();

        if (fiActive) {
            if (staticRetainedFrame) {
                // Counted separately by m_temporalStaticShortcutReplayCount.
            } else if (synthesizedDisplayFrame) {
                m_fiInterpFrameCount++;
            } else {
                m_fiRealFrameCount++;
            }

            // SCENE_FI_HUD=1 — once-per-second log of real/interp
            // counts so users can verify FI is actually alternating
            // in the expected 1:1 ratio after warm-up.  The ratio
            // should converge to ~50/50 real/interp if maxFps divides
            // the display rate evenly.  A strong imbalance means FI
            // is being bypassed on many ticks (e.g. scene went fully
            // static, or history was force-reset repeatedly).
            static const bool kFiHud = []() {
                const char* s = ::getenv("SCENE_FI_HUD");
                return s && s[0] == '1' && s[1] == '\0';
            }();
            if (kFiHud) {
                if (m_fiHudLastLogTime < 0.0) m_fiHudLastLogTime = now;
                if (now - m_fiHudLastLogTime >= 1.0) {
                    const uint32_t total = m_fiRealFrameCount + m_fiInterpFrameCount;
                    sLog.out("[FI-HUD] real=", m_fiRealFrameCount, " interp=", m_fiInterpFrameCount,
                             " total=", total, " fps",
                             " (historyValid=", m_fiSchedule.historyValid() ? 1 : 0,
                             " motionBridge{blit=", m_fiMotionBridgeBlitCount,
                             " scale=", m_fiMotionBridgeScaleCount,
                             " temporalReuse=", m_fiTemporalGuideReuseCount,
                             " failure=", m_fiMotionBridgeFailureCount,
                             " suppressed=",
                                 m_fiMotionBridgeSuppressed ? 1 : 0,
                             "} lateOverlay{draw=",
                                 m_lateParticleOverlayDrawCount,
                             " failure=",
                                 m_lateParticleOverlayFailureCount,
                             "} staticReplay=",
                                 m_temporalStaticShortcutReplayCount,
                             "})");
                    m_fiRealFrameCount = 0;
                    m_fiInterpFrameCount = 0;
                    m_fiHudLastLogTime = now;
                }
            }
        }

        // R10 samples the renderer-owned full framebuffer, not the drawable.
        // This remains legal when CAMetalLayer is framebufferOnly and keeps the
        // CPU readback fixed at 32x32x16 bytes rather than copying a full frame.
        // FI/Temporal/dynamic-resolution paths remain ineligible to control
        // pacing, but an explicit JND shadow request may observe their real
        // frames and available motion/reactive guidance without changing FPS.
        const bool contentQuietShadowActive =
            m_contentQuiet && m_contentQuiet->requested &&
            m_contentQuiet->jndShadow && m_contentQuiet->pipeline;
        if (!retainedCurrentFrame &&
            (contentAwareQuietActive() || contentQuietShadowActive)) {
            encodeContentAwareQuietSummary(
                cmd, m_rts->fullFramebuffer(), now - m_startTime,
                contentQuietMotionReliable);
        }

        // Full-frame proof is a diagnostic, never a release-path default. At
        // 4K the old unconditional path retained a ~31.6 MiB Shared buffer,
        // copied the whole frame GPU->CPU every second, then scanned every
        // pixel for a hash. SCENE_PROOF_FRAME=1 restores that exact capability;
        // mask proof/dump requests also opt in because they share this blit.
        static const bool kFrameProof = SceneRuntime::envFlag("SCENE_PROOF_FRAME", false);
        static const bool kMaskProof = SceneRuntime::envFlag("SCENE_PROOF_MASKS", false);
        static const bool kDumpMasks = SceneRuntime::envFlag("SCENE_DUMP_MASKS", false);
        const bool proofRequested = kFrameProof || kMaskProof || kDumpMasks;
        if (!proofRequested && (m_readback || !m_maskReadbacks.empty())) {
            m_readback = nil;
            m_readbackBytesPerRow = 0;
            m_readbackSizeBytes = 0;
            m_readbackW = 0;
            m_readbackH = 0;
            m_maskReadbacks.clear();
        }
        const bool proofSuppressed = now < m_proofSuppressedUntil;
        const bool doProof = proofRequested && !proofSuppressed &&
            ((m_lastProofTime < 0.0) || (now - m_lastProofTime >= 1.0));
        if (doProof) {
            m_lastProofTime = now;

            const bool doMaskProof = kMaskProof;
            const bool doDumpMasks = kDumpMasks;
            const char* dumpDirEnv = ::getenv("SCENE_DUMP_MASKS_DIR");
            const std::string dumpDir = dumpDirEnv ? std::string(dumpDirEnv) : std::string("/tmp/scene_masks");

            id<MTLTexture> full = m_rts->fullFramebuffer();
            const int w = (int)full.width;
            const int h = (int)full.height;
            const size_t rowBytes = (size_t)w * 4;
            const size_t rowBytesAligned = ((rowBytes + 255) / 256) * 256;
            const size_t sizeBytes = rowBytesAligned * (size_t)h;

            if (!m_readback || m_readbackSizeBytes != sizeBytes || m_readbackW != w || m_readbackH != h) {
                m_readback = [m_device newBufferWithLength:sizeBytes options:MTLResourceStorageModeShared];
                m_readbackBytesPerRow = rowBytesAligned;
                m_readbackSizeBytes = sizeBytes;
                m_readbackW = w;
                m_readbackH = h;
                sLog.out("[INFO] proof readback buffer resized: ", w, "x", h, " bytesPerRowAligned=", (uint64_t)rowBytesAligned);
            }

                        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                        [blit copyFromTexture:full
                                            sourceSlice:0
                                            sourceLevel:0
                                         sourceOrigin:MTLOriginMake(0, 0, 0)
                                             sourceSize:MTLSizeMake(w, h, 1)
                                                 toBuffer:m_readback
                                destinationOffset:0
                     destinationBytesPerRow:m_readbackBytesPerRow
                 destinationBytesPerImage:m_readbackBytesPerRow * (size_t)h];

            const float tForLog = timeSeconds;
            const size_t bpr = m_readbackBytesPerRow;
            __block id<MTLBuffer> buf = m_readback;
            [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
                const uint8_t* bytes = (const uint8_t*)buf.contents;
                if (!bytes) return;

                // hash 取全帧（逐行跳过 padding）
                uint64_t h64 = 1469598103934665603ull;
                for (int y = 0; y < h; y++) {
                    h64 = fnv1a64_update(h64, bytes + (size_t)y * bpr, rowBytes);
                }

                auto sampleBGRA = [&](int sx, int sy) {
                    sx = std::max(0, std::min(w - 1, sx));
                    sy = std::max(0, std::min(h - 1, sy));
                    const uint8_t* p = bytes + (size_t)sy * bpr + (size_t)sx * 4;
                    uint32_t bgra = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
                    return bgra;
                };

                const uint32_t c0 = sampleBGRA(w / 2, h / 2);
                const uint32_t c1 = sampleBGRA(w / 4, h / 4);
                const uint32_t c2 = sampleBGRA((w * 3) / 4, (h * 3) / 4);

                const uint32_t c3 = sampleBGRA(0, 0);
                const uint32_t c4 = sampleBGRA(w - 1, 0);
                const uint32_t c5 = sampleBGRA(0, h - 1);
                const uint32_t c6 = sampleBGRA(w - 1, h - 1);

                const uint32_t samples[] = {c0, c1, c2, c3, c4, c5, c6};
                int nonZero = 0;
                int unique = 0;
                for (size_t i = 0; i < sizeof(samples) / sizeof(samples[0]); i++) {
                    if (samples[i] != 0) nonZero++;
                    bool seen = false;
                    for (size_t j = 0; j < i; j++) {
                        if (samples[j] == samples[i]) { seen = true; break; }
                    }
                    if (!seen) unique++;
                }

                sLog.out("[INFO] proof t=", tForLog,
                         " fullHash=0x", std::hex, h64, std::dec,
                         " samplesNonZero=", nonZero, "/", (int)(sizeof(samples) / sizeof(samples[0])),
                         " samplesUnique=", unique,
                         " px(center)=0x", std::hex, c0,
                         " px(q1)=0x", c1,
                         " px(q3)=0x", c2,
                         " px(tl)=0x", c3,
                         " px(tr)=0x", c4,
                         " px(bl)=0x", c5,
                         " px(br)=0x", c6,
                         std::dec);
            }];

            if (doMaskProof || doDumpMasks) {
                auto names = m_scene.rts.allNames();
                std::vector<std::string> maskNames;
                maskNames.reserve(names.size());
                for (const auto& n : names) {
                    if (n.rfind("masks/", 0) == 0) maskNames.push_back(n);
                }
                std::sort(maskNames.begin(), maskNames.end());

                // 只对少量 masks 做 readback，避免输出/开销过大。
                const size_t kMaxMasks = 8;
                if (maskNames.size() > kMaxMasks) maskNames.resize(kMaxMasks);

                for (const auto& maskName : maskNames) {
                    id<MTLTexture> maskTex = m_rts->getTexture(maskName);
                    if (!maskTex) continue;

                    auto it = m_maskReadbacks.find(maskName);
                    if (it == m_maskReadbacks.end() || !it->second || m_readbackSizeBytes == 0) {
                        id<MTLBuffer> mb = [m_device newBufferWithLength:m_readbackSizeBytes options:MTLResourceStorageModeShared];
                        m_maskReadbacks[maskName] = mb;
                        it = m_maskReadbacks.find(maskName);
                    }

                    id<MTLBuffer> mbuf = it->second;
                    [blit copyFromTexture:maskTex
                              sourceSlice:0
                              sourceLevel:0
                             sourceOrigin:MTLOriginMake(0, 0, 0)
                               sourceSize:MTLSizeMake(w, h, 1)
                                 toBuffer:mbuf
                        destinationOffset:0
                   destinationBytesPerRow:m_readbackBytesPerRow
                 destinationBytesPerImage:m_readbackBytesPerRow * (size_t)h];

                    const float tForLogMask = timeSeconds;
                    const size_t bprMask = m_readbackBytesPerRow;
                    __block id<MTLBuffer> bufMask = mbuf;
                    const std::string maskNameCopy = maskName;
                    const bool doDumpThisFrame = doDumpMasks && !m_dumpedMasksOnce;
                    const std::string dumpDirCopy = dumpDir;
                    [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
                        const uint8_t* bytes = (const uint8_t*)bufMask.contents;
                        if (!bytes) return;

                        uint64_t h64 = 1469598103934665603ull;
                        for (int y = 0; y < h; y++) {
                            h64 = fnv1a64_update(h64, bytes + (size_t)y * bprMask, rowBytes);
                        }

                        auto sampleBGRA = [&](int sx, int sy) {
                            sx = std::max(0, std::min(w - 1, sx));
                            sy = std::max(0, std::min(h - 1, sy));
                            const uint8_t* p = bytes + (size_t)sy * bprMask + (size_t)sx * 4;
                            uint32_t bgra = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
                            return bgra;
                        };

                        const uint32_t c0 = sampleBGRA(w / 2, h / 2);
                        const uint32_t c1 = sampleBGRA(w / 4, h / 4);
                        const uint32_t c2 = sampleBGRA((w * 3) / 4, (h * 3) / 4);

                        // 统计：对整张图做稀疏采样，估计亮度覆盖率/均值/最亮最暗。
                        const int step = std::max(1, std::min(w, h) / 256);
                        uint64_t sum = 0;
                        uint64_t cnt = 0;
                        uint32_t minv = 255;
                        uint32_t maxv = 0;
                        uint64_t covered = 0;
                        const uint32_t thr = 16;
                        for (int sy = 0; sy < h; sy += step) {
                            const uint8_t* row = bytes + (size_t)sy * bprMask;
                            for (int sx = 0; sx < w; sx += step) {
                                const uint8_t v = row[(size_t)sx * 4 + 2]; // R channel (mask stores m in rgb)
                                sum += v;
                                cnt++;
                                if (v < minv) minv = v;
                                if (v > maxv) maxv = v;
                                if (v > thr) covered++;
                            }
                        }
                        const double mean = (cnt > 0) ? ((double)sum / (double)cnt) : 0.0;
                        const double cov = (cnt > 0) ? ((double)covered / (double)cnt) : 0.0;

                        if (doMaskProof) {
                            sLog.out("[INFO] proof t=", tForLogMask,
                                     " mask=", maskNameCopy,
                                     " hash=0x", std::hex, h64, std::dec,
                                     " mean=", mean,
                                     " cov=", cov,
                                     " min=", (uint64_t)minv,
                                     " max=", (uint64_t)maxv,
                                     " px(center)=0x", std::hex, c0,
                                     " px(q1)=0x", c1,
                                     " px(q3)=0x", c2,
                                     std::dec);
                        }

                        if (doDumpThisFrame) {
                            std::error_code ec;
                            std::filesystem::create_directories(dumpDirCopy, ec);
                            const std::string base = sanitizeFilenameComponent(maskNameCopy);
                            const int tInt = (int)std::lround(tForLogMask * 1000.0f);
                            const std::string outPath = dumpDirCopy + "/" + base + "_t" + std::to_string(tInt) + ".png";
                            const bool ok = writeBGRA8PNG(outPath, w, h, bprMask, bytes);
                            sLog.out("[INFO] dump mask png=", outPath,
                                     " ok=", ok ? "1" : "0",
                                     " mean=", mean,
                                     " cov=", cov,
                                     " min=", (uint64_t)minv,
                                     " max=", (uint64_t)maxv);
                        }
                    }];
                }

                if (doDumpMasks && !m_dumpedMasksOnce) {
                    m_dumpedMasksOnce = true;
                }
            }

            [blit endEncoding];
        }

        // 稳定性统计：每 10 秒输出一次资源计数（纹理池/PSO cache/纹理 cache）
        const bool doStats = (m_lastStatsTime < 0.0) || (now - m_lastStatsTime >= 10.0);
        if (doStats) {
            m_lastStatsTime = now;
            sLog.out("[INFO] stats t=", timeSeconds,
                     " rts.textures=", (uint64_t)m_rts->textureCount(),
                     " pso.count=", (uint64_t)m_pso->pipelineCount(),
                     " textures.cache=", (uint64_t)m_textures->cacheSize());
            if (SceneRuntime::envFlag(
                    "SCENE_METALFX_FALLBACK_TRACE", false)) {
                const std::uint64_t fallbackBytes =
                    static_cast<std::uint64_t>(
                        estimateTextureBytes(m_mfxOutput));
                const std::uint64_t routeUses =
                    m_mfxDirectOutputUseCount +
                    m_mfxFallbackOutputUseCount;
                const double fallbackHitRate = routeUses > 0
                    ? static_cast<double>(m_mfxFallbackOutputUseCount) /
                          static_cast<double>(routeUses)
                    : 0.0;
                const double averageAllocationMs =
                    m_mfxFallbackOutputAllocationCount > 0
                        ? m_mfxFallbackOutputAllocationTotalMs /
                              static_cast<double>(
                                  m_mfxFallbackOutputAllocationCount)
                        : 0.0;
                sLog.out(
                    "[MetalFX-Fallback] stats outputAllocated=",
                    m_mfxOutput ? 1 : 0,
                    " bytes=", fallbackBytes,
                    " routeUses=", routeUses,
                    " directUses=", m_mfxDirectOutputUseCount,
                    " fallbackUses=", m_mfxFallbackOutputUseCount,
                    " fallbackHitRate=", fallbackHitRate,
                    " allocations=", m_mfxFallbackOutputAllocationCount,
                    " failures=",
                    m_mfxFallbackOutputAllocationFailureCount,
                    " suppressed=",
                    m_mfxFallbackOutputAllocationSuppressed ? 1 : 0,
                    " allocationMs{avg=", averageAllocationMs,
                    " max=", m_mfxFallbackOutputAllocationMaxMs,
                    "}");

                const std::uint64_t upscaleInputBytes =
                    estimateTextureBytes(m_mfxInput);
                const std::uint64_t temporalDepthBytes =
                    estimateTextureBytes(m_mfxTemporalDepth);
                const std::uint64_t temporalMotionBytes =
                    estimateTextureBytes(m_mfxTemporalMotion);
                const std::uint64_t temporalReactiveBytes =
                    estimateTextureBytes(m_mfxTemporalReactiveMask);
                const std::uint64_t fiColorHistoryBytes =
                    estimateTextureBytes(m_fiPrevColor) +
                    estimateTextureBytes(m_fiCurColor);
                // In combined Temporal+FI mode these are aliases of the
                // Temporal guides above, not additional allocations.
                const std::uint64_t fiDepthBytes =
                    m_fiDepth == m_mfxTemporalDepth
                        ? 0
                        : estimateTextureBytes(m_fiDepth);
                const std::uint64_t fiMotionBytes =
                    m_fiMotion == m_mfxTemporalMotion
                        ? 0
                        : estimateTextureBytes(m_fiMotion);
                const std::uint64_t fiOutputBytes =
                    estimateTextureBytes(m_fiOutput);
                const SceneRuntime::ShaderMotionTextureMemoryStats
                    rendererMotionStats = m_sceneRenderer
                        ? m_sceneRenderer->shaderMotionTextureMemoryStats()
                        : SceneRuntime::ShaderMotionTextureMemoryStats{};
                const std::uint64_t metalfxFiBytes =
                    upscaleInputBytes + temporalDepthBytes +
                    temporalMotionBytes + temporalReactiveBytes +
                    fiColorHistoryBytes + fiDepthBytes + fiMotionBytes +
                    fiOutputBytes + fallbackBytes +
                    rendererMotionStats.logicalBytes;
                sLog.out(
                    "[MetalFX-Memory] bytes{upscaleInput=",
                    upscaleInputBytes,
                    " temporalDepth=", temporalDepthBytes,
                    " temporalMotion=", temporalMotionBytes,
                    " temporalReactive=", temporalReactiveBytes,
                    " fiColorHistory=", fiColorHistoryBytes,
                    " fiDepth=", fiDepthBytes,
                    " fiMotion=", fiMotionBytes,
                    " fiOutput=", fiOutputBytes,
                    " fallback=", fallbackBytes,
                    " rendererMotionLocal=",
                    rendererMotionStats.logicalBytes,
                    " rendererMotionLocalAllocated=",
                    rendererMotionStats.allocatedBytes,
                    " rendererMotionLocalCount=",
                    rendererMotionStats.uniqueTextureCount,
                    " total=", metalfxFiBytes,
                    "}");
            }
        }

        static const bool kTextureStats = textureStatsEnabled();
        if (kTextureStats) {
            const double interval = textureStatsIntervalSeconds();
            const bool due = (m_textureStatsLastLogTime < 0.0) ||
                             (interval <= 0.0) ||
                             (now - m_textureStatsLastLogTime >= interval);
            if (due) {
                m_textureStatsLastLogTime = now;
                TextureMemoryStats textureStats = m_textures->memoryStats();
                TextureMemoryStats rtStats = m_rts->memoryStats();
                TextureMemoryStats totalStats = textureStats;
                totalStats.renderTargetCount += rtStats.renderTargetCount;
                totalStats.resolveTextureCount += rtStats.resolveTextureCount;
                totalStats.totalTextureCount += rtStats.totalTextureCount;
                totalStats.totalEstimatedBytes += rtStats.totalEstimatedBytes;
                for (const auto& [format, count] : rtStats.countByPixelFormat) {
                    totalStats.countByPixelFormat[format] += count;
                }
                for (const auto& [format, bytes] : rtStats.bytesByPixelFormat) {
                    totalStats.bytesByPixelFormat[format] += bytes;
                }
                totalStats.records.insert(totalStats.records.end(), rtStats.records.begin(), rtStats.records.end());

                const ProcessMemoryStats processMemory = currentProcessMemoryStats();

                sLog.out("[TextureStats] t=", timeSeconds,
                         " textures{", textureStatsSummary(textureStats), "}",
                         " rts{", textureStatsSummary(rtStats), "}",
                         " total{", textureStatsSummary(totalStats), "}",
                         " process{footprintMiB=",
                         processMemory.valid ? bytesToMiB(processMemory.physicalFootprintBytes) : -1.0,
                         " residentMiB=",
                         processMemory.valid ? bytesToMiB(processMemory.residentBytes) : -1.0,
                         "}");
                sLog.out("[TextureStats] textureFormats ", textureFormatBreakdown(textureStats));
                sLog.out("[TextureStats] rtFormats ", textureFormatBreakdown(rtStats));
                sLog.out("[TextureStats] totalFormats ", textureFormatBreakdown(totalStats));
                sLog.out("[TextureStats] topTextures ", textureTopRecords(textureStats));
                sLog.out("[TextureStats] topRTs ", textureTopRecords(rtStats));
                sLog.out("[TextureStats] topTotal ", textureTopRecords(totalStats));
                sLog.out("[TextureStats] videoResources ",
                         videoResourceSummary(textureStats));
            }
        }

        // Default-off final-present capture. This is intentionally later than
        // the real/FI output blit and reads the drawable itself, so exported
        // files prove what the presentation chain produced rather than merely
        // sampling the pre-upscale scene framebuffer. A short, bounded range
        // avoids retaining any steady-state full-resolution resource.
        static const std::string kPresentDumpDir = []() {
            const char* s = ::getenv("SCENE_PRESENT_DUMP_DIR");
            return s ? std::string(s) : std::string();
        }();
        static const std::uint64_t kPresentDumpStart = []() {
            const char* s = ::getenv("SCENE_PRESENT_DUMP_START");
            if (!s || !s[0]) return std::uint64_t{0};
            char* end = nullptr;
            const unsigned long long value = std::strtoull(s, &end, 10);
            return end && *end == '\0'
                ? static_cast<std::uint64_t>(value)
                : std::uint64_t{0};
        }();
        static const std::uint32_t kPresentDumpCount = []() {
            if (kPresentDumpDir.empty()) return std::uint32_t{0};
            const char* s = ::getenv("SCENE_PRESENT_DUMP_COUNT");
            const long value = (s && s[0]) ? std::strtol(s, nullptr, 10) : 4;
            return static_cast<std::uint32_t>(std::clamp(value, 1L, 120L));
        }();
        static const bool kPresentDumpGuides = SceneRuntime::envFlag(
            "SCENE_PRESENT_DUMP_GUIDES", false);
        const std::uint64_t presentFrameIndex = m_presentFrameIndex++;
        if (m_presentDumpCaptured < kPresentDumpCount &&
            presentFrameIndex >= kPresentDumpStart) {
            const int dumpW = static_cast<int>(drawable.texture.width);
            const int dumpH = static_cast<int>(drawable.texture.height);
            const size_t dumpRowBytes = static_cast<size_t>(dumpW) * 4;
            const size_t dumpBytesPerRow =
                ((dumpRowBytes + 255) / 256) * 256;
            const size_t dumpSize =
                dumpBytesPerRow * static_cast<size_t>(dumpH);
            id<MTLBuffer> presentDumpBuffer =
                [m_device newBufferWithLength:dumpSize
                                      options:MTLResourceStorageModeShared];
            if (presentDumpBuffer) {
                std::error_code ec;
                std::filesystem::create_directories(kPresentDumpDir, ec);
                const char* frameKind = staticRetainedFrame
                    ? "static"
                    : (synthesizedDisplayFrame
                           ? "interp"
                           : (retainedCurrentFrame ? "replay" : "real"));
                char stemBuffer[96];
                std::snprintf(stemBuffer,
                              sizeof(stemBuffer),
                              "present_%06llu_%s",
                              static_cast<unsigned long long>(presentFrameIndex),
                              frameKind);
                const std::string stem = stemBuffer;
                const std::string imageFilename = stem + ".png";
                const std::string outPath =
                    kPresentDumpDir + "/" + imageFilename;
                const std::string manifestPath =
                    kPresentDumpDir + "/" + stem + ".json";

                id<MTLTexture> reactiveGuide = nil;
                id<MTLTexture> particleCurrentGuide = nil;
                id<MTLTexture> particlePreviousGuide = nil;
                id<MTLTexture> motionGuide = nil;
                id<MTLTexture> depthGuide = nil;
                if (kPresentDumpGuides && frameUsedTemporalMetalFX) {
                    reactiveGuide = m_mfxTemporalReactiveMask;
                    motionGuide = m_mfxTemporalMotion;
                    depthGuide = m_mfxTemporalDepth;
                    if (m_sceneRenderer) {
                        particleCurrentGuide = m_sceneRenderer
                            ->lastFrameTemporalParticleCurrentReactiveMask();
                        particlePreviousGuide = m_sceneRenderer
                            ->lastFrameTemporalParticlePreviousReactiveMask();
                    }
                }

                auto guideCompatible = [](id<MTLTexture> texture,
                                          MTLPixelFormat format) {
                    return texture && texture.sampleCount == 1 &&
                           texture.width > 0 && texture.height > 0 &&
                           texture.pixelFormat == format;
                };
                if (!guideCompatible(reactiveGuide, MTLPixelFormatR8Unorm)) {
                    reactiveGuide = nil;
                }
                if (!guideCompatible(particleCurrentGuide,
                                     MTLPixelFormatR8Unorm)) {
                    particleCurrentGuide = nil;
                }
                if (!guideCompatible(particlePreviousGuide,
                                     MTLPixelFormatR8Unorm)) {
                    particlePreviousGuide = nil;
                }
                if (!guideCompatible(motionGuide, MTLPixelFormatRG16Float)) {
                    motionGuide = nil;
                }
                if (!guideCompatible(depthGuide, MTLPixelFormatR32Float)) {
                    depthGuide = nil;
                }

                const int guideW = motionGuide
                    ? static_cast<int>(motionGuide.width)
                    : (reactiveGuide
                           ? static_cast<int>(reactiveGuide.width)
                           : 0);
                const int guideH = motionGuide
                    ? static_cast<int>(motionGuide.height)
                    : (reactiveGuide
                           ? static_cast<int>(reactiveGuide.height)
                           : 0);
                auto matchesGuideExtent = [&](id<MTLTexture> texture) {
                    return !texture ||
                           (static_cast<int>(texture.width) == guideW &&
                            static_cast<int>(texture.height) == guideH);
                };
                if (!matchesGuideExtent(reactiveGuide)) reactiveGuide = nil;
                if (!matchesGuideExtent(particleCurrentGuide)) {
                    particleCurrentGuide = nil;
                }
                if (!matchesGuideExtent(particlePreviousGuide)) {
                    particlePreviousGuide = nil;
                }
                if (!matchesGuideExtent(depthGuide)) depthGuide = nil;

                const std::size_t guideR8BytesPerRow = guideW > 0
                    ? ((static_cast<std::size_t>(guideW) + 255u) / 256u) *
                          256u
                    : 0u;
                const std::size_t guideFourBytesPerRow = guideW > 0
                    ? ((static_cast<std::size_t>(guideW) * 4u + 255u) /
                           256u) *
                          256u
                    : 0u;
                auto makeReadback = [&](id<MTLTexture> texture,
                                        std::size_t bytesPerRow) {
                    if (!texture || bytesPerRow == 0 || guideH <= 0) {
                        return (id<MTLBuffer>)nil;
                    }
                    return [m_device
                        newBufferWithLength:bytesPerRow *
                                            static_cast<std::size_t>(guideH)
                                    options:MTLResourceStorageModeShared];
                };
                id<MTLBuffer> reactiveBuffer = makeReadback(
                    reactiveGuide, guideR8BytesPerRow);
                id<MTLBuffer> particleCurrentBuffer = makeReadback(
                    particleCurrentGuide, guideR8BytesPerRow);
                id<MTLBuffer> particlePreviousBuffer = makeReadback(
                    particlePreviousGuide, guideR8BytesPerRow);
                id<MTLBuffer> motionBuffer = makeReadback(
                    motionGuide, guideFourBytesPerRow);
                id<MTLBuffer> depthBuffer = makeReadback(
                    depthGuide, guideFourBytesPerRow);

                id<MTLBlitCommandEncoder> presentDumpBlit =
                    [cmd blitCommandEncoder];
                [presentDumpBlit setLabel:@"diagnostic_present_dump"];
                [presentDumpBlit copyFromTexture:drawable.texture
                                     sourceSlice:0
                                     sourceLevel:0
                                    sourceOrigin:MTLOriginMake(0, 0, 0)
                                      sourceSize:MTLSizeMake(
                                          drawable.texture.width,
                                          drawable.texture.height,
                                          1)
                                        toBuffer:presentDumpBuffer
                               destinationOffset:0
                          destinationBytesPerRow:dumpBytesPerRow
                        destinationBytesPerImage:dumpSize];
                auto encodeGuideCopy = [&](id<MTLTexture> texture,
                                           id<MTLBuffer> buffer,
                                           std::size_t bytesPerRow) {
                    if (!texture || !buffer) return;
                    [presentDumpBlit
                        copyFromTexture:texture
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(
                                  texture.width, texture.height, 1)
                                toBuffer:buffer
                       destinationOffset:0
                  destinationBytesPerRow:bytesPerRow
                destinationBytesPerImage:
                    bytesPerRow * static_cast<std::size_t>(texture.height)];
                };
                encodeGuideCopy(
                    reactiveGuide, reactiveBuffer, guideR8BytesPerRow);
                encodeGuideCopy(particleCurrentGuide,
                                particleCurrentBuffer,
                                guideR8BytesPerRow);
                encodeGuideCopy(particlePreviousGuide,
                                particlePreviousBuffer,
                                guideR8BytesPerRow);
                encodeGuideCopy(
                    motionGuide, motionBuffer, guideFourBytesPerRow);
                encodeGuideCopy(
                    depthGuide, depthBuffer, guideFourBytesPerRow);
                [presentDumpBlit endEncoding];

                const SceneRuntime::TemporalParticleMotionObservation
                    particleMotionObservation = m_sceneRenderer
                        ? m_sceneRenderer
                              ->lastFrameTemporalParticleMotionObservation()
                        : SceneRuntime::TemporalParticleMotionObservation{};
                const double sampleSceneTimeSeconds =
                    synthesizedDisplayFrame &&
                            m_temporalMotionPlan.hasPreviousRealFrame
                        ? 0.5 * (
                              m_temporalMotionPlan
                                  .previousSceneTimeSeconds +
                              m_temporalMotionPlan.currentSceneTimeSeconds)
                        : m_temporalMotionPlan.currentSceneTimeSeconds;
                std::ostringstream manifest;
                manifest << std::setprecision(17)
                         << "{\n"
                         << "  \"schema\": 1,\n"
                         << "  \"presentationFrame\": "
                         << presentFrameIndex << ",\n"
                         << "  \"kind\": \"" << frameKind << "\",\n"
                         << "  \"image\": \"" << imageFilename << "\",\n"
                         << "  \"presentationTickTimeSeconds\": "
                         << displayLinkTimeSeconds << ",\n"
                         << "  \"rendererSceneTimeSeconds\": "
                         << m_sceneTime << ",\n"
                         << "  \"sampleSceneTimeSeconds\": "
                         << sampleSceneTimeSeconds << ",\n"
                         << "  \"fiActive\": "
                         << (fiActive ? "true" : "false") << ",\n"
                         << "  \"temporalActive\": "
                         << (frameUsedTemporalMetalFX ? "true" : "false")
                         << ",\n"
                         << "  \"temporalGuideReuse\": "
                         << ((m_fiUsesTemporalScaler &&
                              frameUsedTemporalMetalFX)
                                 ? "true"
                                 : "false")
                         << ",\n"
                         << "  \"motionPlan\": {\n"
                         << "    \"previousRealFrameId\": "
                         << m_temporalMotionPlan.previousRealFrameId << ",\n"
                         << "    \"currentRealFrameId\": "
                         << m_temporalMotionPlan.currentRealFrameId << ",\n"
                         << "    \"historyEpoch\": "
                         << m_temporalMotionPlan.historyEpoch << ",\n"
                         << "    \"hasPreviousRealFrame\": "
                         << (m_temporalMotionPlan.hasPreviousRealFrame
                                 ? "true"
                                 : "false")
                         << ",\n"
                         << "    \"previousSceneTimeSeconds\": "
                         << m_temporalMotionPlan.previousSceneTimeSeconds
                         << ",\n"
                         << "    \"currentSceneTimeSeconds\": "
                         << m_temporalMotionPlan.currentSceneTimeSeconds
                         << ",\n"
                         << "    \"sceneDeltaSeconds\": "
                         << m_temporalMotionPlan.sceneDeltaSeconds << ",\n"
                         << "    \"intervalValidity\": \""
                         << temporalMotionValidityName(
                                m_temporalMotionPlan.intervalValidity)
                         << "\",\n"
                         << "    \"effectiveValidity\": \""
                         << temporalMotionValidityName(
                                m_temporalMotionPlan.effectiveValidity())
                         << "\",\n"
                         << "    \"validSourceMask\": "
                         << m_temporalMotionPlan.coverage.validSourceMask
                         << ",\n"
                         << "    \"unknownSourceMask\": "
                         << m_temporalMotionPlan.coverage.unknownSourceMask
                         << ",\n"
                         << "    \"discardSourceMask\": "
                         << m_temporalMotionPlan.coverage.discardSourceMask
                         << "\n"
                         << "  },\n"
                         << "  \"particleMotion\": {\n"
                         << "    \"requested\": "
                         << (particleMotionObservation.requested
                                 ? "true"
                                 : "false")
                         << ",\n"
                         << "    \"complete\": "
                         << (particleMotionObservation.complete
                                 ? "true"
                                 : "false")
                         << ",\n"
                         << "    \"currentQuads\": "
                         << particleMotionObservation.currentQuads << ",\n"
                         << "    \"exactQuads\": "
                         << particleMotionObservation.exactQuads << ",\n"
                         << "    \"fallbackQuads\": "
                         << particleMotionObservation.fallbackQuads << ",\n"
                         << "    \"deathQuads\": "
                         << particleMotionObservation.deathQuads << ",\n"
                         << "    \"fallbackFraction\": "
                         << particleMotionObservation.fallbackFraction()
                         << "\n"
                         << "  },\n"
                         << "  \"guides\": {\n";
                bool firstGuide = true;
                auto appendGuide = [&](const char* name,
                                       const std::string& filename,
                                       const char* format,
                                       id<MTLBuffer> buffer) {
                    if (!buffer) return;
                    if (!firstGuide) manifest << ",\n";
                    firstGuide = false;
                    manifest << "    \"" << name << "\": {"
                             << "\"file\": \"" << filename << "\", "
                             << "\"width\": " << guideW << ", "
                             << "\"height\": " << guideH << ", "
                             << "\"format\": \"" << format << "\"}";
                };
                const std::string reactiveFilename = stem + ".reactive.r8";
                const std::string particleCurrentFilename =
                    stem + ".particle_current.r8";
                const std::string particlePreviousFilename =
                    stem + ".particle_previous.r8";
                const std::string motionFilename = stem + ".motion.rg16f";
                const std::string depthFilename = stem + ".depth.r32f";
                appendGuide("reactive", reactiveFilename, "r8unorm",
                            reactiveBuffer);
                appendGuide("particleCurrent", particleCurrentFilename,
                            "r8unorm", particleCurrentBuffer);
                appendGuide("particlePrevious", particlePreviousFilename,
                            "r8unorm", particlePreviousBuffer);
                appendGuide("motion", motionFilename, "rg16float",
                            motionBuffer);
                appendGuide("depth", depthFilename, "r32float",
                            depthBuffer);
                if (!firstGuide) manifest << "\n";
                manifest << "  }\n}\n";
                const std::string manifestText = manifest.str();

                __block id<MTLBuffer> completedDumpBuffer =
                    presentDumpBuffer;
                __block id<MTLBuffer> completedReactiveBuffer =
                    reactiveBuffer;
                __block id<MTLBuffer> completedParticleCurrentBuffer =
                    particleCurrentBuffer;
                __block id<MTLBuffer> completedParticlePreviousBuffer =
                    particlePreviousBuffer;
                __block id<MTLBuffer> completedMotionBuffer = motionBuffer;
                __block id<MTLBuffer> completedDepthBuffer = depthBuffer;
                [cmd addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                    const bool commandOk =
                        completed.status == MTLCommandBufferStatusCompleted;
                    const bool imageOk = commandOk && writeBGRA8PNG(
                        outPath,
                        dumpW,
                        dumpH,
                        dumpBytesPerRow,
                        static_cast<const uint8_t*>(
                            completedDumpBuffer.contents));
                    bool guidesOk = commandOk;
                    auto writeGuide = [&](id<MTLBuffer> buffer,
                                          const std::string& filename,
                                          std::size_t bytesPerPixel,
                                          std::size_t bytesPerRow) {
                        if (!buffer) return true;
                        return writeTightlyPackedRows(
                            kPresentDumpDir + "/" + filename,
                            guideW,
                            guideH,
                            bytesPerPixel,
                            bytesPerRow,
                            static_cast<const std::uint8_t*>(
                                buffer.contents));
                    };
                    guidesOk = guidesOk && writeGuide(
                        completedReactiveBuffer,
                        reactiveFilename,
                        1u,
                        guideR8BytesPerRow);
                    guidesOk = guidesOk && writeGuide(
                        completedParticleCurrentBuffer,
                        particleCurrentFilename,
                        1u,
                        guideR8BytesPerRow);
                    guidesOk = guidesOk && writeGuide(
                        completedParticlePreviousBuffer,
                        particlePreviousFilename,
                        1u,
                        guideR8BytesPerRow);
                    guidesOk = guidesOk && writeGuide(
                        completedMotionBuffer,
                        motionFilename,
                        4u,
                        guideFourBytesPerRow);
                    guidesOk = guidesOk && writeGuide(
                        completedDepthBuffer,
                        depthFilename,
                        4u,
                        guideFourBytesPerRow);
                    const bool manifestOk = commandOk &&
                        writeTextFile(manifestPath, manifestText);
                    sLog.out("[PresentDump] frame=", presentFrameIndex,
                             " kind=", frameKind,
                             " sampleSceneTime=", sampleSceneTimeSeconds,
                             " path=", outPath,
                             " imageOk=", imageOk ? 1 : 0,
                             " guidesOk=", guidesOk ? 1 : 0,
                             " manifestOk=", manifestOk ? 1 : 0);
                }];
                ++m_presentDumpCaptured;
            }
        }

        // GPU timing instrumentation.  SCENE_GPU_TIMING=1 attaches a
        // completion handler that reads the command buffer's
        // gpu{Start,End}Time (filled after GPU execution) and
        // accumulates into a rolling window logged once per second as:
        //   [GPU-Timing] avg=X.XXms samples=N pace=YY fps
        // Useful for empirical A/B of optimization commits — avg_ms
        // is the apples-to-apples "GPU time per rendered frame."
        static const bool kGpuTiming = []() {
            const char* s = ::getenv("SCENE_GPU_TIMING");
            return s && s[0] == '1' && s[1] == '\0';
        }();
        if (kGpuTiming) {
            // Phase 3.3 — classify this frame for per-category GPU-time
            // reporting. A replay tick performs only the retained-current
            // present blit. A real FI tick renders the next color, performs
            // any Spatial/Temporal upscale, encodes one midpoint in steady
            // state, and presents it.
            //
            //   realFI  — real render + FI encode + midpoint present
            //   replay  — retained-current present only
            //   spatial — real render + MetalFX Spatial scale encode
            //   temporal — real render + MetalFX Temporal scale encode
            //   real    — plain render (baseline)
            GpuTimingFrameClass frameClass = GpuTimingFrameClass::Real;
            if (staticRetainedFrame) {
                frameClass = GpuTimingFrameClass::StaticReplay;
            } else if (retainedCurrentFrame) {
                frameClass = GpuTimingFrameClass::Replay;
            } else if (fiActive) {
                frameClass = GpuTimingFrameClass::RealFI;
            } else {
                if (frameUsedTemporalMetalFX) {
                    frameClass = GpuTimingFrameClass::Temporal;
                } else if (frameUsedSpatialMetalFX) {
                    frameClass = GpuTimingFrameClass::Spatial;
                }
            }

            const auto timingAccumulator = m_gpuTimingAccumulator;
            [cmd addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                const double durMs = (completed.GPUEndTime - completed.GPUStartTime) * 1000.0;
                if (completed.status == MTLCommandBufferStatusError ||
                    !GpuTimingAccumulator::isValidDurationMs(durMs)) {
                    return;
                }
                (void)timingAccumulator->record(frameClass, durMs);
            }];
        }

        // Feed the dynamic-resolution controller a fresh GPU frame time.
        // (The richer SCENE_GPU_TIMING handler above is debug-gated, so the
        // controller keeps its own always-on, minimal sample.)
        if (m_options.enableDynamicResolution &&
            (m_options.metalfxPolicy == MetalFXRoutingPolicy::Spatial ||
             m_options.metalfxPolicy == MetalFXRoutingPolicy::Temporal)) {
            [cmd addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                const double durMs = (completed.GPUEndTime - completed.GPUStartTime) * 1000.0;
                if (durMs > 0.0 && durMs < 1000.0) {
                    m_lastGpuMs.store(durMs, std::memory_order_relaxed);
                }
            }];
        }

        // Auto compares the complete command buffer: scene passes, MetalFX
        // encode, display-resolution copy/present pass, and every other GPU
        // encoder above.  The ticket binds this asynchronous completion to the
        // exact route/phase/epoch that produced it.
        if (metalfxAutoSample && metalfxAutoSampleState) {
            const MetalFXAutoSampleTicket ticket = *metalfxAutoSample;
            const double cpuMs =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - metalfxAutoCpuStart).count();
            [cmd addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                const double gpuMs =
                    (completed.GPUEndTime - completed.GPUStartTime) * 1000.0;
                (void)metalfxAutoSampleState->record(
                    ticket,
                    gpuMs,
                    cpuMs,
                    completed.status == MTLCommandBufferStatusCompleted);
            }];
        }

        {
            Metal::OptionalSignpostScope spPresentCommit(signpostProfile, "frame.present_commit");
            [cmd presentDrawable:drawable];
            [cmd commit];
        }

        // Phase 3.3 — MTLCapture countdown.  We count AFTER commit so
        // the capture window includes exactly m_captureCountdown frames
        // worth of command buffers (each containing all encoders set
        // up above).  When the countdown hits 0 we stop + finalize the
        // trace document and never re-arm.
        if (m_captureCountdown > 0) {
            m_captureCountdown--;
            if (m_captureCountdown == 0) {
                MTLCaptureManager* mgr = [MTLCaptureManager sharedCaptureManager];
                [mgr stopCapture];
                sLog.out("[Profile] MTLCapture finished, trace written. Open in Xcode:",
                         " xed ", kCapturePath);
                m_captureCountdown = -2; // one-shot
            }
        }

        if (kGpuTiming) {
            if (m_gpuTimingLastLogTime < 0.0) m_gpuTimingLastLogTime = now;
            const double reportingInterval = now - m_gpuTimingLastLogTime;
            if (reportingInterval >= 1.0) {
                const GpuTimingSnapshot snapshot = m_gpuTimingAccumulator->drain();
                m_gpuTimingLastLogTime = now;
                if (!snapshot.empty()) {
                    const uint64_t samples = snapshot.sampleCount();
                    sLog.out("[GPU-Timing] avg=", snapshot.averageMs(),
                             "ms samples=", samples,
                             " pace=", (int)std::round((double)samples / reportingInterval), "fps");

                    // Phase 3.3 — per-category breakdown. Only emits rows
                    // with non-zero samples so the baseline (no FI, no
                    // Spatial) stays a single line. In steady state "realFI"
                    // contains the scene render plus one FI encode, while
                    // "replay" is only the retained-current present blit.
                    // Compare their pair average with the native real row.
                    auto dumpRow = [&](const char* name, GpuTimingFrameClass bucketClass) {
                        const auto& bucket = snapshot.bucket(bucketClass);
                        if (bucket.samples == 0) return;
                        sLog.out("[GPU-Timing]   ", name,
                                 " avg=", bucket.averageMs(),
                                 "ms samples=", bucket.samples);
                    };
                    dumpRow("real   ", GpuTimingFrameClass::Real);
                    dumpRow("realFI ", GpuTimingFrameClass::RealFI);
                    dumpRow("replay ", GpuTimingFrameClass::Replay);
                    dumpRow("static ", GpuTimingFrameClass::StaticReplay);
                    dumpRow("spatial", GpuTimingFrameClass::Spatial);
                    dumpRow("temporal", GpuTimingFrameClass::Temporal);
                }
            }
        }

        // Keep one follow-up frame armed while an Auto ticket is in flight.
        // The final Native-B completion can resolve to Spatial after this
        // function returns; that next frame consumes routeChanged and rebuilds
        // the 0.75x resources even for an otherwise static/idle scene.
        if (!m_sceneLikelyDynamic.load() && !metalfxAutoSample) {
            m_needsRedraw = false;
        }
    }
}

} // namespace Metal
