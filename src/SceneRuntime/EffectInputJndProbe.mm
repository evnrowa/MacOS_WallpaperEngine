#import "EffectInputJndProbe.h"

#include "Metal/ContentAwareQuiet.h"
#include "WallpaperEngine/Logging/Log.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <map>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace SceneRuntime {

using namespace Metal;
using namespace WallpaperEngine::Logging;

namespace {

constexpr uint32_t kProbeSide = 16;
constexpr uint32_t kProbeTiles = kProbeSide * kProbeSide;
constexpr size_t kProbeBytes =
    sizeof(ContentAwareQuietTileSummary) * kProbeTiles;

bool envFlag(const char* name, bool fallback = false) {
    const char* raw = ::getenv(name);
    if (!raw || !raw[0]) return fallback;
    return raw[0] == '1' && raw[1] == '\0';
}

int envInt(const char* name, int fallback, int lo, int hi) {
    const char* raw = ::getenv(name);
    if (!raw || !raw[0]) return std::clamp(fallback, lo, hi);
    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    if (!end || *end != '\0') return std::clamp(fallback, lo, hi);
    return std::clamp((int)parsed, lo, hi);
}

double envDouble(const char* name, double fallback, double lo, double hi) {
    const char* raw = ::getenv(name);
    if (!raw || !raw[0]) return std::clamp(fallback, lo, hi);
    char* end = nullptr;
    const double parsed = std::strtod(raw, &end);
    if (!end || *end != '\0' || !std::isfinite(parsed)) {
        return std::clamp(fallback, lo, hi);
    }
    return std::clamp(parsed, lo, hi);
}

} // namespace

struct EffectInputJndProbe::Impl {
    struct Slots {
        std::array<id<MTLBuffer>, 3> buffers = {nil, nil, nil};
        std::array<bool, 3> busy = {false, false, false};
        size_t next = 0;
        bool allocated = false;
    };

    struct InputDecision {
        bool valid = false;
        bool quiet = false;
        bool wouldReuse = false;
        int stableSamples = 0;
        ContentAwareQuietPerceptualMetrics step;
        ContentAwareQuietPerceptualMetrics reference;
    };

    struct PendingFrame {
        std::optional<InputDecision> input;
        std::optional<std::vector<ContentAwareQuietTileSummary>> output;
    };

    struct ObjectState {
        std::string name;
        std::array<Slots, 2> stages;
        std::vector<ContentAwareQuietTileSummary> previousInput;
        std::vector<ContentAwareQuietTileSummary> referenceInput;
        std::vector<ContentAwareQuietTileSummary> simulatedCachedOutput;
        std::vector<ContentAwareQuietTileSummary> oracleCachedOutput;
        std::map<uint64_t, PendingFrame> pending;
        uint64_t inputSamples = 0;
        uint64_t auditedFrames = 0;
        uint64_t simulatedReuseFrames = 0;
        uint64_t unsafeReuseFrames = 0;
        uint64_t missedReuseFrames = 0;
        uint64_t oracleReuseFrames = 0;
        uint64_t oracleRefreshFrames = 0;
        uint64_t droppedSamples = 0;
        int stableSamples = 0;
        int oracleStableSamples = 0;
        bool lastWouldReuse = false;
        bool lastOracleWouldReuse = false;
        bool inputDrivenSafe = false;
        bool eligibilityLogged = false;
        std::string eligibilityReason;
    };

    id<MTLDevice> device = nil;
    id<MTLComputePipelineState> pipeline = nil;
    bool trace = false;
    int stableThreshold = 3;
    ContentAwareQuietPerceptualThresholds thresholds{0.15, 0.01, 3.0};
    mutable std::mutex mutex;
    std::unordered_map<int, ObjectState> objects;

    explicit Impl(id<MTLDevice> inDevice)
        : device(inDevice),
          trace(envFlag("SCENE_EFFECT_JND_PROBE_TRACE", false)),
          stableThreshold(envInt(
              "SCENE_EFFECT_JND_PROBE_STABLE_SAMPLES", 3, 1, 600)),
          thresholds{
              envDouble("SCENE_EFFECT_JND_PROBE_MEAN_RISK", 0.15, 0.0, 10.0),
              envDouble("SCENE_EFFECT_JND_PROBE_CHANGED_TILE_FRACTION",
                        0.01, 0.0, 1.0),
              envDouble("SCENE_EFFECT_JND_PROBE_WORST_RISK", 3.0, 0.0, 255.0),
          } {
        if (!device) return;

        static NSString* const source = @R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void effect_jnd_summary(texture2d<float, access::sample> source [[texture(0)]],
                               device uint4* output [[buffer(0)]],
                               uint2 gid [[thread_position_in_grid]]) {
    constexpr uint side = 16;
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
    float previousRow[4];
    for (uint sy = 0; sy < 4; ++sy) {
        float previousLuma = 0.0f;
        for (uint sx = 0; sx < 4; ++sx) {
            const float2 sub = (float2(sx, sy) + 0.5f) * 0.25f;
            const float2 uv = (float2(gid) + sub) / float(side);
            const float4 color = source.sample(linearSampler, uv);
            const float luma = dot(color.rgb, float3(0.2126f, 0.7152f, 0.0722f));
            sum += color;
            minLuma = min(minLuma, luma);
            maxLuma = max(maxLuma, luma);
            minAlpha = min(minAlpha, color.a);
            maxAlpha = max(maxAlpha, color.a);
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
    }

    const float4 average = clamp(sum * (1.0f / 16.0f), 0.0f, 1.0f);
    const uint4 avg = uint4(round(average * 255.0f));
    const uint4 range = uint4(round(clamp(
        float4(minLuma, maxLuma, minAlpha, maxAlpha), 0.0f, 1.0f) * 255.0f));
    const float logLuma = clamp(
        (logLumaSum * (1.0f / 16.0f) + 10.0f) * 0.1f, 0.0f, 1.0f);
    const float co = clamp((average.r - average.b) * 0.5f + 0.5f, 0.0f, 1.0f);
    const float cg = clamp(
        (average.g - 0.5f * (average.r + average.b)) * 0.5f + 0.5f,
        0.0f, 1.0f);
    const float meanGradient = clamp(gradientSum * (1.0f / 24.0f), 0.0f, 1.0f);
    const uint4 perceptual = uint4(round(clamp(
        float4(logLuma, co, cg, meanGradient), 0.0f, 1.0f) * 255.0f));
    const uint maxGradientByte =
        uint(round(clamp(maxGradient, 0.0f, 1.0f) * 255.0f));

    const uint packedAverage =
        avg.r | (avg.g << 8) | (avg.b << 16) | (avg.a << 24);
    const uint packedRange =
        range.x | (range.y << 8) | (range.z << 16) | (range.w << 24);
    const uint packedPerceptual = perceptual.x | (perceptual.y << 8) |
                                  (perceptual.z << 16) | (perceptual.w << 24);
    output[gid.y * side + gid.x] = uint4(
        packedAverage, packedRange, packedPerceptual, maxGradientByte);
}
)MSL";

        NSError* error = nil;
        id<MTLLibrary> library =
            [device newLibraryWithSource:source options:nil error:&error];
        id<MTLFunction> function =
            library ? [library newFunctionWithName:@"effect_jnd_summary"] : nil;
        pipeline = function
            ? [device newComputePipelineStateWithFunction:function error:&error]
            : nil;
        if (!pipeline) {
            sLog.error("[EffectJndProbe] pipeline compile failed: ",
                       error.localizedDescription.UTF8String ?: "unknown");
            return;
        }
        sLog.out("[EffectJndProbe] enabled=1 shadowOnly=1 summary=16x16x16B",
                 " stableSamples=", stableThreshold,
                 " meanRisk=", thresholds.meanRisk,
                 " changedTileFraction=", thresholds.changedTileFraction,
                 " worstRisk=", thresholds.worstRisk);
    }

    bool allocateSlots(ObjectState& state, Stage stage) {
        Slots& slots = state.stages[(size_t)stage];
        if (slots.allocated) return true;
        for (size_t i = 0; i < slots.buffers.size(); ++i) {
            slots.buffers[i] = [device newBufferWithLength:kProbeBytes
                                                    options:MTLResourceStorageModeShared];
            if (!slots.buffers[i]) {
                for (auto& buffer : slots.buffers) buffer = nil;
                return false;
            }
            slots.buffers[i].label = stage == Stage::Input
                ? @"effect_jnd_input_summary"
                : @"effect_jnd_output_summary";
        }
        slots.allocated = true;
        return true;
    }

    void trimPending(ObjectState& state) {
        while (state.pending.size() > 32) {
            state.pending.erase(state.pending.begin());
        }
    }

    void auditIfComplete(int objectId,
                         ObjectState& state,
                         uint64_t frameIndex) {
        auto pendingIt = state.pending.find(frameIndex);
        if (pendingIt == state.pending.end() ||
            !pendingIt->second.input.has_value() ||
            !pendingIt->second.output.has_value()) {
            trimPending(state);
            return;
        }

        const InputDecision decision = *pendingIt->second.input;
        const auto& output = *pendingIt->second.output;
        if (state.simulatedCachedOutput.size() != kProbeTiles ||
            state.oracleCachedOutput.size() != kProbeTiles ||
            !decision.valid) {
            state.simulatedCachedOutput = output;
            state.oracleCachedOutput = output;
            state.pending.erase(pendingIt);
            return;
        }

        const auto outputDelta = contentAwareQuietMeasurePerceptualDelta(
            state.simulatedCachedOutput.data(), output.data(), kProbeTiles);
        const bool outputWithinCacheThreshold =
            contentAwareQuietPerceptualWithinThresholds(outputDelta, thresholds);
        const bool unsafeReuse = decision.wouldReuse && !outputWithinCacheThreshold;
        const bool missedReuse = !decision.wouldReuse && outputWithinCacheThreshold;
        const auto oracleDelta = contentAwareQuietMeasurePerceptualDelta(
            state.oracleCachedOutput.data(), output.data(), kProbeTiles);
        const bool oracleQuiet = contentAwareQuietPerceptualWithinThresholds(
            oracleDelta, thresholds);
        if (oracleQuiet) {
            state.oracleStableSamples =
                std::min(state.oracleStableSamples + 1, 1000000);
        } else {
            state.oracleStableSamples = 0;
            state.oracleCachedOutput = output;
            state.oracleRefreshFrames += 1;
        }
        const bool oracleWouldReuse =
            oracleQuiet && state.oracleStableSamples >= stableThreshold;
        state.auditedFrames += 1;
        if (decision.wouldReuse) state.simulatedReuseFrames += 1;
        if (unsafeReuse) state.unsafeReuseFrames += 1;
        if (missedReuse) state.missedReuseFrames += 1;
        if (oracleWouldReuse) state.oracleReuseFrames += 1;

        // The shadow oracle still renders the true output. Refresh after a
        // detected unsafe reuse so one mismatch does not inflate every later
        // sample. A real cache must instead fail closed on immediate CPU-side
        // invalidators before it can use this policy.
        if (!decision.wouldReuse || unsafeReuse) {
            state.simulatedCachedOutput = output;
        }

        const bool unsafeCheckpoint = unsafeReuse &&
            (state.unsafeReuseFrames <= 3 ||
             (state.unsafeReuseFrames & (state.unsafeReuseFrames - 1)) == 0);
        if (trace || unsafeCheckpoint || decision.wouldReuse != state.lastWouldReuse ||
            oracleWouldReuse != state.lastOracleWouldReuse) {
            sLog.out("[EffectJndProbeAudit] frame=", frameIndex,
                     " obj=", objectId,
                     " name=", state.name,
                     " inputDrivenSafe=", state.inputDrivenSafe ? 1 : 0,
                     " inputQuiet=", decision.quiet ? 1 : 0,
                     " wouldReuse=", decision.wouldReuse ? 1 : 0,
                     " stable=", decision.stableSamples,
                     " outputWithinCache=", outputWithinCacheThreshold ? 1 : 0,
                     " unsafeReuse=", unsafeReuse ? 1 : 0,
                     " inputStepMeanRisk=", decision.step.meanRisk,
                     " inputReferenceMeanRisk=", decision.reference.meanRisk,
                     " outputCacheMeanRisk=", outputDelta.meanRisk,
                     " outputCacheChangedFraction=", outputDelta.changedTileFraction,
                     " outputCacheWorstRisk=", outputDelta.worstRisk,
                     " oracleWouldReuse=", oracleWouldReuse ? 1 : 0,
                     " oracleStable=", state.oracleStableSamples,
                     " oracleMeanRisk=", oracleDelta.meanRisk,
                     " oracleChangedFraction=", oracleDelta.changedTileFraction,
                     " oracleWorstRisk=", oracleDelta.worstRisk,
                     " audited=", state.auditedFrames,
                     " simulatedReuse=", state.simulatedReuseFrames,
                     " unsafe=", state.unsafeReuseFrames,
                     " missed=", state.missedReuseFrames,
                     " oracleReuse=", state.oracleReuseFrames,
                     " oracleRefresh=", state.oracleRefreshFrames,
                     " dropped=", state.droppedSamples);
        }
        state.lastWouldReuse = decision.wouldReuse;
        state.lastOracleWouldReuse = oracleWouldReuse;
        state.pending.erase(pendingIt);
    }

    void complete(int objectId,
                  const std::string& objectName,
                  uint64_t frameIndex,
                  Stage stage,
                  size_t slot,
                  id<MTLBuffer> buffer,
                  MTLCommandBufferStatus status) {
        std::lock_guard<std::mutex> lock(mutex);
        auto objectIt = objects.find(objectId);
        if (objectIt == objects.end()) return;
        ObjectState& state = objectIt->second;
        state.name = objectName;
        Slots& slots = state.stages[(size_t)stage];
        if (slot < slots.busy.size()) slots.busy[slot] = false;
        if (status == MTLCommandBufferStatusError || !buffer.contents) {
            state.previousInput.clear();
            state.referenceInput.clear();
            state.simulatedCachedOutput.clear();
            state.oracleCachedOutput.clear();
            state.pending.clear();
            state.stableSamples = 0;
            state.oracleStableSamples = 0;
            state.lastWouldReuse = false;
            state.lastOracleWouldReuse = false;
            if (trace) {
                sLog.out("[EffectJndProbe] sample_failed obj=", objectId,
                         " stage=", stage == Stage::Input ? "input" : "output",
                         " status=", (int)status);
            }
            return;
        }

        const auto* current =
            static_cast<const ContentAwareQuietTileSummary*>(buffer.contents);
        std::vector<ContentAwareQuietTileSummary> summary(
            current, current + kProbeTiles);

        PendingFrame& pending = state.pending[frameIndex];
        if (stage == Stage::Output) {
            pending.output = std::move(summary);
            auditIfComplete(objectId, state, frameIndex);
            return;
        }

        InputDecision decision;
        state.inputSamples += 1;
        if (state.previousInput.size() != kProbeTiles) {
            state.previousInput = summary;
            state.referenceInput = summary;
            state.stableSamples = 0;
        } else {
            if (state.referenceInput.size() != kProbeTiles) {
                state.referenceInput = state.previousInput;
            }
            decision.valid = true;
            decision.step = contentAwareQuietMeasurePerceptualDelta(
                state.previousInput.data(), summary.data(), kProbeTiles);
            decision.reference = contentAwareQuietMeasurePerceptualDelta(
                state.referenceInput.data(), summary.data(), kProbeTiles);
            const bool stepQuiet = contentAwareQuietPerceptualWithinThresholds(
                decision.step, thresholds);
            const bool referenceQuiet = contentAwareQuietPerceptualWithinThresholds(
                decision.reference, thresholds);
            decision.quiet = stepQuiet && referenceQuiet;
            if (decision.quiet) {
                state.stableSamples = std::min(state.stableSamples + 1, 1000000);
            } else {
                state.stableSamples = 0;
                state.referenceInput = summary;
            }
            decision.stableSamples = state.stableSamples;
            decision.wouldReuse =
                decision.quiet && state.stableSamples >= stableThreshold;
            state.previousInput = summary;
        }
        pending.input = decision;
        auditIfComplete(objectId, state, frameIndex);
    }
};

bool EffectInputJndProbe::requested() {
    static const bool value = envFlag("SCENE_EFFECT_JND_PROBE", false);
    return value;
}

EffectInputJndProbe::EffectInputJndProbe(id<MTLDevice> device)
    : m_impl(std::make_shared<Impl>(device)) {}

EffectInputJndProbe::~EffectInputJndProbe() = default;

bool EffectInputJndProbe::ready() const {
    return m_impl && m_impl->pipeline != nil;
}

void EffectInputJndProbe::noteEligibility(int objectId,
                                          const std::string& objectName,
                                          bool eligible,
                                          bool inputDrivenSafe,
                                          const std::string& reason,
                                          int effectPasses,
                                          uint64_t pixelPasses) {
    if (!m_impl) return;
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    auto& state = m_impl->objects[objectId];
    state.name = objectName;
    state.inputDrivenSafe = inputDrivenSafe;
    const std::string effectiveReason = eligible
        ? (inputDrivenSafe ? "input_driven" : reason)
        : reason;
    if (!state.eligibilityLogged ||
        (m_impl->trace && state.eligibilityReason != effectiveReason)) {
        sLog.out("[EffectJndProbe] obj=", objectId,
                 " name=", objectName,
                 " eligible=", eligible ? 1 : 0,
                 " inputDrivenSafe=", inputDrivenSafe ? 1 : 0,
                 " reason=", effectiveReason,
                 " effectPasses=", effectPasses,
                 " pixelPasses=", pixelPasses);
        state.eligibilityLogged = true;
        state.eligibilityReason = effectiveReason;
    }
}

bool EffectInputJndProbe::encode(id<MTLCommandBuffer> commandBuffer,
                                 id<MTLTexture> texture,
                                 int objectId,
                                 const std::string& objectName,
                                 uint64_t frameIndex,
                                 Stage stage) {
    if (!m_impl || !m_impl->pipeline || !commandBuffer || !texture ||
        texture.sampleCount != 1 ||
        (texture.usage & MTLTextureUsageShaderRead) == 0) {
        return false;
    }

    size_t slot = 3;
    id<MTLBuffer> buffer = nil;
    {
        std::lock_guard<std::mutex> lock(m_impl->mutex);
        auto& state = m_impl->objects[objectId];
        state.name = objectName;
        if (!m_impl->allocateSlots(state, stage)) return false;
        auto& slots = state.stages[(size_t)stage];
        for (size_t attempt = 0; attempt < slots.buffers.size(); ++attempt) {
            const size_t candidate = (slots.next + attempt) % slots.buffers.size();
            if (!slots.busy[candidate] && slots.buffers[candidate]) {
                slot = candidate;
                slots.busy[slot] = true;
                slots.next = (slot + 1) % slots.buffers.size();
                buffer = slots.buffers[slot];
                break;
            }
        }
        if (!buffer) {
            state.droppedSamples += 1;
            return false;
        }
    }

    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    if (!encoder) {
        std::lock_guard<std::mutex> lock(m_impl->mutex);
        auto it = m_impl->objects.find(objectId);
        if (it != m_impl->objects.end()) {
            it->second.stages[(size_t)stage].busy[slot] = false;
        }
        return false;
    }
    encoder.label = stage == Stage::Input
        ? @"effect_jnd_input_summary"
        : @"effect_jnd_output_summary";
    [encoder setComputePipelineState:m_impl->pipeline];
    [encoder setTexture:texture atIndex:0];
    [encoder setBuffer:buffer offset:0 atIndex:0];
    [encoder dispatchThreads:MTLSizeMake(kProbeSide, kProbeSide, 1)
          threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [encoder endEncoding];

    const auto impl = m_impl;
    const std::string nameCopy = objectName;
    [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        impl->complete(objectId, nameCopy, frameIndex, stage, slot, buffer,
                       completed.status);
    }];
    return true;
}

} // namespace SceneRuntime
