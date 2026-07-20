// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace Metal {

// P4 keeps the dedicated Puppet opt-in narrower than the older whole-scene
// shader-motion experiment.  Until every moving scene primitive is emitted by
// one painter-ordered provider, the dedicated route is admitted only for a
// scene whose other motion is provably static/absent.  The global shader-motion
// opt-in retains its existing broader diagnostic contract.
enum class TemporalPuppetMotionBlockReason : std::uint8_t {
    None = 0,
    NotRequested,
    NoPuppetContent,
    TemporalCoreUnavailable,
    TemporalHistoryUnavailable,
    VideoPresent,
    CompetingMotionPresent,
};

struct TemporalPuppetMotionProviderPlan {
    bool requested = false;
    bool active = false;
    bool dedicatedRequest = false;
    bool globalShaderMotionRequest = false;
    TemporalPuppetMotionBlockReason blockReason =
        TemporalPuppetMotionBlockReason::NotRequested;
};

[[nodiscard]] constexpr TemporalPuppetMotionProviderPlan
planTemporalPuppetMotionProvider(
    bool dedicatedRequest,
    bool globalShaderMotionRequest,
    bool sceneHasPuppet,
    bool temporalCoreAvailable,
    bool temporalHistoryAvailable,
    bool sceneHasVideo,
    bool dedicatedSceneCompatible) noexcept {
    TemporalPuppetMotionProviderPlan result;
    result.dedicatedRequest = dedicatedRequest;
    result.globalShaderMotionRequest = globalShaderMotionRequest;
    result.requested = dedicatedRequest || globalShaderMotionRequest;

    if (!result.requested) {
        result.blockReason = TemporalPuppetMotionBlockReason::NotRequested;
    } else if (!sceneHasPuppet) {
        result.blockReason = TemporalPuppetMotionBlockReason::NoPuppetContent;
    } else if (!temporalCoreAvailable) {
        result.blockReason =
            TemporalPuppetMotionBlockReason::TemporalCoreUnavailable;
    } else if (!temporalHistoryAvailable) {
        result.blockReason =
            TemporalPuppetMotionBlockReason::TemporalHistoryUnavailable;
    } else if (sceneHasVideo) {
        result.blockReason = TemporalPuppetMotionBlockReason::VideoPresent;
    } else if (dedicatedRequest && !globalShaderMotionRequest &&
               !dedicatedSceneCompatible) {
        result.blockReason =
            TemporalPuppetMotionBlockReason::CompetingMotionPresent;
    } else {
        result.active = true;
        result.blockReason = TemporalPuppetMotionBlockReason::None;
    }
    return result;
}

// Authored once per real render by SceneRenderer.  "candidate" is a visible
// Puppet object that reached the final render graph; poseReady proves that both
// current and previous bind-relative bone arrays match the same vertex stream;
// encoded proves that its analytic field reached the central temporal motion
// target (directly or through a compose/local-motion copy).  FI-only display
// ticks never mutate this observation.
struct TemporalPuppetMotionFrameObservation {
    bool providerActive = false;
    bool observationComplete = false;
    bool shaderMotionUnsupported = false;
    std::uint32_t candidateObjects = 0;
    std::uint32_t poseReadyObjects = 0;
    std::uint32_t encodedObjects = 0;

    [[nodiscard]] constexpr bool representable() const noexcept {
        return providerActive && observationComplete &&
               !shaderMotionUnsupported &&
               poseReadyObjects == candidateObjects &&
               encodedObjects == candidateObjects;
    }

    [[nodiscard]] constexpr bool requiresHistoryDiscard() const noexcept {
        return providerActive && !representable();
    }
};

[[nodiscard]] constexpr bool temporalPuppetMotionRepresentableForFi(
    const TemporalPuppetMotionProviderPlan& currentPlan,
    const TemporalPuppetMotionFrameObservation& previousRealFrame,
    bool fiAfterTemporalUpscale,
    bool displayMotionBridgeAvailable) noexcept {
    return currentPlan.active && previousRealFrame.representable() &&
           fiAfterTemporalUpscale && displayMotionBridgeAvailable;
}

[[nodiscard]] constexpr const char* temporalPuppetMotionBlockReasonName(
    TemporalPuppetMotionBlockReason reason) noexcept {
    switch (reason) {
        case TemporalPuppetMotionBlockReason::None: return "none";
        case TemporalPuppetMotionBlockReason::NotRequested:
            return "not_requested";
        case TemporalPuppetMotionBlockReason::NoPuppetContent:
            return "no_puppet_content";
        case TemporalPuppetMotionBlockReason::TemporalCoreUnavailable:
            return "temporal_core_unavailable";
        case TemporalPuppetMotionBlockReason::TemporalHistoryUnavailable:
            return "temporal_history_unavailable";
        case TemporalPuppetMotionBlockReason::VideoPresent:
            return "video_present";
        case TemporalPuppetMotionBlockReason::CompetingMotionPresent:
            return "competing_motion_present";
    }
    return "unknown";
}

} // namespace Metal
