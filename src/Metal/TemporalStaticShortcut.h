// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "Metal/TemporalJitter.h"

namespace Metal {

// Fail-closed admission reasons for re-presenting a retained Temporal result
// without evaluating SceneRuntime or encoding MetalFX again. Scene facts are
// structural: a source that can autonomously change later remains blocked even
// if its last two rendered frames happened to be identical.
enum class TemporalStaticShortcutBlocker : std::uint32_t {
    None = 0,
    Disabled = 1u << 0,
    TemporalUnavailable = 1u << 1,
    JitterUnavailable = 1u << 2,
    RetainedOutputUnavailable = 1u << 3,
    SceneVideo = 1u << 4,
    SceneAudio = 1u << 5,
    SceneParticles = 1u << 6,
    ScenePuppet = 1u << 7,
    SceneModels = 1u << 8,
    SceneShaderDynamics = 1u << 9,
    SceneScripts = 1u << 10,
    SceneAnimation = 1u << 11,
    SceneAnimatedTexture = 1u << 12,
    PendingInteraction = 1u << 13,
    DynamicResolution = 1u << 14,
    Calibration = 1u << 15,
    ExactMotionProviderUnavailable = 1u << 16,
    MotionEvidenceUnavailable = 1u << 17,
    InvalidHistory = 1u << 18,
    InvalidMotion = 1u << 19,
    ExternalRevision = 1u << 20,
    HistoryEpoch = 1u << 21,
    RouteChanged = 1u << 22,
};

using TemporalStaticShortcutBlockerMask = std::uint32_t;

[[nodiscard]] constexpr TemporalStaticShortcutBlockerMask
staticShortcutBlockerBit(TemporalStaticShortcutBlocker blocker) noexcept {
    return static_cast<TemporalStaticShortcutBlockerMask>(blocker);
}

constexpr TemporalStaticShortcutBlockerMask& operator|=(
    TemporalStaticShortcutBlockerMask& mask,
    TemporalStaticShortcutBlocker blocker) noexcept {
    mask |= staticShortcutBlockerBit(blocker);
    return mask;
}

[[nodiscard]] inline const char* temporalStaticShortcutBlockerName(
    TemporalStaticShortcutBlockerMask mask) noexcept {
    if (mask == 0u) return "none";
    constexpr TemporalStaticShortcutBlocker kOrdered[] = {
        TemporalStaticShortcutBlocker::Disabled,
        TemporalStaticShortcutBlocker::TemporalUnavailable,
        TemporalStaticShortcutBlocker::JitterUnavailable,
        TemporalStaticShortcutBlocker::RetainedOutputUnavailable,
        TemporalStaticShortcutBlocker::SceneVideo,
        TemporalStaticShortcutBlocker::SceneAudio,
        TemporalStaticShortcutBlocker::SceneParticles,
        TemporalStaticShortcutBlocker::ScenePuppet,
        TemporalStaticShortcutBlocker::SceneModels,
        TemporalStaticShortcutBlocker::SceneShaderDynamics,
        TemporalStaticShortcutBlocker::SceneScripts,
        TemporalStaticShortcutBlocker::SceneAnimation,
        TemporalStaticShortcutBlocker::SceneAnimatedTexture,
        TemporalStaticShortcutBlocker::PendingInteraction,
        TemporalStaticShortcutBlocker::DynamicResolution,
        TemporalStaticShortcutBlocker::Calibration,
        TemporalStaticShortcutBlocker::ExactMotionProviderUnavailable,
        TemporalStaticShortcutBlocker::MotionEvidenceUnavailable,
        TemporalStaticShortcutBlocker::InvalidHistory,
        TemporalStaticShortcutBlocker::InvalidMotion,
        TemporalStaticShortcutBlocker::ExternalRevision,
        TemporalStaticShortcutBlocker::HistoryEpoch,
        TemporalStaticShortcutBlocker::RouteChanged,
    };
    constexpr const char* kNames[] = {
        "disabled", "temporal-unavailable", "jitter-unavailable",
        "retained-output-unavailable", "scene-video", "scene-audio",
        "scene-particles", "scene-puppet", "scene-models",
        "scene-shader-dynamics", "scene-scripts", "scene-animation",
        "scene-animated-texture", "pending-interaction",
        "dynamic-resolution", "calibration",
        "exact-motion-provider-unavailable", "motion-evidence-unavailable",
        "invalid-history", "invalid-motion", "external-revision",
        "history-epoch", "route-changed",
    };
    static_assert(sizeof(kOrdered) / sizeof(kOrdered[0]) ==
                  sizeof(kNames) / sizeof(kNames[0]));
    for (std::size_t index = 0;
         index < sizeof(kOrdered) / sizeof(kOrdered[0]); ++index) {
        if ((mask & staticShortcutBlockerBit(kOrdered[index])) != 0u) {
            return kNames[index];
        }
    }
    return "unknown";
}

struct TemporalStaticSceneFacts {
    bool hasVideo = false;
    bool hasAudio = false;
    bool hasParticles = false;
    bool hasPuppet = false;
    bool hasModels = false;
    bool hasShaderDynamics = false;
    bool hasScripts = false;
    bool hasAnimation = false;
    bool hasAnimatedTexture = false;
};

[[nodiscard]] constexpr TemporalStaticShortcutBlockerMask
classifyTemporalStaticScene(const TemporalStaticSceneFacts& facts) noexcept {
    TemporalStaticShortcutBlockerMask mask = 0u;
    if (facts.hasVideo) mask |= TemporalStaticShortcutBlocker::SceneVideo;
    if (facts.hasAudio) mask |= TemporalStaticShortcutBlocker::SceneAudio;
    if (facts.hasParticles) mask |= TemporalStaticShortcutBlocker::SceneParticles;
    if (facts.hasPuppet) mask |= TemporalStaticShortcutBlocker::ScenePuppet;
    if (facts.hasModels) mask |= TemporalStaticShortcutBlocker::SceneModels;
    if (facts.hasShaderDynamics) {
        mask |= TemporalStaticShortcutBlocker::SceneShaderDynamics;
    }
    if (facts.hasScripts) mask |= TemporalStaticShortcutBlocker::SceneScripts;
    if (facts.hasAnimation) {
        mask |= TemporalStaticShortcutBlocker::SceneAnimation;
    }
    if (facts.hasAnimatedTexture) {
        mask |= TemporalStaticShortcutBlocker::SceneAnimatedTexture;
    }
    return mask;
}

enum class TemporalStaticRetainedRoute : std::uint8_t {
    None = 0,
    TemporalOutput,
    FrameInterpolationCurrent,
};

struct TemporalStaticShortcutPreflight {
    TemporalStaticShortcutBlockerMask blockerMask = 0u;
    std::uint64_t historyEpoch = 0;
    std::uint64_t externalRevision = 0;
    TemporalStaticRetainedRoute retainedRoute =
        TemporalStaticRetainedRoute::None;
};

struct TemporalStaticShortcutDecision {
    bool reuseRetainedOutput = false;
    bool exited = false;
    TemporalStaticShortcutBlockerMask reasonMask = 0u;
};

struct TemporalStaticShortcutObservation {
    // Permanent/current blockers such as unsupported scene sources, disabled
    // route, unavailable retained output, or a pending pointer edge.
    TemporalStaticShortcutBlockerMask blockerMask = 0u;
    bool historyReady = false;
    bool motionEvidenceReady = false;
    double maxMotionPixels = 0.0;
    double motionEpsilonPixels = 0.01;
    std::uint32_t jitterPhase = 0;
    std::uint64_t historyEpoch = 0;
    std::uint64_t externalRevision = 0;
    TemporalStaticRetainedRoute retainedRoute =
        TemporalStaticRetainedRoute::None;
};

struct TemporalStaticShortcutObservationResult {
    bool entered = false;
    bool wantsMoreFrames = false;
    std::uint32_t phaseMask = 0u;
    TemporalStaticShortcutBlockerMask reasonMask = 0u;
};

// Render-thread state machine. It admits a retained output only after all eight
// jitter phases have been rendered with valid history, exact zero-motion
// evidence, one stable external revision, one history epoch, and one output
// route. Any autonomous scene source is rejected before convergence starts.
class TemporalStaticShortcutState {
  public:
    static constexpr std::uint32_t kRequiredPhaseMask =
        (1u << TemporalJitterSequence::kPhaseCount) - 1u;

    [[nodiscard]] TemporalStaticShortcutDecision beginTick(
        const TemporalStaticShortcutPreflight& preflight) noexcept {
        if (!m_active) return {};

        TemporalStaticShortcutBlockerMask reason = preflight.blockerMask;
        if (preflight.historyEpoch != m_historyEpoch) {
            reason |= TemporalStaticShortcutBlocker::HistoryEpoch;
        }
        if (preflight.externalRevision != m_externalRevision) {
            reason |= TemporalStaticShortcutBlocker::ExternalRevision;
        }
        if (preflight.retainedRoute != m_retainedRoute) {
            reason |= TemporalStaticShortcutBlocker::RouteChanged;
        }
        if (reason != 0u) {
            resetConvergence();
            m_wantsMoreFrames = preflight.blockerMask == 0u;
            return {
                .reuseRetainedOutput = false,
                .exited = true,
                .reasonMask = reason,
            };
        }
        return {
            .reuseRetainedOutput = true,
            .exited = false,
            .reasonMask = 0u,
        };
    }

    [[nodiscard]] TemporalStaticShortcutObservationResult observeRealFrame(
        const TemporalStaticShortcutObservation& observation) noexcept {
        if (observation.blockerMask != 0u ||
            observation.retainedRoute == TemporalStaticRetainedRoute::None) {
            const auto reason = observation.blockerMask != 0u
                ? observation.blockerMask
                : staticShortcutBlockerBit(
                      TemporalStaticShortcutBlocker::RetainedOutputUnavailable);
            reset();
            return {
                .entered = false,
                .wantsMoreFrames = false,
                .phaseMask = 0u,
                .reasonMask = reason,
            };
        }

        // Base admission is viable. Static scenes that the outer renderer would
        // otherwise stop ticking must keep rendering until history and all
        // jitter phases have had a chance to converge.
        m_wantsMoreFrames = true;

        const bool continuityChanged =
            observation.historyEpoch != m_historyEpoch ||
            observation.externalRevision != m_externalRevision ||
            observation.retainedRoute != m_retainedRoute;
        if (continuityChanged) resetConvergence();
        m_historyEpoch = observation.historyEpoch;
        m_externalRevision = observation.externalRevision;
        m_retainedRoute = observation.retainedRoute;

        if (!observation.historyReady) {
            m_phaseMask = 0u;
            return {
                .wantsMoreFrames = true,
                .phaseMask = 0u,
                .reasonMask = staticShortcutBlockerBit(
                    TemporalStaticShortcutBlocker::InvalidHistory),
            };
        }
        if (!observation.motionEvidenceReady) {
            m_phaseMask = 0u;
            return {
                .wantsMoreFrames = true,
                .phaseMask = 0u,
                .reasonMask = staticShortcutBlockerBit(
                    TemporalStaticShortcutBlocker::MotionEvidenceUnavailable),
            };
        }
        if (!std::isfinite(observation.maxMotionPixels) ||
            !std::isfinite(observation.motionEpsilonPixels) ||
            observation.motionEpsilonPixels < 0.0 ||
            observation.maxMotionPixels < 0.0 ||
            observation.maxMotionPixels > observation.motionEpsilonPixels ||
            observation.jitterPhase >= TemporalJitterSequence::kPhaseCount) {
            m_phaseMask = 0u;
            return {
                .wantsMoreFrames = true,
                .phaseMask = 0u,
                .reasonMask = staticShortcutBlockerBit(
                    TemporalStaticShortcutBlocker::InvalidMotion),
            };
        }

        m_phaseMask |= 1u << observation.jitterPhase;
        const bool entered = m_phaseMask == kRequiredPhaseMask;
        if (entered) {
            m_active = true;
            m_wantsMoreFrames = false;
        }
        return {
            .entered = entered,
            .wantsMoreFrames = m_wantsMoreFrames,
            .phaseMask = m_phaseMask,
            .reasonMask = 0u,
        };
    }

    void reset() noexcept {
        resetConvergence();
        m_wantsMoreFrames = false;
        m_historyEpoch = 0;
        m_externalRevision = 0;
        m_retainedRoute = TemporalStaticRetainedRoute::None;
    }

    [[nodiscard]] bool active() const noexcept { return m_active; }
    [[nodiscard]] bool wantsMoreFrames() const noexcept {
        return m_wantsMoreFrames;
    }
    [[nodiscard]] std::uint32_t phaseMask() const noexcept {
        return m_phaseMask;
    }

  private:
    void resetConvergence() noexcept {
        m_active = false;
        m_phaseMask = 0u;
    }

    bool m_active = false;
    bool m_wantsMoreFrames = false;
    std::uint32_t m_phaseMask = 0u;
    std::uint64_t m_historyEpoch = 0;
    std::uint64_t m_externalRevision = 0;
    TemporalStaticRetainedRoute m_retainedRoute =
        TemporalStaticRetainedRoute::None;
};

} // namespace Metal
