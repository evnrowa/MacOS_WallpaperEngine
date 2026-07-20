// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace Metal {

struct TemporalMotionPoint2D {
    float x = 0.0f;
    float y = 0.0f;

    bool operator==(const TemporalMotionPoint2D&) const = default;
};

// A history epoch starts at a seed frame and contains only real frames that
// may be connected continuously. Reasons are flags because resize/route/
// suspension changes can coalesce before the next real render.
enum class TemporalHistoryInvalidationReason : std::uint32_t {
    None = 0,
    FirstFrame = 1u << 0,
    TimeGap = 1u << 1,
    NonMonotonicPresentation = 1u << 2,
    InvalidSample = 1u << 3,
    Resize = 1u << 4,
    Reanchor = 1u << 5,
    WallpaperChange = 1u << 6,
    RouteChange = 1u << 7,
    UnsupportedMotion = 1u << 8,
    ParticleDiscontinuity = 1u << 9,
    Manual = 1u << 10,
    MemoryPressure = 1u << 11,
    SceneTimeDiscontinuity = 1u << 12,
    ObjectDiscontinuity = 1u << 13,
    PuppetDiscontinuity = 1u << 14,
    StaticShortcutExit = 1u << 15,
};

constexpr TemporalHistoryInvalidationReason operator|(
    TemporalHistoryInvalidationReason lhs,
    TemporalHistoryInvalidationReason rhs) {
    return static_cast<TemporalHistoryInvalidationReason>(
        static_cast<std::uint32_t>(lhs) |
        static_cast<std::uint32_t>(rhs));
}

constexpr TemporalHistoryInvalidationReason& operator|=(
    TemporalHistoryInvalidationReason& lhs,
    TemporalHistoryInvalidationReason rhs) {
    lhs = lhs | rhs;
    return lhs;
}

constexpr bool temporalHistoryHasInvalidationReason(
    TemporalHistoryInvalidationReason reasons,
    TemporalHistoryInvalidationReason reason) {
    return (static_cast<std::uint32_t>(reasons) &
            static_cast<std::uint32_t>(reason)) != 0u;
}

inline const char* temporalHistoryInvalidationReasonName(
    TemporalHistoryInvalidationReason reason) {
    switch (reason) {
        case TemporalHistoryInvalidationReason::None: return "none";
        case TemporalHistoryInvalidationReason::FirstFrame: return "first-frame";
        case TemporalHistoryInvalidationReason::TimeGap: return "time-gap";
        case TemporalHistoryInvalidationReason::NonMonotonicPresentation:
            return "non-monotonic-presentation";
        case TemporalHistoryInvalidationReason::InvalidSample: return "invalid-sample";
        case TemporalHistoryInvalidationReason::Resize: return "resize";
        case TemporalHistoryInvalidationReason::Reanchor: return "re-anchor";
        case TemporalHistoryInvalidationReason::WallpaperChange: return "wallpaper-change";
        case TemporalHistoryInvalidationReason::RouteChange: return "route-change";
        case TemporalHistoryInvalidationReason::UnsupportedMotion:
            return "unsupported-motion";
        case TemporalHistoryInvalidationReason::ParticleDiscontinuity:
            return "particle-discontinuity";
        case TemporalHistoryInvalidationReason::Manual: return "manual";
        case TemporalHistoryInvalidationReason::MemoryPressure: return "memory-pressure";
        case TemporalHistoryInvalidationReason::SceneTimeDiscontinuity:
            return "scene-time-discontinuity";
        case TemporalHistoryInvalidationReason::ObjectDiscontinuity:
            return "object-discontinuity";
        case TemporalHistoryInvalidationReason::PuppetDiscontinuity:
            return "puppet-discontinuity";
        case TemporalHistoryInvalidationReason::StaticShortcutExit:
            return "static-shortcut-exit";
    }
    return "multiple";
}

// Zero motion is represented by Valid plus a zero vector. Unknown means no
// trustworthy provider covers the source. DiscardHistory is stronger: the
// previous history must not be sampled for this interval.
enum class TemporalMotionValidity : std::uint8_t {
    DiscardHistory = 0,
    Valid,
    Unknown,
};

inline const char* temporalMotionValidityName(TemporalMotionValidity validity) {
    switch (validity) {
        case TemporalMotionValidity::Valid: return "valid";
        case TemporalMotionValidity::Unknown: return "unknown";
        case TemporalMotionValidity::DiscardHistory: return "discard-history";
    }
    return "discard-history";
}

enum class TemporalMotionSource : std::uint8_t {
    GlobalParallax = 0,
    ObjectTransform,
    Puppet,
    ShaderDomain,
    Particle,
    // Content rendered after upscale/FI is deliberately absent from the base
    // history.  Recording it separately prevents "not in history" from being
    // misreported as either valid zero motion or an unknown provider.
    LateOverlay,
    Unknown,
    Count,
};

constexpr std::size_t kTemporalMotionSourceCount =
    static_cast<std::size_t>(TemporalMotionSource::Count);
static_assert(kTemporalMotionSourceCount <= 32,
              "TemporalMotionCoverage source masks are 32-bit");

constexpr std::uint32_t temporalMotionSourceBit(TemporalMotionSource source) {
    const auto index = static_cast<std::uint8_t>(source);
    return index < static_cast<std::uint8_t>(TemporalMotionSource::Count)
        ? (1u << index)
        : 0u;
}

inline const char* temporalMotionSourceName(TemporalMotionSource source) {
    switch (source) {
        case TemporalMotionSource::GlobalParallax: return "global-parallax";
        case TemporalMotionSource::ObjectTransform: return "object-transform";
        case TemporalMotionSource::Puppet: return "puppet";
        case TemporalMotionSource::ShaderDomain: return "shader-domain";
        case TemporalMotionSource::Particle: return "particle";
        case TemporalMotionSource::LateOverlay: return "late-overlay";
        case TemporalMotionSource::Unknown: return "unknown";
        case TemporalMotionSource::Count: break;
    }
    return "unknown";
}

// Fixed-size, allocation-free coverage ledger. itemCounts describe source
// instances (objects, puppets, particle systems, or one global domain).
// pixelSampleCounts are optional estimates and may remain zero until a motion
// provider owns exact geometry. Each source keeps its strongest observed
// disposition: discard > unknown > valid.
struct TemporalMotionCoverage {
    std::uint32_t validSourceMask = 0;
    std::uint32_t unknownSourceMask = 0;
    std::uint32_t discardSourceMask = 0;
    std::array<std::uint32_t, kTemporalMotionSourceCount> itemCounts{};
    std::array<std::uint64_t, kTemporalMotionSourceCount> pixelSampleCounts{};

    void note(TemporalMotionSource source,
              TemporalMotionValidity validity,
              std::uint32_t itemCount = 1,
              std::uint64_t pixelSamples = 0) {
        const std::size_t index = static_cast<std::size_t>(source);
        if (index >= kTemporalMotionSourceCount) return;

        itemCounts[index] = saturatingAdd(itemCounts[index], itemCount);
        pixelSampleCounts[index] =
            saturatingAdd(pixelSampleCounts[index], pixelSamples);

        const std::uint32_t bit = temporalMotionSourceBit(source);
        switch (validity) {
            case TemporalMotionValidity::DiscardHistory:
                validSourceMask &= ~bit;
                unknownSourceMask &= ~bit;
                discardSourceMask |= bit;
                break;
            case TemporalMotionValidity::Unknown:
                if ((discardSourceMask & bit) == 0u) {
                    validSourceMask &= ~bit;
                    unknownSourceMask |= bit;
                }
                break;
            case TemporalMotionValidity::Valid:
                if (((unknownSourceMask | discardSourceMask) & bit) == 0u) {
                    validSourceMask |= bit;
                }
                break;
        }
    }

    std::uint32_t sourceItemCount(TemporalMotionSource source) const {
        const std::size_t index = static_cast<std::size_t>(source);
        return index < kTemporalMotionSourceCount ? itemCounts[index] : 0u;
    }

    std::uint64_t sourcePixelSamples(TemporalMotionSource source) const {
        const std::size_t index = static_cast<std::size_t>(source);
        return index < kTemporalMotionSourceCount
            ? pixelSampleCounts[index]
            : 0u;
    }

    std::uint64_t totalItems() const {
        std::uint64_t result = 0;
        for (const std::uint32_t count : itemCounts) {
            result = saturatingAdd(result, static_cast<std::uint64_t>(count));
        }
        return result;
    }

    std::uint64_t totalPixelSamples() const {
        std::uint64_t result = 0;
        for (const std::uint64_t count : pixelSampleCounts) {
            result = saturatingAdd(result, count);
        }
        return result;
    }

    TemporalMotionValidity aggregateValidity() const {
        if (discardSourceMask != 0u) {
            return TemporalMotionValidity::DiscardHistory;
        }
        if (unknownSourceMask != 0u) {
            return TemporalMotionValidity::Unknown;
        }
        return TemporalMotionValidity::Valid;
    }

    bool operator==(const TemporalMotionCoverage&) const = default;

  private:
    template <typename T>
    static T saturatingAdd(T lhs, T rhs) {
        const T maximum = std::numeric_limits<T>::max();
        return rhs > maximum - lhs ? maximum : static_cast<T>(lhs + rhs);
    }
};

// Render backends reduce scene-specific data to this allocation-free summary.
// The pure classifier below makes the validity policy independently testable
// without importing SceneRuntime or Metal objects into contract tests.
struct TemporalMotionSourceSummary {
    bool temporalMotionConsumersActive = false;
    bool globalParallaxPresent = false;
    std::uint32_t objectTransformCandidates = 0;
    TemporalMotionValidity objectTransformValidity =
        TemporalMotionValidity::Unknown;
    std::uint64_t objectTransformPixelSamples = 0;
    std::uint32_t puppetCandidates = 0;
    TemporalMotionValidity puppetValidity =
        TemporalMotionValidity::Unknown;
    bool shaderDomainPresent = false;
    bool shaderMotionActive = false;
    bool shaderMotionUnsupported = false;
    std::uint32_t particleSystems = 0;
    TemporalMotionValidity particleValidity =
        TemporalMotionValidity::Unknown;
    std::uint32_t lateOverlayParticleSystems = 0;
    bool unclassifiedRuntimeMotion = false;
};

inline TemporalMotionCoverage classifyTemporalMotionSources(
    const TemporalMotionSourceSummary& summary) {
    TemporalMotionCoverage coverage;
    if (!summary.temporalMotionConsumersActive) return coverage;

    if (summary.globalParallaxPresent) {
        coverage.note(TemporalMotionSource::GlobalParallax,
                      TemporalMotionValidity::Valid);
    }
    if (summary.objectTransformCandidates != 0) {
        coverage.note(TemporalMotionSource::ObjectTransform,
                      summary.objectTransformValidity,
                      summary.objectTransformCandidates,
                      summary.objectTransformPixelSamples);
    }
    if (summary.puppetCandidates != 0) {
        coverage.note(TemporalMotionSource::Puppet,
                      summary.puppetValidity,
                      summary.puppetCandidates);
    }
    if (summary.shaderDomainPresent) {
        const TemporalMotionValidity shaderValidity =
            summary.shaderMotionUnsupported
                ? TemporalMotionValidity::DiscardHistory
                : (summary.shaderMotionActive
                       ? TemporalMotionValidity::Valid
                       : TemporalMotionValidity::Unknown);
        coverage.note(TemporalMotionSource::ShaderDomain, shaderValidity);
    }
    if (summary.particleSystems != 0) {
        coverage.note(TemporalMotionSource::Particle,
                      summary.particleValidity,
                      summary.particleSystems);
    }
    if (summary.lateOverlayParticleSystems != 0) {
        coverage.note(TemporalMotionSource::LateOverlay,
                      TemporalMotionValidity::Valid,
                      summary.lateOverlayParticleSystems);
    }
    if (summary.unclassifiedRuntimeMotion) {
        coverage.note(TemporalMotionSource::Unknown,
                      TemporalMotionValidity::Unknown);
    }
    return coverage;
}

// Resolution-independent motion for one interval between two real renders.
// Temporal MetalFX and FI consume the same retained plan even when FI-only
// display ticks occur between those renders. Pixel conversion remains at each
// destination, so the plan does not retain duplicate dense motion fields.
struct TemporalMotionPlan {
    std::uint64_t previousRealFrameId = 0;
    std::uint64_t currentRealFrameId = 0;
    std::uint64_t historyEpoch = 0;
    TemporalHistoryInvalidationReason invalidationReasons =
        TemporalHistoryInvalidationReason::FirstFrame;
    TemporalMotionValidity intervalValidity =
        TemporalMotionValidity::DiscardHistory;
    bool hasPreviousRealFrame = false;
    double previousPresentationTimeSeconds = 0.0;
    double currentPresentationTimeSeconds = 0.0;
    double presentationDeltaSeconds = 0.0;
    double previousSceneTimeSeconds = 0.0;
    double currentSceneTimeSeconds = 0.0;
    double sceneDeltaSeconds = 0.0;
    TemporalMotionPoint2D previousParallax{};
    TemporalMotionPoint2D currentParallax{};
    TemporalMotionPoint2D parallaxDelta{};
    TemporalMotionCoverage coverage{};

    TemporalMotionValidity effectiveValidity() const {
        if (intervalValidity == TemporalMotionValidity::DiscardHistory ||
            coverage.aggregateValidity() ==
                TemporalMotionValidity::DiscardHistory) {
            return TemporalMotionValidity::DiscardHistory;
        }
        if (intervalValidity == TemporalMotionValidity::Unknown ||
            coverage.aggregateValidity() == TemporalMotionValidity::Unknown) {
            return TemporalMotionValidity::Unknown;
        }
        return TemporalMotionValidity::Valid;
    }

    bool requiresHistoryDiscard() const {
        return effectiveValidity() == TemporalMotionValidity::DiscardHistory;
    }
};

// Trace keys deliberately omit realFrameId, time, and per-frame pixel-area
// estimates. Consequently animated scale/rotation does not emit a line every
// frame; only epoch, invalidation, route, masks, or item counts do.
struct TemporalMotionCoverageTraceKey {
    std::uint32_t validSourceMask = 0;
    std::uint32_t unknownSourceMask = 0;
    std::uint32_t discardSourceMask = 0;
    std::array<std::uint32_t, kTemporalMotionSourceCount> itemCounts{};

    bool operator==(const TemporalMotionCoverageTraceKey&) const = default;
};

struct TemporalMotionTraceKey {
    std::uint64_t historyEpoch = 0;
    TemporalHistoryInvalidationReason invalidationReasons =
        TemporalHistoryInvalidationReason::None;
    TemporalMotionValidity intervalValidity =
        TemporalMotionValidity::DiscardHistory;
    TemporalMotionCoverageTraceKey coverage{};
    bool temporalActive = false;
    bool frameInterpolationActive = false;

    bool operator==(const TemporalMotionTraceKey&) const = default;
};

inline TemporalMotionTraceKey makeTemporalMotionTraceKey(
    const TemporalMotionPlan& plan,
    bool temporalActive,
    bool frameInterpolationActive) {
    return {
        .historyEpoch = plan.historyEpoch,
        .invalidationReasons = plan.invalidationReasons,
        .intervalValidity = plan.intervalValidity,
        .coverage = {
            .validSourceMask = plan.coverage.validSourceMask,
            .unknownSourceMask = plan.coverage.unknownSourceMask,
            .discardSourceMask = plan.coverage.discardSourceMask,
            .itemCounts = plan.coverage.itemCounts,
        },
        .temporalActive = temporalActive,
        .frameInterpolationActive = frameInterpolationActive,
    };
}

// Render-thread-only history. advance() is called exactly once after each real
// scene render, never on an FI-only display tick. Invalid/non-monotonic/large
// gaps fail closed by starting a new epoch and seeding zero interval motion.
class TemporalMotionHistory {
  public:
    static constexpr double kMaximumContinuousDeltaSeconds = 0.25;

    TemporalMotionPlan reset(
        TemporalHistoryInvalidationReason reason =
            TemporalHistoryInvalidationReason::Manual) {
        if (reason == TemporalHistoryInvalidationReason::None) {
            reason = TemporalHistoryInvalidationReason::Manual;
        }
        if (m_hasSample) incrementEpoch();
        m_hasSample = false;
        m_pendingReasons |= reason;

        TemporalMotionPlan plan;
        plan.previousRealFrameId = m_realFrameCounter;
        plan.currentRealFrameId = m_realFrameCounter;
        plan.historyEpoch = m_historyEpoch;
        plan.invalidationReasons = m_pendingReasons;
        plan.intervalValidity = TemporalMotionValidity::DiscardHistory;
        plan.previousPresentationTimeSeconds = m_presentationTimeSeconds;
        plan.currentPresentationTimeSeconds = m_presentationTimeSeconds;
        plan.previousSceneTimeSeconds = m_sceneTimeSeconds;
        plan.currentSceneTimeSeconds = m_sceneTimeSeconds;
        plan.previousParallax = m_parallax;
        plan.currentParallax = m_parallax;
        return plan;
    }

    TemporalMotionPlan advance(double presentationTimeSeconds,
                               double sceneTimeSeconds,
                               TemporalMotionPoint2D parallax) {
        TemporalMotionPlan plan;
        plan.currentRealFrameId = nextRealFrameId();
        plan.previousRealFrameId = plan.currentRealFrameId;
        plan.historyEpoch = m_historyEpoch;
        plan.currentPresentationTimeSeconds = presentationTimeSeconds;
        plan.currentSceneTimeSeconds = sceneTimeSeconds;
        plan.currentParallax = parallax;
        plan.previousPresentationTimeSeconds = presentationTimeSeconds;
        plan.previousSceneTimeSeconds = sceneTimeSeconds;
        plan.previousParallax = parallax;

        const bool finite = std::isfinite(presentationTimeSeconds) &&
                            std::isfinite(sceneTimeSeconds) &&
                            std::isfinite(parallax.x) &&
                            std::isfinite(parallax.y);
        if (!finite) {
            if (m_hasSample) incrementEpoch();
            m_hasSample = false;
            plan.historyEpoch = m_historyEpoch;
            plan.invalidationReasons =
                m_pendingReasons |
                TemporalHistoryInvalidationReason::InvalidSample;
            plan.intervalValidity = TemporalMotionValidity::DiscardHistory;
            m_pendingReasons = TemporalHistoryInvalidationReason::FirstFrame;
            return plan;
        }

        if (!m_hasSample) {
            plan.invalidationReasons =
                m_pendingReasons == TemporalHistoryInvalidationReason::None
                    ? TemporalHistoryInvalidationReason::FirstFrame
                    : m_pendingReasons;
            plan.intervalValidity = TemporalMotionValidity::DiscardHistory;
            m_pendingReasons = TemporalHistoryInvalidationReason::None;
            seedCurrent(plan.currentRealFrameId,
                        presentationTimeSeconds,
                        sceneTimeSeconds,
                        parallax);
            return plan;
        }

        const double presentationDelta =
            presentationTimeSeconds - m_presentationTimeSeconds;
        const double sceneDelta = sceneTimeSeconds - m_sceneTimeSeconds;
        TemporalHistoryInvalidationReason discontinuity =
            TemporalHistoryInvalidationReason::None;
        if (!(presentationDelta > 0.0)) {
            discontinuity =
                TemporalHistoryInvalidationReason::NonMonotonicPresentation;
        } else if (presentationDelta > kMaximumContinuousDeltaSeconds) {
            discontinuity = TemporalHistoryInvalidationReason::TimeGap;
        } else if (sceneDelta < 0.0 ||
                   sceneDelta > kMaximumContinuousDeltaSeconds) {
            discontinuity =
                TemporalHistoryInvalidationReason::SceneTimeDiscontinuity;
        }

        if (discontinuity != TemporalHistoryInvalidationReason::None) {
            incrementEpoch();
            plan.historyEpoch = m_historyEpoch;
            plan.invalidationReasons = discontinuity;
            plan.intervalValidity = TemporalMotionValidity::DiscardHistory;
            seedCurrent(plan.currentRealFrameId,
                        presentationTimeSeconds,
                        sceneTimeSeconds,
                        parallax);
            return plan;
        }

        plan.previousRealFrameId = m_sampleRealFrameId;
        plan.hasPreviousRealFrame = true;
        plan.invalidationReasons = TemporalHistoryInvalidationReason::None;
        plan.intervalValidity = TemporalMotionValidity::Valid;
        plan.previousPresentationTimeSeconds = m_presentationTimeSeconds;
        plan.presentationDeltaSeconds = presentationDelta;
        plan.previousSceneTimeSeconds = m_sceneTimeSeconds;
        plan.sceneDeltaSeconds = sceneDelta;
        plan.previousParallax = m_parallax;
        plan.parallaxDelta = {
            parallax.x - m_parallax.x,
            parallax.y - m_parallax.y,
        };
        seedCurrent(plan.currentRealFrameId,
                    presentationTimeSeconds,
                    sceneTimeSeconds,
                    parallax);
        return plan;
    }

    // Converts the just-advanced current real frame into a fresh seed. This is
    // used when render-time evidence (for example an unsupported shader-motion
    // path) is only known after the color frame exists. The current sample is
    // retained as the next interval's valid previous frame, while consumers of
    // this plan must discard older history.
    bool reseedCurrent(
        TemporalMotionPlan& plan,
        TemporalHistoryInvalidationReason reason) {
        if (!m_hasSample ||
            plan.currentRealFrameId == 0 ||
            plan.currentRealFrameId != m_sampleRealFrameId ||
            reason == TemporalHistoryInvalidationReason::None) {
            return false;
        }
        if (plan.hasPreviousRealFrame &&
            plan.intervalValidity != TemporalMotionValidity::DiscardHistory) {
            incrementEpoch();
        }
        plan.historyEpoch = m_historyEpoch;
        plan.invalidationReasons |= reason;
        plan.intervalValidity = TemporalMotionValidity::DiscardHistory;
        plan.hasPreviousRealFrame = false;
        plan.previousRealFrameId = plan.currentRealFrameId;
        plan.previousPresentationTimeSeconds =
            plan.currentPresentationTimeSeconds;
        plan.presentationDeltaSeconds = 0.0;
        plan.previousSceneTimeSeconds = plan.currentSceneTimeSeconds;
        plan.sceneDeltaSeconds = 0.0;
        plan.previousParallax = plan.currentParallax;
        plan.parallaxDelta = {};
        return true;
    }

    std::uint64_t historyEpoch() const { return m_historyEpoch; }
    std::uint64_t currentRealFrameId() const { return m_realFrameCounter; }

  private:
    void incrementEpoch() {
        if (m_historyEpoch != std::numeric_limits<std::uint64_t>::max()) {
            ++m_historyEpoch;
        }
    }

    std::uint64_t nextRealFrameId() {
        if (m_realFrameCounter != std::numeric_limits<std::uint64_t>::max()) {
            ++m_realFrameCounter;
        }
        return m_realFrameCounter;
    }

    void seedCurrent(std::uint64_t realFrameId,
                     double presentationTimeSeconds,
                     double sceneTimeSeconds,
                     TemporalMotionPoint2D parallax) {
        m_hasSample = true;
        m_sampleRealFrameId = realFrameId;
        m_presentationTimeSeconds = presentationTimeSeconds;
        m_sceneTimeSeconds = sceneTimeSeconds;
        m_parallax = parallax;
    }

    bool m_hasSample = false;
    std::uint64_t m_realFrameCounter = 0;
    std::uint64_t m_sampleRealFrameId = 0;
    std::uint64_t m_historyEpoch = 1;
    TemporalHistoryInvalidationReason m_pendingReasons =
        TemporalHistoryInvalidationReason::FirstFrame;
    double m_presentationTimeSeconds = 0.0;
    double m_sceneTimeSeconds = 0.0;
    TemporalMotionPoint2D m_parallax{};
};

} // namespace Metal
