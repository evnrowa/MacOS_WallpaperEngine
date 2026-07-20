// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Metal/TemporalMotionPlan.h"
#include "SceneRuntime/SceneObjectMotionGeometry.h"

namespace Metal {

// GPU-neutral vertex contract. The Metal shader rasterizes currentClip and
// interpolates previousClip-currentClip in pixel space. This yields the MetalFX
// convention directly: every current pixel points back to its previous-frame
// location (an object moving down/right by 10 px emits -10,-10).
struct TemporalObjectMotionVertex {
    TemporalMotionPoint2D currentClip{};
    TemporalMotionPoint2D previousClip{};
    TemporalMotionPoint2D coverageUv{};

    bool operator==(const TemporalObjectMotionVertex&) const = default;
};

static_assert(sizeof(TemporalObjectMotionVertex) == sizeof(float) * 6,
              "Object-motion MSL vertex layout must remain six packed floats");

struct TemporalObjectMotionQuad {
    int objectId = -1;
    int sceneIndex = 0;
    std::uint32_t coverageSourceIndex =
        SceneRuntime::kInvalidSceneObjectMotionCoverageSourceIndex;
    float coverageAlphaScale = 1.0f;
    SceneRuntime::SceneObjectMotionCoverageMode coverageMode =
        SceneRuntime::SceneObjectMotionCoverageMode::Alpha;
    // MetalFX consumes non-reversed normalized depth: 0 is near, 1 is far.
    // Ordinary 2D layers do not carry a physical camera-Z value, so the exact
    // provider assigns a strictly ordered painter-rank depth after collecting
    // the complete back-to-front quad list for the real frame.
    float normalizedDepth = 1.0f;
    std::array<TemporalObjectMotionVertex, 6> vertices{};
};

// Current-frame-only depth ownership for the combined shader/Puppet/particle
// route. Unlike TemporalObjectMotionFrame this does not require previous-frame
// correspondence: disocclusion depth describes the color being submitted now.
// A frame is encodeable only when every renderer-observed candidate has exact
// current coverage; otherwise the whole guide fails closed to far.
struct TemporalObjectDepthFrame {
    std::uint32_t candidateCount = 0;
    std::uint32_t validCount = 0;
    std::uint32_t invalidCount = 0;
    std::uint32_t duplicateCount = 0;
    bool observationComplete = false;
    std::vector<TemporalObjectMotionQuad> quads;

    bool hasCompleteCurrentCoverage() const {
        return observationComplete && candidateCount != 0 &&
               validCount == candidateCount && invalidCount == 0 &&
               duplicateCount == 0 &&
               quads.size() == static_cast<std::size_t>(validCount);
    }
};

struct TemporalObjectMotionFrame {
    std::uint64_t previousRealFrameId = 0;
    std::uint64_t currentRealFrameId = 0;
    std::uint64_t historyEpoch = 0;
    TemporalMotionValidity intervalValidity =
        TemporalMotionValidity::DiscardHistory;
    std::uint32_t candidateCount = 0;
    std::uint32_t validCount = 0;
    std::uint32_t unknownCount = 0;
    std::uint32_t discontinuityCount = 0;
    std::uint32_t duplicateCount = 0;
    std::uint64_t pixelSampleCount = 0;
    bool observationComplete = false;
    std::vector<TemporalObjectMotionQuad> quads;

    TemporalMotionValidity aggregateValidity() const {
        if (intervalValidity == TemporalMotionValidity::DiscardHistory ||
            discontinuityCount != 0 || duplicateCount != 0) {
            return TemporalMotionValidity::DiscardHistory;
        }
        if (intervalValidity == TemporalMotionValidity::Unknown ||
            unknownCount != 0 || !observationComplete) {
            return TemporalMotionValidity::Unknown;
        }
        return TemporalMotionValidity::Valid;
    }

    bool requiresHistoryDiscard() const {
        return aggregateValidity() ==
            TemporalMotionValidity::DiscardHistory;
    }

    // The exact quad route replaces the legacy per-object fallback for the
    // whole pass. Do that only when every observed candidate has one exact
    // current-alpha quad; a partial/unknown frame must use the established
    // fallback rather than turning its missing regions into implicit zero MV.
    bool hasCompleteExactCoverage() const {
        return aggregateValidity() == TemporalMotionValidity::Valid &&
               observationComplete && candidateCount != 0 &&
               validCount == candidateCount &&
               quads.size() == static_cast<std::size_t>(validCount);
    }
};

inline TemporalMotionPoint2D temporalObjectMotionPixelVector(
    const TemporalObjectMotionVertex& vertex,
    float targetWidth,
    float targetHeight) {
    const float halfWidth = 0.5f * std::max(targetWidth, 1.0f);
    const float halfHeight = 0.5f * std::max(targetHeight, 1.0f);
    const float currentX = (vertex.currentClip.x + 1.0f) * halfWidth;
    const float previousX = (vertex.previousClip.x + 1.0f) * halfWidth;
    // Metal viewport coordinates are Y-down while clip Y is +1 at the top.
    const float currentY = (1.0f - vertex.currentClip.y) * halfHeight;
    const float previousY = (1.0f - vertex.previousClip.y) * halfHeight;
    return {previousX - currentX, previousY - currentY};
}

inline double temporalObjectMotionMaxMagnitudePixels(
    const TemporalObjectMotionFrame& frame,
    float targetWidth,
    float targetHeight) {
    double maximum = 0.0;
    for (const auto& quad : frame.quads) {
        for (const auto& vertex : quad.vertices) {
            const TemporalMotionPoint2D motion =
                temporalObjectMotionPixelVector(
                    vertex, targetWidth, targetHeight);
            if (!std::isfinite(motion.x) || !std::isfinite(motion.y)) {
                return std::numeric_limits<double>::infinity();
            }
            maximum = std::max(
                maximum,
                std::hypot(static_cast<double>(motion.x),
                           static_cast<double>(motion.y)));
        }
    }
    return maximum;
}

inline float temporalObjectMotionNormalizedDepth(
    std::size_t drawIndex,
    std::size_t drawCount) {
    if (drawCount == 0 || drawIndex >= drawCount) return 1.0f;
    // Leave finite guard bands at both near and far. Later draws are nearer,
    // matching the overwrite order used for color, motion, and alpha holes.
    return 1.0f - static_cast<float>(drawIndex + 1) /
                      static_cast<float>(drawCount + 1);
}

inline float temporalObjectMotionNormalizedSceneDepth(
    int sceneIndex,
    int maximumSceneIndex) {
    if (sceneIndex < 0 || maximumSceneIndex < 0) return 1.0f;
    const int safeMaximum = std::max(sceneIndex, maximumSceneIndex);
    // Scene indices are assigned in back-to-front loader order. Guard bands
    // avoid the exact near/far planes while preserving a stable rank even when
    // a provider is temporarily absent from this frame's candidate vector.
    return 1.0f - static_cast<float>(sceneIndex + 1) /
                      static_cast<float>(safeMaximum + 2);
}

namespace detail {

inline bool finiteObjectMotionGeometry(
    const SceneRuntime::SceneObjectMotionGeometry& geometry) {
    if (geometry.objectId < 0 || geometry.topologyToken == 0 ||
        !std::isfinite(geometry.contentWidth) ||
        !std::isfinite(geometry.contentHeight) ||
        !(geometry.contentWidth > 0.0f) ||
        !(geometry.contentHeight > 0.0f)) {
        return false;
    }
    for (const auto& point : geometry.clipCorners) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y)) return false;
    }
    const auto cross = [](const auto& a, const auto& b, const auto& c) {
        return (b.x - a.x) * (c.y - a.y) -
               (b.y - a.y) * (c.x - a.x);
    };
    const float twiceArea =
        std::abs(cross(geometry.clipCorners[0], geometry.clipCorners[1],
                       geometry.clipCorners[2])) +
        std::abs(cross(geometry.clipCorners[2], geometry.clipCorners[1],
                       geometry.clipCorners[3]));
    return std::isfinite(twiceArea) && twiceArea > 1.0e-10f;
}

inline bool finiteObjectMotionCoverage(
    const SceneRuntime::SceneObjectMotionGeometry& geometry) {
    if (geometry.coverageTopologyToken == 0 ||
        geometry.coverageSourceIndex ==
            SceneRuntime::kInvalidSceneObjectMotionCoverageSourceIndex ||
        !std::isfinite(geometry.coverageAlphaScale) ||
        geometry.coverageAlphaScale < 0.0f ||
        (geometry.coverageMode !=
             SceneRuntime::SceneObjectMotionCoverageMode::Alpha &&
         geometry.coverageMode !=
             SceneRuntime::SceneObjectMotionCoverageMode::Red &&
         geometry.coverageMode !=
             SceneRuntime::SceneObjectMotionCoverageMode::Opaque)) {
        return false;
    }
    for (const auto& point : geometry.coverageUvCorners) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y)) return false;
    }
    const auto cross = [](const auto& a, const auto& b, const auto& c) {
        return (b.x - a.x) * (c.y - a.y) -
               (b.y - a.y) * (c.x - a.x);
    };
    const float twiceArea =
        std::abs(cross(geometry.coverageUvCorners[0],
                       geometry.coverageUvCorners[1],
                       geometry.coverageUvCorners[2])) +
        std::abs(cross(geometry.coverageUvCorners[2],
                       geometry.coverageUvCorners[1],
                       geometry.coverageUvCorners[3]));
    return std::isfinite(twiceArea) && twiceArea > 1.0e-10f;
}

inline bool sameObjectMotionTopology(
    const SceneRuntime::SceneObjectMotionGeometry& previous,
    const SceneRuntime::SceneObjectMotionGeometry& current) {
    constexpr float kExtentTolerance = 1.0e-3f;
    return previous.sceneIndex == current.sceneIndex &&
           previous.topologyToken == current.topologyToken &&
           std::abs(previous.contentWidth - current.contentWidth) <=
               kExtentTolerance &&
           std::abs(previous.contentHeight - current.contentHeight) <=
               kExtentTolerance;
}

inline bool sameObjectMotionCoverageTopology(
    const SceneRuntime::SceneObjectMotionGeometry& previous,
    const SceneRuntime::SceneObjectMotionGeometry& current) {
    if (previous.coverageTopologyToken != current.coverageTopologyToken ||
        previous.coverageMode != current.coverageMode) {
        return false;
    }
    // A changing object-wide alpha creates temporal reveal/hide regions. The
    // current-alpha mask alone cannot prove previous visibility, so warm/fall
    // back instead of claiming exact coverage until a two-endpoint occlusion
    // mask provider exists.
    constexpr float kAlphaTolerance = 1.0e-6f;
    if (std::abs(previous.coverageAlphaScale -
                 current.coverageAlphaScale) > kAlphaTolerance) {
        return false;
    }
    constexpr float kUvTolerance = 1.0e-6f;
    for (std::size_t corner = 0;
         corner < previous.coverageUvCorners.size(); ++corner) {
        if (std::abs(previous.coverageUvCorners[corner].x -
                     current.coverageUvCorners[corner].x) > kUvTolerance ||
            std::abs(previous.coverageUvCorners[corner].y -
                     current.coverageUvCorners[corner].y) > kUvTolerance) {
            return false;
        }
    }
    return true;
}

inline std::uint64_t objectMotionPixelAreaEstimate(
    const SceneRuntime::SceneObjectMotionGeometry& geometry,
    float targetWidth,
    float targetHeight) {
    const auto cross = [](const auto& a, const auto& b, const auto& c) {
        return (b.x - a.x) * (c.y - a.y) -
               (b.y - a.y) * (c.x - a.x);
    };
    const double clipArea = 0.5 * (
        std::abs(static_cast<double>(cross(
            geometry.clipCorners[0], geometry.clipCorners[1],
            geometry.clipCorners[2]))) +
        std::abs(static_cast<double>(cross(
            geometry.clipCorners[2], geometry.clipCorners[1],
            geometry.clipCorners[3]))));
    const double width = std::max(static_cast<double>(targetWidth), 1.0);
    const double height = std::max(static_cast<double>(targetHeight), 1.0);
    const double targetPixels = width * height;
    // Clip space covers [-1,+1]^2, an area of four.
    const double pixels = std::clamp(clipArea * targetPixels * 0.25,
                                     0.0, targetPixels);
    if (!(pixels > 0.0)) return 0;
    if (pixels >= static_cast<double>(
                      std::numeric_limits<std::uint64_t>::max())) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    return static_cast<std::uint64_t>(std::llround(pixels));
}

inline TemporalObjectMotionQuad makeObjectMotionQuad(
    const SceneRuntime::SceneObjectMotionGeometry& previous,
    const SceneRuntime::SceneObjectMotionGeometry& current) {
    TemporalObjectMotionQuad result;
    result.objectId = current.objectId;
    result.sceneIndex = current.sceneIndex;
    result.coverageSourceIndex = current.coverageSourceIndex;
    result.coverageAlphaScale = current.coverageAlphaScale;
    result.coverageMode = current.coverageMode;
    constexpr std::array<std::size_t, 6> kTriangleCorners = {0, 1, 2, 2, 1, 3};
    for (std::size_t vertexIndex = 0;
         vertexIndex < kTriangleCorners.size(); ++vertexIndex) {
        const std::size_t corner = kTriangleCorners[vertexIndex];
        result.vertices[vertexIndex] = {
            .currentClip = {
                current.clipCorners[corner].x,
                current.clipCorners[corner].y,
            },
            .previousClip = {
                previous.clipCorners[corner].x,
                previous.clipCorners[corner].y,
            },
            .coverageUv = {
                current.coverageUvCorners[corner].x,
                current.coverageUvCorners[corner].y,
            },
        };
    }
    return result;
}

} // namespace detail

inline TemporalObjectDepthFrame makeTemporalObjectDepthFrame(
    std::span<const SceneRuntime::SceneObjectMotionGeometry> geometries,
    bool observationComplete,
    int maximumSceneIndex) {
    TemporalObjectDepthFrame frame;
    frame.observationComplete = observationComplete;
    frame.candidateCount = static_cast<std::uint32_t>(std::min<std::size_t>(
        geometries.size(), std::numeric_limits<std::uint32_t>::max()));
    frame.quads.reserve(geometries.size());

    std::unordered_set<int> objectIds;
    objectIds.reserve(geometries.size());
    for (const auto& geometry : geometries) {
        if (!detail::finiteObjectMotionGeometry(geometry) ||
            !detail::finiteObjectMotionCoverage(geometry)) {
            if (frame.invalidCount !=
                std::numeric_limits<std::uint32_t>::max()) {
                ++frame.invalidCount;
            }
            continue;
        }
        if (!objectIds.insert(geometry.objectId).second) {
            if (frame.duplicateCount !=
                std::numeric_limits<std::uint32_t>::max()) {
                ++frame.duplicateCount;
            }
            continue;
        }
        auto quad = detail::makeObjectMotionQuad(geometry, geometry);
        quad.normalizedDepth = temporalObjectMotionNormalizedSceneDepth(
            geometry.sceneIndex, maximumSceneIndex);
        frame.quads.push_back(std::move(quad));
        if (frame.validCount !=
            std::numeric_limits<std::uint32_t>::max()) {
            ++frame.validCount;
        }
    }
    std::stable_sort(
        frame.quads.begin(), frame.quads.end(),
        [](const TemporalObjectMotionQuad& lhs,
           const TemporalObjectMotionQuad& rhs) {
            return lhs.sceneIndex < rhs.sceneIndex;
        });
    return frame;
}

// Render-thread-only sparse history. It stores four clip-space control points
// per visible ordinary object rather than a dense motion texture. FI-only ticks
// retain frame() unchanged and therefore never advance object state.
class TemporalObjectMotionHistory {
  public:
    const TemporalObjectMotionFrame& advance(
        const TemporalMotionPlan& plan,
        std::span<const SceneRuntime::SceneObjectMotionGeometry> geometries,
        float coverageWidth,
        float coverageHeight,
        bool observationComplete = true) {
        beginFrame(plan, geometries.size());
        m_frame.observationComplete = observationComplete;

        for (const auto& geometry : geometries) {
            m_frame.candidateCount = saturatingCount(
                m_frame.candidateCount, 1);
            if (!detail::finiteObjectMotionGeometry(geometry)) {
                m_frame.discontinuityCount = saturatingCount(
                    m_frame.discontinuityCount, 1);
                m_entries.erase(geometry.objectId);
                continue;
            }

            auto [it, inserted] = m_entries.try_emplace(geometry.objectId);
            Entry& entry = it->second;
            if (!inserted &&
                entry.lastObservedRealFrameId == plan.currentRealFrameId) {
                m_frame.duplicateCount = saturatingCount(
                    m_frame.duplicateCount, 1);
                continue;
            }

            const bool hasContinuousPrevious =
                plan.intervalValidity == TemporalMotionValidity::Valid &&
                plan.hasPreviousRealFrame &&
                !inserted &&
                entry.realFrameId == plan.previousRealFrameId &&
                entry.historyEpoch == plan.historyEpoch &&
                detail::sameObjectMotionTopology(entry.geometry, geometry);

            if (hasContinuousPrevious) {
                const bool exactCoverage =
                    detail::finiteObjectMotionCoverage(entry.geometry) &&
                    detail::finiteObjectMotionCoverage(geometry) &&
                    detail::sameObjectMotionCoverageTopology(
                        entry.geometry, geometry);
                if (exactCoverage) {
                    m_frame.quads.push_back(
                        detail::makeObjectMotionQuad(entry.geometry, geometry));
                    m_frame.validCount = saturatingCount(
                        m_frame.validCount, 1);
                    m_frame.pixelSampleCount = saturatingAdd(
                        m_frame.pixelSampleCount,
                        detail::objectMotionPixelAreaEstimate(
                            geometry, coverageWidth, coverageHeight));
                } else {
                    // Geometry is continuous, but this real-frame interval does
                    // not have the same exact final-alpha sampling contract on
                    // both endpoints. Retain it as a seed and report Unknown;
                    // never emit a full-quad vector through transparent holes.
                    m_frame.unknownCount = saturatingCount(
                        m_frame.unknownCount, 1);
                }
            } else if (plan.intervalValidity == TemporalMotionValidity::Valid &&
                       plan.hasPreviousRealFrame) {
                // New, reappearing, resized, or route-changed geometry has no
                // trustworthy previous correspondence. Until a local
                // disocclusion mask exists, fail closed with one global reset.
                m_frame.discontinuityCount = saturatingCount(
                    m_frame.discontinuityCount, 1);
            }

            entry.geometry = geometry;
            entry.realFrameId = plan.currentRealFrameId;
            entry.historyEpoch = plan.historyEpoch;
            entry.lastObservedRealFrameId = plan.currentRealFrameId;
        }

        if (observationComplete &&
            plan.intervalValidity == TemporalMotionValidity::Valid &&
            plan.hasPreviousRealFrame) {
            for (const auto& [objectId, entry] : m_entries) {
                (void)objectId;
                if (entry.realFrameId == plan.previousRealFrameId &&
                    entry.historyEpoch == plan.historyEpoch &&
                    entry.lastObservedRealFrameId !=
                        plan.currentRealFrameId) {
                    m_frame.candidateCount = saturatingCount(
                        m_frame.candidateCount, 1);
                    m_frame.discontinuityCount = saturatingCount(
                        m_frame.discontinuityCount, 1);
                }
            }
        }

        for (std::size_t drawIndex = 0;
             drawIndex < m_frame.quads.size(); ++drawIndex) {
            m_frame.quads[drawIndex].normalizedDepth =
                temporalObjectMotionNormalizedDepth(
                    drawIndex, m_frame.quads.size());
        }

        pruneOldEntries(plan.currentRealFrameId);
        return m_frame;
    }

    // TemporalMotionHistory::reseedCurrent() increments the shared epoch after
    // a render-time object discontinuity. Retag the just-captured current
    // geometries as seeds for that new epoch and discard the invalid interval.
    void reseedCurrent(const TemporalMotionPlan& plan) {
        for (auto& [objectId, entry] : m_entries) {
            (void)objectId;
            if (entry.realFrameId == plan.currentRealFrameId) {
                entry.historyEpoch = plan.historyEpoch;
            }
        }
        m_frame.previousRealFrameId = plan.currentRealFrameId;
        m_frame.currentRealFrameId = plan.currentRealFrameId;
        m_frame.historyEpoch = plan.historyEpoch;
        m_frame.intervalValidity = TemporalMotionValidity::DiscardHistory;
        m_frame.validCount = 0;
        m_frame.quads.clear();
        m_frame.pixelSampleCount = 0;
        m_frame.observationComplete = false;
    }

    void reset() {
        m_entries.clear();
        clearFrame();
    }

    const TemporalObjectMotionFrame& frame() const { return m_frame; }

  private:
    struct Entry {
        SceneRuntime::SceneObjectMotionGeometry geometry{};
        std::uint64_t realFrameId = 0;
        std::uint64_t historyEpoch = 0;
        std::uint64_t lastObservedRealFrameId = 0;
    };

    static std::uint64_t saturatingAdd(std::uint64_t lhs,
                                       std::uint64_t rhs) {
        const auto maximum = std::numeric_limits<std::uint64_t>::max();
        return rhs > maximum - lhs ? maximum : lhs + rhs;
    }

    static std::uint32_t saturatingCount(std::uint32_t lhs,
                                         std::uint32_t rhs) {
        const auto maximum = std::numeric_limits<std::uint32_t>::max();
        return rhs > maximum - lhs ? maximum : lhs + rhs;
    }

    void beginFrame(const TemporalMotionPlan& plan, std::size_t geometryCount) {
        m_frame.previousRealFrameId = plan.previousRealFrameId;
        m_frame.currentRealFrameId = plan.currentRealFrameId;
        m_frame.historyEpoch = plan.historyEpoch;
        m_frame.intervalValidity = plan.intervalValidity;
        m_frame.candidateCount = 0;
        m_frame.validCount = 0;
        m_frame.unknownCount = 0;
        m_frame.discontinuityCount = 0;
        m_frame.duplicateCount = 0;
        m_frame.pixelSampleCount = 0;
        m_frame.observationComplete = false;
        m_frame.quads.clear();
        if (m_frame.quads.capacity() < geometryCount) {
            m_frame.quads.reserve(geometryCount);
        }
    }

    void clearFrame() {
        m_frame.previousRealFrameId = 0;
        m_frame.currentRealFrameId = 0;
        m_frame.historyEpoch = 0;
        m_frame.intervalValidity = TemporalMotionValidity::DiscardHistory;
        m_frame.candidateCount = 0;
        m_frame.validCount = 0;
        m_frame.unknownCount = 0;
        m_frame.discontinuityCount = 0;
        m_frame.duplicateCount = 0;
        m_frame.pixelSampleCount = 0;
        m_frame.observationComplete = false;
        m_frame.quads.clear();
    }

    void pruneOldEntries(std::uint64_t currentRealFrameId) {
        constexpr std::uint64_t kRetainedFrameWindow = 120;
        if (m_entries.size() <= 256 ||
            currentRealFrameId <= kRetainedFrameWindow) {
            return;
        }
        const std::uint64_t oldest = currentRealFrameId - kRetainedFrameWindow;
        for (auto it = m_entries.begin(); it != m_entries.end();) {
            if (it->second.realFrameId < oldest) {
                it = m_entries.erase(it);
            } else {
                ++it;
            }
        }
    }

    std::unordered_map<int, Entry> m_entries;
    TemporalObjectMotionFrame m_frame;
};

} // namespace Metal
