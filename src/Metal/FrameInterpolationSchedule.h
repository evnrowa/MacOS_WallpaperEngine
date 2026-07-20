// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>

namespace Metal {

// Pre-render capability boundary for sources whose previous/current pixel
// correspondence is not yet available to the display-domain FI motion pass.
// `force` is diagnostic-only and bypasses these content gates without changing
// their individual reason bits, so traces still explain what was overridden.
struct FrameInterpolationContentGate {
    bool shaderMotionBlocked = false;
    bool puppetMotionBlocked = false;
    bool particleMotionBlocked = false;
    bool forced = false;

    [[nodiscard]] constexpr bool blocked() const noexcept {
        return !forced &&
               (shaderMotionBlocked || puppetMotionBlocked ||
                particleMotionBlocked);
    }
};

[[nodiscard]] constexpr FrameInterpolationContentGate
classifyFrameInterpolationContentGate(
    bool shaderDomainMotionPresent,
    bool shaderMotionRepresentableAfterTemporal,
    bool shaderMotionExplicitlyAllowed,
    bool puppetMotionPresent,
    bool puppetMotionRepresentableAfterTemporal,
    std::uint32_t particleSystemCount,
    bool particleMotionRepresentableAfterTemporal,
    bool force) noexcept {
    return {
        .shaderMotionBlocked =
            shaderDomainMotionPresent &&
            !shaderMotionExplicitlyAllowed &&
            !shaderMotionRepresentableAfterTemporal,
        .puppetMotionBlocked =
            puppetMotionPresent &&
            !puppetMotionRepresentableAfterTemporal,
        .particleMotionBlocked =
            particleSystemCount != 0 &&
            !particleMotionRepresentableAfterTemporal,
        .forced = force,
    };
}

// Sparse particle motion has a bounded zero-motion fallback for births,
// deaths and changing trail footprints. A small enter/exit gap prevents FI
// from alternating on adjacent real frames when that fraction sits near the
// admission boundary. Missing resources or an incomplete proof always clear
// the latch immediately.
class FrameInterpolationParticleMotionAdmission {
public:
    static constexpr double kAdmissionFallbackFraction = 0.30;
    static constexpr double kRetentionFallbackFraction = 0.35;

    [[nodiscard]] bool update(
        bool proofReady,
        double fallbackFraction) noexcept {
        if (!proofReady || !(fallbackFraction >= 0.0) ||
            fallbackFraction > 1.0) {
            m_admitted = false;
            return false;
        }
        const double limit = m_admitted
            ? kRetentionFallbackFraction
            : kAdmissionFallbackFraction;
        m_admitted = fallbackFraction <= limit;
        return m_admitted;
    }

    void reset() noexcept { m_admitted = false; }

    [[nodiscard]] bool admitted() const noexcept { return m_admitted; }

private:
    bool m_admitted = false;
};

// Display-order contract for one-ahead frame interpolation.
//
// Once the first color is seeded, a render tick produces the next real color
// and presents the midpoint between previous/current. The following display
// tick presents the retained current color without advancing scene state. This
// yields the chronological sequence A, A/B, B, B/C, C ... . Presenting B before
// A/B would reverse time on every second display tick.
enum class FrameInterpolationTickAction : std::uint8_t {
    RenderWithoutInterpolation = 0,
    RenderWarmupCurrent,
    RenderAndPresentInterpolation,
    PresentRetainedCurrent,
};

struct FrameInterpolationTickPlan {
    FrameInterpolationTickAction action =
        FrameInterpolationTickAction::RenderWithoutInterpolation;

    [[nodiscard]] constexpr bool rendersScene() const noexcept {
        return action !=
            FrameInterpolationTickAction::PresentRetainedCurrent;
    }

    [[nodiscard]] constexpr bool encodesInterpolation() const noexcept {
        return action ==
            FrameInterpolationTickAction::RenderAndPresentInterpolation;
    }

    [[nodiscard]] constexpr bool presentsInterpolation() const noexcept {
        return encodesInterpolation();
    }

    [[nodiscard]] constexpr bool presentsRetainedCurrent() const noexcept {
        return action ==
            FrameInterpolationTickAction::PresentRetainedCurrent;
    }

    [[nodiscard]] constexpr bool presentsRenderedCurrent() const noexcept {
        return action ==
                   FrameInterpolationTickAction::RenderWithoutInterpolation ||
               action ==
                   FrameInterpolationTickAction::RenderWarmupCurrent;
    }

    // A discontinuity can become known only after the real scene render. In
    // that case the generated current color remains useful, but the planned
    // prev/current pair must not be interpolated or followed by a replay from
    // stale history. Convert it into the new one-color seed in place.
    constexpr void reseedWithRenderedCurrent() noexcept {
        if (action ==
            FrameInterpolationTickAction::RenderAndPresentInterpolation) {
            action = FrameInterpolationTickAction::RenderWarmupCurrent;
        }
    }
};

class FrameInterpolationSchedule {
public:
    [[nodiscard]] FrameInterpolationTickPlan beginTick(
        bool interpolationActive) const noexcept {
        if (!interpolationActive) {
            return {
                FrameInterpolationTickAction::RenderWithoutInterpolation};
        }
        if (m_presentCurrentNext && historyValid()) {
            return {
                FrameInterpolationTickAction::PresentRetainedCurrent};
        }
        if (m_realColorCount == 0) {
            return {FrameInterpolationTickAction::RenderWarmupCurrent};
        }
        return {
            FrameInterpolationTickAction::RenderAndPresentInterpolation};
    }

    void completeTick(const FrameInterpolationTickPlan& plan) noexcept {
        switch (plan.action) {
            case FrameInterpolationTickAction::RenderWithoutInterpolation:
                reset();
                break;
            case FrameInterpolationTickAction::RenderWarmupCurrent:
                m_realColorCount = 1;
                m_presentCurrentNext = false;
                break;
            case FrameInterpolationTickAction::RenderAndPresentInterpolation:
                m_realColorCount = std::min<std::uint8_t>(
                    2, static_cast<std::uint8_t>(m_realColorCount + 1));
                m_presentCurrentNext = true;
                break;
            case FrameInterpolationTickAction::PresentRetainedCurrent:
                m_presentCurrentNext = false;
                break;
        }
    }

    void reset() noexcept {
        m_realColorCount = 0;
        m_presentCurrentNext = false;
    }

    [[nodiscard]] bool historyValid() const noexcept {
        return m_realColorCount >= 2;
    }

    [[nodiscard]] std::uint8_t realColorCount() const noexcept {
        return m_realColorCount;
    }

    [[nodiscard]] bool presentCurrentPending() const noexcept {
        return m_presentCurrentNext;
    }

private:
    std::uint8_t m_realColorCount = 0;
    bool m_presentCurrentNext = false;
};

} // namespace Metal
