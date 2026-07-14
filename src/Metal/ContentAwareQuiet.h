#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace Metal {

// R10 is an explicit, default-off render-elimination experiment. The level is
// selected from completed GPU summaries; it never changes the configured FPS.
enum class ContentAwareQuietLevel : uint8_t {
    Full = 0,
    Half = 1,
    Quarter = 2,
    Probe = 3,
};

// Raw tile-delta metrics retained by the R10 pacing experiment.  A sample is
// considered stable only when both the immediately previous rendered frame
// and the reference captured at the start of the current stable episode stay
// within the same bounds.  The second comparison prevents a sequence of
// individually-subthreshold steps from drifting arbitrarily far away from the
// cached/reference appearance.
struct ContentAwareQuietDeltaMetrics {
    double meanDelta = 0.0;
    double changedTileFraction = 0.0;
    int worstAverage = 0;
    int worstRange = 0;
};

struct ContentAwareQuietDeltaThresholds {
    double meanDelta = 0.0;
    double changedTileFraction = 0.0;
    int worstAverage = 0;
    int worstRange = 0;
};

constexpr bool contentAwareQuietDeltaWithinThresholds(
    const ContentAwareQuietDeltaMetrics& metrics,
    const ContentAwareQuietDeltaThresholds& thresholds) {
    return metrics.meanDelta <= thresholds.meanDelta &&
           metrics.changedTileFraction <= thresholds.changedTileFraction &&
           metrics.worstAverage <= thresholds.worstAverage &&
           metrics.worstRange <= thresholds.worstRange;
}

constexpr bool contentAwareQuietSampleStable(
    const ContentAwareQuietDeltaMetrics& step,
    const ContentAwareQuietDeltaMetrics& reference,
    const ContentAwareQuietDeltaThresholds& thresholds) {
    return contentAwareQuietDeltaWithinThresholds(step, thresholds) &&
           contentAwareQuietDeltaWithinThresholds(reference, thresholds);
}

// JND-lite is deliberately an observational runtime proxy rather than a claim
// of a calibrated display-specific JND.  It combines log-luminance, chroma,
// gradient and alpha deltas into per-tile normalized risks.  The first rollout
// records agreement/disagreement with the raw gate but never controls pacing.
struct ContentAwareQuietPerceptualMetrics {
    double meanRisk = 0.0;
    double changedTileFraction = 0.0;
    double worstRisk = 0.0;
    double motionMaskedMeanRisk = 0.0;
    double motionMaskedChangedTileFraction = 0.0;
    double motionMaskedWorstRisk = 0.0;
    double meanMotion = 0.0;
    double motionCoverage = 0.0;
    double reactiveFraction = 0.0;
};

struct ContentAwareQuietPerceptualThresholds {
    double meanRisk = 0.0;
    double changedTileFraction = 0.0;
    double worstRisk = 0.0;
};

// Compact GPU/CPU interchange shared by the full-frame quiet detector and
// per-effect shadow probes. Byte layout:
//   averageRGBA       = R, G, B, A
//   lumaAlphaRange    = min luma, max luma, min alpha, max alpha
//   perceptualFeatures= mean log luma, Co, Cg, mean local luma gradient
//   perceptualDetail  = max gradient, mean motion, motion coverage, reactive
struct ContentAwareQuietTileSummary {
    uint32_t averageRGBA = 0;
    uint32_t lumaAlphaRange = 0;
    uint32_t perceptualFeatures = 0;
    uint32_t perceptualDetail = 0;
};
static_assert(sizeof(ContentAwareQuietTileSummary) == 16);

constexpr int contentAwareQuietPackedByte(uint32_t packed, int shift) {
    return (int)((packed >> shift) & 0xffu);
}

inline ContentAwareQuietDeltaMetrics contentAwareQuietMeasureRawDelta(
    const ContentAwareQuietTileSummary* reference,
    const ContentAwareQuietTileSummary* current,
    size_t count,
    int tileDeltaThreshold) {
    ContentAwareQuietDeltaMetrics metrics;
    if (!reference || !current || count == 0) return metrics;

    uint64_t absoluteDelta = 0;
    uint32_t changedTiles = 0;
    constexpr int averageShifts[] = {0, 8, 16};
    constexpr int rangeShifts[] = {0, 8};
    for (size_t i = 0; i < count; ++i) {
        const auto& a = reference[i];
        const auto& b = current[i];
        int tileWorstAverage = 0;
        for (const int shift : averageShifts) {
            const int delta = std::abs(
                contentAwareQuietPackedByte(a.averageRGBA, shift) -
                contentAwareQuietPackedByte(b.averageRGBA, shift));
            absoluteDelta += (uint64_t)delta;
            tileWorstAverage = std::max(tileWorstAverage, delta);
        }
        int tileWorstRange = 0;
        for (const int shift : rangeShifts) {
            const int delta = std::abs(
                contentAwareQuietPackedByte(a.lumaAlphaRange, shift) -
                contentAwareQuietPackedByte(b.lumaAlphaRange, shift));
            absoluteDelta += (uint64_t)delta;
            tileWorstRange = std::max(tileWorstRange, delta);
        }
        metrics.worstAverage = std::max(metrics.worstAverage, tileWorstAverage);
        metrics.worstRange = std::max(metrics.worstRange, tileWorstRange);
        if (tileWorstAverage > tileDeltaThreshold ||
            tileWorstRange > tileDeltaThreshold) {
            changedTiles += 1;
        }
    }
    metrics.meanDelta = (double)absoluteDelta / (double)(count * 5u);
    metrics.changedTileFraction = (double)changedTiles / (double)count;
    return metrics;
}

inline ContentAwareQuietPerceptualMetrics contentAwareQuietMeasurePerceptualDelta(
    const ContentAwareQuietTileSummary* reference,
    const ContentAwareQuietTileSummary* current,
    size_t count) {
    ContentAwareQuietPerceptualMetrics metrics;
    if (!reference || !current || count == 0) return metrics;

    // Conservative shadow-telemetry starting points in packed 8-bit domains.
    // They remain engineering calibration constants, not display-specific JNDs.
    constexpr double kLogLumaStep = 2.0;
    constexpr double kChromaStep = 3.0;
    constexpr double kMeanGradientStep = 2.0;
    constexpr double kMaxGradientStep = 6.0;
    constexpr double kLumaRangeStep = 4.0;
    constexpr double kAlphaStep = 3.0;

    uint32_t changedTiles = 0;
    uint32_t motionMaskedChangedTiles = 0;
    double riskSum = 0.0;
    double motionMaskedRiskSum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const auto& a = reference[i];
        const auto& b = current[i];
        const auto byteRisk = [](uint32_t lhs,
                                 uint32_t rhs,
                                 int shift,
                                 double threshold) {
            return (double)std::abs(
                       contentAwareQuietPackedByte(lhs, shift) -
                       contentAwareQuietPackedByte(rhs, shift)) /
                   threshold;
        };

        double maskableRisk = 0.0;
        maskableRisk = std::max(maskableRisk, byteRisk(
            a.perceptualFeatures, b.perceptualFeatures, 0, kLogLumaStep));
        maskableRisk = std::max(maskableRisk, byteRisk(
            a.perceptualFeatures, b.perceptualFeatures, 8, kChromaStep));
        maskableRisk = std::max(maskableRisk, byteRisk(
            a.perceptualFeatures, b.perceptualFeatures, 16, kChromaStep));
        maskableRisk = std::max(maskableRisk, byteRisk(
            a.lumaAlphaRange, b.lumaAlphaRange, 0, kLumaRangeStep));
        maskableRisk = std::max(maskableRisk, byteRisk(
            a.lumaAlphaRange, b.lumaAlphaRange, 8, kLumaRangeStep));

        // Edge/gradient and alpha-boundary changes are deliberately never
        // motion-discounted: those errors become shimmer, breakup and halos.
        double unmaskableRisk = 0.0;
        unmaskableRisk = std::max(unmaskableRisk, byteRisk(
            a.perceptualFeatures, b.perceptualFeatures, 24, kMeanGradientStep));
        unmaskableRisk = std::max(unmaskableRisk, byteRisk(
            a.perceptualDetail, b.perceptualDetail, 0, kMaxGradientStep));
        unmaskableRisk = std::max(unmaskableRisk, byteRisk(
            a.averageRGBA, b.averageRGBA, 24, kAlphaStep));
        unmaskableRisk = std::max(unmaskableRisk, byteRisk(
            a.lumaAlphaRange, b.lumaAlphaRange, 16, kAlphaStep));
        unmaskableRisk = std::max(unmaskableRisk, byteRisk(
            a.lumaAlphaRange, b.lumaAlphaRange, 24, kAlphaStep));

        const double meanMotion =
            (double)contentAwareQuietPackedByte(b.perceptualDetail, 8) / 255.0;
        const double motionCoverage =
            (double)contentAwareQuietPackedByte(b.perceptualDetail, 16) / 255.0;
        const double reactive =
            (double)contentAwareQuietPackedByte(b.perceptualDetail, 24) / 255.0;
        const double safeMotion = std::clamp(
            meanMotion * motionCoverage * (1.0 - reactive), 0.0, 1.0);
        const double maskingGain = 1.0 + 0.6 * safeMotion;
        const double tileRisk = std::max(maskableRisk, unmaskableRisk);
        const double motionMaskedTileRisk = std::max(
            maskableRisk / maskingGain, unmaskableRisk);
        riskSum += tileRisk;
        motionMaskedRiskSum += motionMaskedTileRisk;
        metrics.worstRisk = std::max(metrics.worstRisk, tileRisk);
        metrics.motionMaskedWorstRisk = std::max(
            metrics.motionMaskedWorstRisk, motionMaskedTileRisk);
        metrics.meanMotion += meanMotion;
        metrics.motionCoverage += motionCoverage;
        metrics.reactiveFraction += reactive;
        if (tileRisk > 1.0) changedTiles += 1;
        if (motionMaskedTileRisk > 1.0) motionMaskedChangedTiles += 1;
    }
    metrics.meanRisk = riskSum / (double)count;
    metrics.changedTileFraction = (double)changedTiles / (double)count;
    metrics.motionMaskedMeanRisk = motionMaskedRiskSum / (double)count;
    metrics.motionMaskedChangedTileFraction =
        (double)motionMaskedChangedTiles / (double)count;
    metrics.meanMotion /= (double)count;
    metrics.motionCoverage /= (double)count;
    metrics.reactiveFraction /= (double)count;
    return metrics;
}

constexpr bool contentAwareQuietPerceptualWithinThresholds(
    const ContentAwareQuietPerceptualMetrics& metrics,
    const ContentAwareQuietPerceptualThresholds& thresholds) {
    return metrics.meanRisk <= thresholds.meanRisk &&
           metrics.changedTileFraction <= thresholds.changedTileFraction &&
           metrics.worstRisk <= thresholds.worstRisk;
}

constexpr bool contentAwareQuietMotionMaskedWithinThresholds(
    const ContentAwareQuietPerceptualMetrics& metrics,
    const ContentAwareQuietPerceptualThresholds& thresholds) {
    return metrics.motionMaskedMeanRisk <= thresholds.meanRisk &&
           metrics.motionMaskedChangedTileFraction <= thresholds.changedTileFraction &&
           metrics.motionMaskedWorstRisk <= thresholds.worstRisk;
}

constexpr const char* contentAwareQuietLevelName(ContentAwareQuietLevel level) {
    switch (level) {
        case ContentAwareQuietLevel::Half: return "half";
        case ContentAwareQuietLevel::Quarter: return "quarter";
        case ContentAwareQuietLevel::Probe: return "probe";
        case ContentAwareQuietLevel::Full:
        default: return "full";
    }
}

constexpr double contentAwareQuietEffectiveFps(double baseFps,
                                               ContentAwareQuietLevel level,
                                               double probeFloorFps = 5.0) {
    if (!(baseFps > 0.0)) return baseFps;
    double requested = baseFps;
    switch (level) {
        case ContentAwareQuietLevel::Half:
            requested = baseFps * 0.5;
            break;
        case ContentAwareQuietLevel::Quarter:
            requested = baseFps * 0.25;
            break;
        case ContentAwareQuietLevel::Probe:
            requested = probeFloorFps;
            break;
        case ContentAwareQuietLevel::Full:
        default:
            break;
    }
    // A quiet policy must never raise a low configured/adaptive cap.
    return std::min(baseFps, std::max(0.1, requested));
}

constexpr ContentAwareQuietLevel contentAwareQuietLevelForStableSamples(
    int stableSamples,
    int halfThreshold,
    int quarterThreshold,
    int probeThreshold) {
    if (stableSamples >= probeThreshold) return ContentAwareQuietLevel::Probe;
    if (stableSamples >= quarterThreshold) return ContentAwareQuietLevel::Quarter;
    if (stableSamples >= halfThreshold) return ContentAwareQuietLevel::Half;
    return ContentAwareQuietLevel::Full;
}

static_assert(contentAwareQuietEffectiveFps(120.0, ContentAwareQuietLevel::Full) == 120.0);
static_assert(contentAwareQuietEffectiveFps(120.0, ContentAwareQuietLevel::Half) == 60.0);
static_assert(contentAwareQuietEffectiveFps(120.0, ContentAwareQuietLevel::Quarter) == 30.0);
static_assert(contentAwareQuietEffectiveFps(120.0, ContentAwareQuietLevel::Probe) == 5.0);
static_assert(contentAwareQuietEffectiveFps(3.0, ContentAwareQuietLevel::Probe) == 3.0);
static_assert(contentAwareQuietLevelForStableSamples(29, 30, 60, 90) ==
              ContentAwareQuietLevel::Full);
static_assert(contentAwareQuietLevelForStableSamples(30, 30, 60, 90) ==
              ContentAwareQuietLevel::Half);
static_assert(contentAwareQuietLevelForStableSamples(60, 30, 60, 90) ==
              ContentAwareQuietLevel::Quarter);
static_assert(contentAwareQuietLevelForStableSamples(90, 30, 60, 90) ==
              ContentAwareQuietLevel::Probe);

constexpr ContentAwareQuietDeltaThresholds kContentAwareQuietTestThresholds{
    0.20, 0.01, 6, 8};
constexpr ContentAwareQuietDeltaMetrics kContentAwareQuietSmallStep{
    0.10, 0.0, 1, 1};
constexpr ContentAwareQuietDeltaMetrics kContentAwareQuietAccumulatedDrift{
    0.30, 0.02, 7, 4};
static_assert(contentAwareQuietDeltaWithinThresholds(
    kContentAwareQuietSmallStep, kContentAwareQuietTestThresholds));
static_assert(!contentAwareQuietSampleStable(
    kContentAwareQuietSmallStep,
    kContentAwareQuietAccumulatedDrift,
    kContentAwareQuietTestThresholds));

constexpr ContentAwareQuietPerceptualThresholds kContentAwareQuietJndTestThresholds{
    0.15, 0.01, 3.0};
static_assert(contentAwareQuietPerceptualWithinThresholds(
    ContentAwareQuietPerceptualMetrics{0.10, 0.005, 2.0, 0.08, 0.004, 1.5},
    kContentAwareQuietJndTestThresholds));
static_assert(!contentAwareQuietPerceptualWithinThresholds(
    ContentAwareQuietPerceptualMetrics{0.10, 0.005, 3.5, 0.08, 0.004, 2.5},
    kContentAwareQuietJndTestThresholds));
static_assert(contentAwareQuietMotionMaskedWithinThresholds(
    ContentAwareQuietPerceptualMetrics{0.20, 0.02, 4.0, 0.10, 0.005, 2.0},
    kContentAwareQuietJndTestThresholds));

} // namespace Metal
