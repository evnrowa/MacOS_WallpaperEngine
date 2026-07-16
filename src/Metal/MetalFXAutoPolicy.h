// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace Metal {

// Automatic MetalFX deliberately has only two candidates.  Temporal scaling,
// frame interpolation, and dynamic resolution have independent quality and
// history trade-offs, so they are never selected implicitly.
enum class MetalFXAutoRoute : std::uint8_t {
    Native = 0,
    Spatial075 = 1,
};

enum class MetalFXAutoPhase : std::uint8_t {
    NativeA = 0,
    Spatial075 = 1,
    NativeB = 2,
    Resolved = 3,
};

enum class MetalFXAutoDecisionReason : std::uint8_t {
    Calibrating = 0,
    SpatialWin,
    GainBelowThreshold,
    CpuRegression,
    NativeDrift,
    SampleNoise,
    SpatialUnavailable,
    SamplingFailure,
};

struct MetalFXAutoConfig {
    // Route switches rebuild display-sized resources.  These frames are
    // intentionally observed but not measured.
    std::size_t warmupFrames = 8;
    std::size_t nativeSamplesPerLeg = 6;
    std::size_t spatialSamples = 12;
    std::size_t maxInFlightSamples = 3;
    std::size_t maxInvalidSamples = 24;
    // Shader/pipeline warm-up can make the first Native leg artificially
    // expensive. One complete retry starts from Native after all three legs
    // have warmed the scene, while still failing closed on persistent noise.
    std::size_t maximumStabilityRetries = 1;

    // A low-load scene must clear both gates: this prevents a small relative
    // win on a tiny frame from paying the fixed scaler/copy overhead.
    double minimumAbsoluteGpuGainMs = 0.50;
    double minimumRelativeGpuGain = 0.10;

    // Native is measured on both sides of the Spatial leg.  Large drift means
    // thermal/DVFS/background activity made the A/B inconclusive.
    double maximumNativeLegDrift = 0.15;
    double maximumRelativeMedianAbsoluteDeviation = 0.15;

    // CPU encode time is a secondary safety gate.  Permit either a small
    // absolute fluctuation or a bounded relative fluctuation.
    double maximumCpuRegressionMs = 0.50;
    double maximumCpuRegressionRatio = 0.20;
};

struct MetalFXAutoSampleTicket {
    std::uint64_t epoch = 0;
    std::uint64_t sampleId = 0;
    MetalFXAutoPhase phase = MetalFXAutoPhase::Resolved;
    MetalFXAutoRoute route = MetalFXAutoRoute::Native;

    explicit operator bool() const {
        return epoch != 0 && sampleId != 0 && phase != MetalFXAutoPhase::Resolved;
    }
};

struct MetalFXAutoFramePlan {
    MetalFXAutoRoute route = MetalFXAutoRoute::Native;
    MetalFXAutoPhase phase = MetalFXAutoPhase::Resolved;
    std::size_t attempt = 0;
    bool routeChanged = false;
    bool calibrationActive = false;
    std::optional<MetalFXAutoSampleTicket> sample;
};

struct MetalFXAutoDecision {
    bool resolved = false;
    bool cacheable = false;
    MetalFXAutoRoute route = MetalFXAutoRoute::Native;
    MetalFXAutoDecisionReason reason = MetalFXAutoDecisionReason::Calibrating;
    double nativeGpuMedianMs = 0.0;
    double spatialGpuMedianMs = 0.0;
    double nativeCpuMedianMs = 0.0;
    double spatialCpuMedianMs = 0.0;
    double nativeLegDrift = 0.0;
    double nativeRelativeMad = 0.0;
    double spatialRelativeMad = 0.0;
    std::size_t stabilityRetries = 0;
};

// Thread-safe, platform-neutral A-B-A policy.  nextFrame() is called on the
// render queue, while record() may arrive later and out of order from Metal
// command-buffer completion threads.  Epoch + sampleId tickets make reset,
// resize, and renderer replacement fail closed instead of contaminating the
// next calibration.
class MetalFXAutoPolicy {
  public:
    explicit MetalFXAutoPolicy(MetalFXAutoConfig config = {});

    // Starts a fresh Native -> Spatial 0.75 -> Native comparison and returns
    // the new epoch.  Any completion carrying an older epoch is ignored.
    std::uint64_t reset();

    MetalFXAutoFramePlan nextFrame();

    // Returns true only when a valid sample was accepted.  Invalid GPU/CPU
    // values consume their ticket and are replaced by a later frame.
    bool record(const MetalFXAutoSampleTicket& ticket,
                double gpuMs,
                double cpuMs,
                bool commandSucceeded = true);

    // A frame can lose its CAMetalDrawable after pacing.  Canceling releases
    // that reservation without treating ordinary occlusion/back-pressure as a
    // bad GPU sample.
    bool cancel(const MetalFXAutoSampleTicket& ticket);

    // The host may rebuild immediately while handling resize/options instead
    // of waiting for nextFrame() to consume routeChanged.
    void acknowledgeRouteApplied();

    // Called when the 0.75 route cannot create a scaler or its textures.
    void spatialRouteUnavailable();

    bool calibrationActive() const;
    MetalFXAutoRoute effectiveRoute() const;
    MetalFXAutoDecision decision() const;
    std::uint64_t epoch() const;

  private:
    struct Sample {
        double gpuMs = 0.0;
        double cpuMs = 0.0;
    };

    std::size_t targetSamplesLocked() const;
    std::vector<Sample>& currentSamplesLocked();
    const std::vector<Sample>& currentSamplesLocked() const;
    void advanceIfReadyLocked();
    void enterPhaseLocked(MetalFXAutoPhase phase);
    void resolveLocked(MetalFXAutoRoute route,
                       MetalFXAutoDecisionReason reason,
                       bool cacheable);
    void evaluateLocked();
    bool retryStabilityCalibrationLocked();

    static double median(std::vector<double> values);

    const MetalFXAutoConfig m_config;
    mutable std::mutex m_mutex;
    std::uint64_t m_epoch = 0;
    std::uint64_t m_nextSampleId = 1;
    MetalFXAutoPhase m_phase = MetalFXAutoPhase::Resolved;
    MetalFXAutoRoute m_route = MetalFXAutoRoute::Native;
    bool m_routeChangePending = false;
    std::size_t m_warmupRemaining = 0;
    std::size_t m_invalidSamples = 0;
    std::size_t m_stabilityRetries = 0;
    std::unordered_map<std::uint64_t, MetalFXAutoSampleTicket> m_pending;
    std::vector<Sample> m_nativeA;
    std::vector<Sample> m_spatial;
    std::vector<Sample> m_nativeB;
    MetalFXAutoDecision m_decision;
};

const char* metalFXAutoRouteName(MetalFXAutoRoute route);
const char* metalFXAutoPhaseName(MetalFXAutoPhase phase);
const char* metalFXAutoDecisionReasonName(MetalFXAutoDecisionReason reason);

} // namespace Metal
