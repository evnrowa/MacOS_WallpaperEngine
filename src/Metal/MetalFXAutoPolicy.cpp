// SPDX-License-Identifier: Apache-2.0
#include "Metal/MetalFXAutoPolicy.h"

#include <algorithm>
#include <cmath>

namespace Metal {

namespace {

bool validGpuDuration(double value) {
    return std::isfinite(value) && value > 0.0 && value < 1000.0;
}

bool validCpuDuration(double value) {
    return std::isfinite(value) && value >= 0.0 && value < 1000.0;
}

} // namespace

MetalFXAutoPolicy::MetalFXAutoPolicy(MetalFXAutoConfig config)
    : m_config(config) {
    reset();
}

std::uint64_t MetalFXAutoPolicy::reset() {
    std::lock_guard<std::mutex> lock(m_mutex);
    ++m_epoch;
    if (m_epoch == 0) ++m_epoch;
    m_nextSampleId = 1;
    m_phase = MetalFXAutoPhase::NativeA;
    m_routeChangePending = m_route != MetalFXAutoRoute::Native;
    m_route = MetalFXAutoRoute::Native;
    m_warmupRemaining = m_config.warmupFrames;
    m_invalidSamples = 0;
    m_stabilityRetries = 0;
    m_pending.clear();
    m_nativeA.clear();
    m_spatial.clear();
    m_nativeB.clear();
    m_decision = {};
    return m_epoch;
}

std::size_t MetalFXAutoPolicy::targetSamplesLocked() const {
    switch (m_phase) {
        case MetalFXAutoPhase::NativeA:
        case MetalFXAutoPhase::NativeB:
            return m_config.nativeSamplesPerLeg;
        case MetalFXAutoPhase::Spatial075:
            return m_config.spatialSamples;
        case MetalFXAutoPhase::Resolved:
            return 0;
    }
    return 0;
}

std::vector<MetalFXAutoPolicy::Sample>& MetalFXAutoPolicy::currentSamplesLocked() {
    switch (m_phase) {
        case MetalFXAutoPhase::NativeA: return m_nativeA;
        case MetalFXAutoPhase::Spatial075: return m_spatial;
        case MetalFXAutoPhase::NativeB: return m_nativeB;
        case MetalFXAutoPhase::Resolved: return m_nativeB;
    }
    return m_nativeB;
}

const std::vector<MetalFXAutoPolicy::Sample>&
MetalFXAutoPolicy::currentSamplesLocked() const {
    switch (m_phase) {
        case MetalFXAutoPhase::NativeA: return m_nativeA;
        case MetalFXAutoPhase::Spatial075: return m_spatial;
        case MetalFXAutoPhase::NativeB: return m_nativeB;
        case MetalFXAutoPhase::Resolved: return m_nativeB;
    }
    return m_nativeB;
}

void MetalFXAutoPolicy::enterPhaseLocked(MetalFXAutoPhase phase) {
    m_phase = phase;
    const MetalFXAutoRoute nextRoute = phase == MetalFXAutoPhase::Spatial075
        ? MetalFXAutoRoute::Spatial075
        : MetalFXAutoRoute::Native;
    if (nextRoute != m_route) {
        m_route = nextRoute;
        m_routeChangePending = true;
    }
    m_warmupRemaining = m_config.warmupFrames;
}

void MetalFXAutoPolicy::advanceIfReadyLocked() {
    if (m_phase == MetalFXAutoPhase::Resolved || !m_pending.empty()) return;
    if (currentSamplesLocked().size() < targetSamplesLocked()) return;

    switch (m_phase) {
        case MetalFXAutoPhase::NativeA:
            enterPhaseLocked(MetalFXAutoPhase::Spatial075);
            break;
        case MetalFXAutoPhase::Spatial075:
            enterPhaseLocked(MetalFXAutoPhase::NativeB);
            break;
        case MetalFXAutoPhase::NativeB:
            evaluateLocked();
            break;
        case MetalFXAutoPhase::Resolved:
            break;
    }
}

MetalFXAutoFramePlan MetalFXAutoPolicy::nextFrame() {
    std::lock_guard<std::mutex> lock(m_mutex);
    advanceIfReadyLocked();

    MetalFXAutoFramePlan plan;
    plan.route = m_route;
    plan.phase = m_phase;
    plan.attempt = m_stabilityRetries;
    plan.routeChanged = m_routeChangePending;
    plan.calibrationActive = m_phase != MetalFXAutoPhase::Resolved;
    m_routeChangePending = false;

    if (!plan.calibrationActive) return plan;
    if (m_warmupRemaining > 0) {
        --m_warmupRemaining;
        return plan;
    }

    const std::size_t target = targetSamplesLocked();
    const std::size_t accepted = currentSamplesLocked().size();
    if (accepted + m_pending.size() >= target ||
        m_pending.size() >= std::max<std::size_t>(1, m_config.maxInFlightSamples)) {
        return plan;
    }

    MetalFXAutoSampleTicket ticket;
    ticket.epoch = m_epoch;
    ticket.sampleId = m_nextSampleId++;
    if (ticket.sampleId == 0) ticket.sampleId = m_nextSampleId++;
    ticket.phase = m_phase;
    ticket.route = m_route;
    m_pending.emplace(ticket.sampleId, ticket);
    plan.sample = ticket;
    return plan;
}

bool MetalFXAutoPolicy::record(const MetalFXAutoSampleTicket& ticket,
                               double gpuMs,
                               double cpuMs,
                               bool commandSucceeded) {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!ticket || ticket.epoch != m_epoch ||
        m_phase == MetalFXAutoPhase::Resolved) {
        return false;
    }
    const auto it = m_pending.find(ticket.sampleId);
    if (it == m_pending.end() || it->second.epoch != ticket.epoch ||
        it->second.phase != ticket.phase || it->second.route != ticket.route ||
        ticket.phase != m_phase || ticket.route != m_route) {
        return false;
    }
    m_pending.erase(it);

    if (!commandSucceeded) {
        resolveLocked(MetalFXAutoRoute::Native,
                      MetalFXAutoDecisionReason::SamplingFailure,
                      false);
        return false;
    }
    if (!validGpuDuration(gpuMs) || !validCpuDuration(cpuMs)) {
        ++m_invalidSamples;
        if (m_invalidSamples >= m_config.maxInvalidSamples) {
            resolveLocked(MetalFXAutoRoute::Native,
                          MetalFXAutoDecisionReason::SamplingFailure,
                          false);
        }
        return false;
    }

    currentSamplesLocked().push_back({gpuMs, cpuMs});
    return true;
}

bool MetalFXAutoPolicy::cancel(const MetalFXAutoSampleTicket& ticket) {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!ticket || ticket.epoch != m_epoch ||
        m_phase == MetalFXAutoPhase::Resolved) {
        return false;
    }
    const auto it = m_pending.find(ticket.sampleId);
    if (it == m_pending.end() || it->second.epoch != ticket.epoch ||
        it->second.phase != ticket.phase || it->second.route != ticket.route) {
        return false;
    }
    m_pending.erase(it);
    return true;
}

void MetalFXAutoPolicy::acknowledgeRouteApplied() {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_routeChangePending = false;
}

void MetalFXAutoPolicy::spatialRouteUnavailable() {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_phase == MetalFXAutoPhase::Resolved) return;
    resolveLocked(MetalFXAutoRoute::Native,
                  MetalFXAutoDecisionReason::SpatialUnavailable,
                  false);
}

double MetalFXAutoPolicy::median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    const std::size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + middle, values.end());
    const double upper = values[middle];
    if ((values.size() & 1U) != 0) return upper;
    const double lower = *std::max_element(values.begin(), values.begin() + middle);
    return (lower + upper) * 0.5;
}

void MetalFXAutoPolicy::evaluateLocked() {
    auto metric = [](const std::vector<Sample>& samples, bool gpu) {
        std::vector<double> values;
        values.reserve(samples.size());
        for (const auto& sample : samples) {
            values.push_back(gpu ? sample.gpuMs : sample.cpuMs);
        }
        return MetalFXAutoPolicy::median(std::move(values));
    };

    std::vector<Sample> native;
    native.reserve(m_nativeA.size() + m_nativeB.size());
    native.insert(native.end(), m_nativeA.begin(), m_nativeA.end());
    native.insert(native.end(), m_nativeB.begin(), m_nativeB.end());

    m_decision.nativeGpuMedianMs = metric(native, true);
    m_decision.spatialGpuMedianMs = metric(m_spatial, true);
    m_decision.nativeCpuMedianMs = metric(native, false);
    m_decision.spatialCpuMedianMs = metric(m_spatial, false);
    const double nativeAGpu = metric(m_nativeA, true);
    const double nativeBGpu = metric(m_nativeB, true);
    const double driftDenominator = std::max(0.001, (nativeAGpu + nativeBGpu) * 0.5);
    m_decision.nativeLegDrift = std::fabs(nativeAGpu - nativeBGpu) / driftDenominator;

    auto relativeMad = [&](const std::vector<Sample>& samples, double center) {
        if (!(center > 0.0)) return 0.0;
        std::vector<double> deviations;
        deviations.reserve(samples.size());
        for (const auto& sample : samples) {
            deviations.push_back(std::fabs(sample.gpuMs - center));
        }
        return median(std::move(deviations)) / center;
    };
    m_decision.nativeRelativeMad =
        relativeMad(native, m_decision.nativeGpuMedianMs);
    m_decision.spatialRelativeMad =
        relativeMad(m_spatial, m_decision.spatialGpuMedianMs);

    if (m_decision.nativeLegDrift > m_config.maximumNativeLegDrift) {
        if (retryStabilityCalibrationLocked()) return;
        resolveLocked(MetalFXAutoRoute::Native,
                      MetalFXAutoDecisionReason::NativeDrift,
                      false);
        return;
    }
    if (m_decision.nativeRelativeMad >
            m_config.maximumRelativeMedianAbsoluteDeviation ||
        m_decision.spatialRelativeMad >
            m_config.maximumRelativeMedianAbsoluteDeviation) {
        if (retryStabilityCalibrationLocked()) return;
        resolveLocked(MetalFXAutoRoute::Native,
                      MetalFXAutoDecisionReason::SampleNoise,
                      false);
        return;
    }

    const double gpuGain =
        m_decision.nativeGpuMedianMs - m_decision.spatialGpuMedianMs;
    const double relativeGpuGain = m_decision.nativeGpuMedianMs > 0.0
        ? gpuGain / m_decision.nativeGpuMedianMs
        : 0.0;
    if (gpuGain < m_config.minimumAbsoluteGpuGainMs ||
        relativeGpuGain < m_config.minimumRelativeGpuGain) {
        resolveLocked(MetalFXAutoRoute::Native,
                      MetalFXAutoDecisionReason::GainBelowThreshold,
                      true);
        return;
    }

    const double cpuRegression =
        m_decision.spatialCpuMedianMs - m_decision.nativeCpuMedianMs;
    const bool cpuSafe = cpuRegression <= m_config.maximumCpuRegressionMs ||
        (m_decision.nativeCpuMedianMs > 0.0 &&
         cpuRegression / m_decision.nativeCpuMedianMs <=
             m_config.maximumCpuRegressionRatio);
    if (!cpuSafe) {
        resolveLocked(MetalFXAutoRoute::Native,
                      MetalFXAutoDecisionReason::CpuRegression,
                      true);
        return;
    }

    resolveLocked(MetalFXAutoRoute::Spatial075,
                  MetalFXAutoDecisionReason::SpatialWin,
                  true);
}

bool MetalFXAutoPolicy::retryStabilityCalibrationLocked() {
    if (m_stabilityRetries >= m_config.maximumStabilityRetries) return false;
    ++m_stabilityRetries;
    m_phase = MetalFXAutoPhase::NativeA;
    m_route = MetalFXAutoRoute::Native;
    m_routeChangePending = false;
    m_warmupRemaining = m_config.warmupFrames * (m_stabilityRetries + 1);
    m_invalidSamples = 0;
    m_pending.clear();
    m_nativeA.clear();
    m_spatial.clear();
    m_nativeB.clear();
    m_decision = {};
    return true;
}

void MetalFXAutoPolicy::resolveLocked(MetalFXAutoRoute route,
                                      MetalFXAutoDecisionReason reason,
                                      bool cacheable) {
    m_phase = MetalFXAutoPhase::Resolved;
    m_pending.clear();
    m_warmupRemaining = 0;
    if (m_route != route) {
        m_route = route;
        m_routeChangePending = true;
    }
    m_decision.resolved = true;
    m_decision.cacheable = cacheable;
    m_decision.route = route;
    m_decision.reason = reason;
    m_decision.stabilityRetries = m_stabilityRetries;
}

bool MetalFXAutoPolicy::calibrationActive() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_phase != MetalFXAutoPhase::Resolved;
}

MetalFXAutoRoute MetalFXAutoPolicy::effectiveRoute() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_route;
}

MetalFXAutoDecision MetalFXAutoPolicy::decision() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_decision;
}

std::uint64_t MetalFXAutoPolicy::epoch() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_epoch;
}

const char* metalFXAutoRouteName(MetalFXAutoRoute route) {
    switch (route) {
        case MetalFXAutoRoute::Spatial075: return "spatial_0.75";
        case MetalFXAutoRoute::Native: return "native";
    }
    return "native";
}

const char* metalFXAutoPhaseName(MetalFXAutoPhase phase) {
    switch (phase) {
        case MetalFXAutoPhase::NativeA: return "native_a";
        case MetalFXAutoPhase::Spatial075: return "spatial_0.75";
        case MetalFXAutoPhase::NativeB: return "native_b";
        case MetalFXAutoPhase::Resolved: return "resolved";
    }
    return "resolved";
}

const char* metalFXAutoDecisionReasonName(MetalFXAutoDecisionReason reason) {
    switch (reason) {
        case MetalFXAutoDecisionReason::Calibrating: return "calibrating";
        case MetalFXAutoDecisionReason::SpatialWin: return "measured_spatial_win";
        case MetalFXAutoDecisionReason::GainBelowThreshold: return "gain_below_threshold";
        case MetalFXAutoDecisionReason::CpuRegression: return "cpu_regression";
        case MetalFXAutoDecisionReason::NativeDrift: return "native_leg_drift";
        case MetalFXAutoDecisionReason::SampleNoise: return "sample_noise";
        case MetalFXAutoDecisionReason::SpatialUnavailable: return "spatial_unavailable";
        case MetalFXAutoDecisionReason::SamplingFailure: return "sampling_failure";
    }
    return "unknown";
}

} // namespace Metal
