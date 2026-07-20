// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace Metal {

// A command buffer is assigned exactly one class before its completion
// handler is installed. Keep the category list in this pure C++ header so the
// asynchronous producer and render-thread reporter share one representation.
enum class GpuTimingFrameClass : std::uint8_t {
    Real = 0,
    RealFI,
    Replay,
    StaticReplay,
    Spatial,
    Temporal,
    Count,
};

inline constexpr std::size_t kGpuTimingFrameClassCount =
    static_cast<std::size_t>(GpuTimingFrameClass::Count);

struct GpuTimingBucketSnapshot {
    double accumulatedMs = 0.0;
    std::uint64_t samples = 0;

    [[nodiscard]] double averageMs() const noexcept {
        return samples == 0 ? 0.0 : accumulatedMs / static_cast<double>(samples);
    }
};

// A snapshot is immutable after drain() returns. Totals are deliberately
// derived from the category buckets rather than maintained as a second set of
// counters. This makes a total/category mismatch unrepresentable.
struct GpuTimingSnapshot {
    std::array<GpuTimingBucketSnapshot, kGpuTimingFrameClassCount> buckets{};

    [[nodiscard]] const GpuTimingBucketSnapshot&
    bucket(GpuTimingFrameClass frameClass) const noexcept {
        return buckets[static_cast<std::size_t>(frameClass)];
    }

    [[nodiscard]] std::uint64_t sampleCount() const noexcept {
        std::uint64_t total = 0;
        for (const auto& entry : buckets) total += entry.samples;
        return total;
    }

    [[nodiscard]] double accumulatedMs() const noexcept {
        double total = 0.0;
        for (const auto& entry : buckets) total += entry.accumulatedMs;
        return total;
    }

    [[nodiscard]] double averageMs() const noexcept {
        const auto count = sampleCount();
        return count == 0 ? 0.0 : accumulatedMs() / static_cast<double>(count);
    }

    [[nodiscard]] bool empty() const noexcept { return sampleCount() == 0; }
};

// Metal completion handlers may run concurrently on arbitrary scheduler
// threads while drawFrame() drains the current one-second reporting window.
// One mutex guards both record() and the copy-and-reset in drain(), giving
// every accepted sample a single linearization point: it belongs to exactly
// one snapshot, either immediately before or immediately after a drain.
class GpuTimingAccumulator {
public:
    GpuTimingAccumulator() = default;
    GpuTimingAccumulator(const GpuTimingAccumulator&) = delete;
    GpuTimingAccumulator& operator=(const GpuTimingAccumulator&) = delete;

    // Match the renderer's timing contract: a completed command buffer must
    // report a finite, positive duration below the one-second sanity ceiling.
    // Keeping this predicate beside record() prevents other producers from
    // accidentally admitting values that would poison a reporting window.
    [[nodiscard]] static bool isValidDurationMs(double durationMs) noexcept {
        return std::isfinite(durationMs) && durationMs > 0.0 &&
               durationMs < 1000.0;
    }

    [[nodiscard]] bool record(GpuTimingFrameClass frameClass,
                              double durationMs) noexcept {
        const auto index = static_cast<std::size_t>(frameClass);
        if (index >= kGpuTimingFrameClassCount ||
            !isValidDurationMs(durationMs)) {
            return false;
        }

        std::lock_guard<std::mutex> lock(m_mutex);
        auto& bucket = m_buckets[index];
        bucket.accumulatedMs += durationMs;
        ++bucket.samples;
        return true;
    }

    // Atomically snapshots and clears the active window. Concurrent record()
    // calls cannot observe or modify a half-reset bucket set.
    [[nodiscard]] GpuTimingSnapshot drain() noexcept {
        std::lock_guard<std::mutex> lock(m_mutex);
        GpuTimingSnapshot result;
        result.buckets = m_buckets;
        m_buckets = {};
        return result;
    }

private:
    std::mutex m_mutex;
    std::array<GpuTimingBucketSnapshot, kGpuTimingFrameClassCount> m_buckets{};
};

} // namespace Metal
