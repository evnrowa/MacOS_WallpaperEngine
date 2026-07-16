// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Metal {

struct SignpostCpuSample {
    double wallMs = 0.0;
    double cpuMs = 0.0;
};

struct SignpostCpuScopeSnapshot {
    double totalWallMs = 0.0;
    double totalCpuMs = 0.0;
    std::uint64_t count = 0;
    std::vector<SignpostCpuSample> percentileSamples;

    [[nodiscard]] bool internallyConsistent(std::size_t capacity) const noexcept {
        return percentileSamples.size() <= capacity &&
               percentileSamples.size() <= count;
    }
};

struct SignpostCpuSnapshot {
    std::uint64_t epoch = 0;
    std::uint64_t droppedAcrossReset = 0;
    std::size_t sampleCapacity = 0;
    std::unordered_map<std::string, SignpostCpuScopeSnapshot> scopes;

    [[nodiscard]] bool internallyConsistent() const noexcept {
        for (const auto& [name, scope] : scopes) {
            (void)name;
            if (!scope.internallyConsistent(sampleCapacity)) return false;
        }
        return true;
    }
};

// Thread-safe CPU profiling accumulator with two explicit contracts:
//
//  1. A record is accepted only when its begin token still belongs to the
//     current reset epoch. A scope spanning reset is discarded as a whole.
//  2. Count and sums cover every accepted record, while percentile storage is
//     bounded per scope and uses a paired wall/CPU Algorithm-R reservoir.
//
// Keeping wall and CPU in one sample preserves their correlation and prevents
// independently sampled percentile populations from describing different
// calls. A fixed seed derived from scope name and epoch keeps tests and local
// A/B profiling reproducible.
class SignpostCpuAccumulator {
public:
    struct Token {
        std::uint64_t epoch = 0;
    };

    explicit SignpostCpuAccumulator(std::size_t sampleCapacity = 4096)
        : m_sampleCapacity(std::max<std::size_t>(1, sampleCapacity)) {}

    SignpostCpuAccumulator(const SignpostCpuAccumulator&) = delete;
    SignpostCpuAccumulator& operator=(const SignpostCpuAccumulator&) = delete;

    [[nodiscard]] Token beginToken() const noexcept {
        return Token{m_epoch.load(std::memory_order_acquire)};
    }

    // Returns false when reset occurred after beginToken() was acquired. The
    // complete interval is then omitted instead of leaking pre-reset time into
    // the new profiling window.
    [[nodiscard]] bool record(std::string_view name,
                              Token token,
                              double wallMs,
                              double cpuMs) {
        std::lock_guard<std::mutex> lock(m_mutex);
        const std::uint64_t currentEpoch =
            m_epoch.load(std::memory_order_acquire);
        if (token.epoch != currentEpoch) {
            ++m_droppedAcrossReset;
            return false;
        }

        auto [it, inserted] = m_scopes.try_emplace(std::string(name));
        ScopeState& scope = it->second;
        if (inserted) {
            scope.rngState = seedForScope(name, currentEpoch);
            scope.samples.reserve(std::min<std::size_t>(m_sampleCapacity, 64));
        }

        scope.totalWallMs += wallMs;
        scope.totalCpuMs += cpuMs;
        ++scope.count;

        const SignpostCpuSample sample{wallMs, cpuMs};
        if (scope.samples.size() < m_sampleCapacity) {
            if (scope.samples.size() == scope.samples.capacity()) {
                const std::size_t doubled = scope.samples.capacity() == 0
                    ? 1
                    : scope.samples.capacity() * 2;
                scope.samples.reserve(std::min(m_sampleCapacity, doubled));
            }
            scope.samples.push_back(sample);
            return true;
        }

        // Algorithm R: for the nth accepted sample, replace one of the first
        // n positions uniformly; only positions inside the fixed reservoir are
        // materialized.
        const std::uint64_t slot = randomBelow(scope.rngState, scope.count);
        if (slot < m_sampleCapacity) {
            scope.samples[static_cast<std::size_t>(slot)] = sample;
        }
        return true;
    }

    void reset() {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_epoch.fetch_add(1, std::memory_order_release);
        m_scopes.clear();
        m_droppedAcrossReset = 0;
    }

    [[nodiscard]] SignpostCpuSnapshot snapshot() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        SignpostCpuSnapshot result;
        result.epoch = m_epoch.load(std::memory_order_acquire);
        result.droppedAcrossReset = m_droppedAcrossReset;
        result.sampleCapacity = m_sampleCapacity;
        result.scopes.reserve(m_scopes.size());
        for (const auto& [name, state] : m_scopes) {
            SignpostCpuScopeSnapshot scope;
            scope.totalWallMs = state.totalWallMs;
            scope.totalCpuMs = state.totalCpuMs;
            scope.count = state.count;
            scope.percentileSamples = state.samples;
            result.scopes.emplace(name, std::move(scope));
        }
        return result;
    }

    [[nodiscard]] std::size_t sampleCapacity() const noexcept {
        return m_sampleCapacity;
    }

    [[nodiscard]] static double percentileFromSorted(
        const std::vector<double>& sortedSamples,
        double percentile) noexcept {
        if (sortedSamples.empty()) return 0.0;
        if (!std::isfinite(percentile)) return 0.0;
        const double clamped = std::clamp(percentile, 0.0, 1.0);
        if (clamped <= 0.0) return sortedSamples.front();
        const std::size_t index = std::min(
            sortedSamples.size() - 1,
            static_cast<std::size_t>(
                std::ceil(clamped * static_cast<double>(sortedSamples.size()))) - 1);
        return sortedSamples[index];
    }

private:
    struct ScopeState {
        double totalWallMs = 0.0;
        double totalCpuMs = 0.0;
        std::uint64_t count = 0;
        std::uint64_t rngState = 0;
        std::vector<SignpostCpuSample> samples;
    };

    [[nodiscard]] static std::uint64_t nextRandom(std::uint64_t& state) noexcept {
        state += UINT64_C(0x9e3779b97f4a7c15);
        std::uint64_t value = state;
        value = (value ^ (value >> 30U)) * UINT64_C(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27U)) * UINT64_C(0x94d049bb133111eb);
        return value ^ (value >> 31U);
    }

    [[nodiscard]] static std::uint64_t randomBelow(
        std::uint64_t& state,
        std::uint64_t bound) noexcept {
        // Reject the incomplete low tail so modulo maps an exact multiple of
        // the 2^64 source values to every destination slot.
        const std::uint64_t threshold =
            (std::uint64_t{0} - bound) % bound;
        std::uint64_t value = 0;
        do {
            value = nextRandom(state);
        } while (value < threshold);
        return value % bound;
    }

    [[nodiscard]] static std::uint64_t seedForScope(
        std::string_view name,
        std::uint64_t epoch) noexcept {
        std::uint64_t hash = UINT64_C(1469598103934665603);
        for (const char ch : name) {
            hash ^= static_cast<std::uint64_t>(
                static_cast<unsigned char>(ch));
            hash *= UINT64_C(1099511628211);
        }
        hash ^= epoch + UINT64_C(0x9e3779b97f4a7c15);
        if (hash == 0) hash = UINT64_C(0x6a09e667f3bcc909);
        return hash;
    }

    const std::size_t m_sampleCapacity;
    mutable std::mutex m_mutex;
    std::atomic<std::uint64_t> m_epoch{0};
    std::uint64_t m_droppedAcrossReset = 0;
    std::unordered_map<std::string, ScopeState> m_scopes;
};

} // namespace Metal
