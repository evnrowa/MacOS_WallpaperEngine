// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <charconv>
#include <cstddef>
#include <limits>
#include <optional>
#include <string_view>
#include <system_error>

namespace Metal {

enum class MemoryPressureLevel {
    Normal,
    Warning,
    Critical,
};

namespace Detail {

constexpr std::size_t kMiB = 1024u * 1024u;
constexpr std::size_t kDefaultTransientTextureBudgetBytes = 128u * kMiB;
// Keep one aligned 4K BGRA ping pair (measured 64.75 MiB) inside the elevated
// working set. A 64 MiB limit causes one large allocation every visible frame.
constexpr std::size_t kDefaultTransientTextureWarningBudgetBytes = 96u * kMiB;
constexpr std::size_t kDefaultTransientTextureCountLimit = 32u;

struct TransientTextureRetentionBudgets {
    std::size_t normalBytes = kDefaultTransientTextureBudgetBytes;
    std::size_t warningBytes = kDefaultTransientTextureWarningBudgetBytes;
    std::size_t maxCount = kDefaultTransientTextureCountLimit;
};

struct TransientTextureRetentionLimits {
    std::size_t maxBytes = 0;
    std::size_t maxCount = 0;
};

struct TransientTextureTrimDecision {
    std::size_t beforeCount = 0;
    std::size_t beforeBytes = 0;
    std::size_t releasedCount = 0;
    std::size_t releasedBytes = 0;
    std::size_t retainedCount = 0;
    std::size_t retainedBytes = 0;
};

constexpr std::size_t saturatingAdd(std::size_t lhs, std::size_t rhs) {
    return rhs > std::numeric_limits<std::size_t>::max() - lhs
        ? std::numeric_limits<std::size_t>::max()
        : lhs + rhs;
}

inline std::optional<std::size_t> parseWholeMiB(std::string_view value) {
    if (value.empty()) return std::nullopt;
    unsigned long long parsed = 0;
    const char* begin = value.data();
    const char* end = begin + value.size();
    const auto result = std::from_chars(begin, end, parsed, 10);
    if (result.ec != std::errc{} || result.ptr != end) return std::nullopt;
    if (parsed > std::numeric_limits<std::size_t>::max() / kMiB) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(parsed) * kMiB;
}

constexpr TransientTextureRetentionBudgets sanitizeBudgets(
    TransientTextureRetentionBudgets budgets) {
    if (budgets.warningBytes > budgets.normalBytes) {
        budgets.warningBytes = budgets.normalBytes;
    }
    return budgets;
}

constexpr TransientTextureRetentionLimits transientTextureLimits(
    TransientTextureRetentionBudgets budgets,
    MemoryPressureLevel pressure,
    bool surfaceSuspended) {
    budgets = sanitizeBudgets(budgets);
    if (surfaceSuspended) {
        return {};
    }
    return {
        (pressure == MemoryPressureLevel::Warning ||
         pressure == MemoryPressureLevel::Critical)
            ? budgets.warningBytes
            : budgets.normalBytes,
        budgets.maxCount,
    };
}

constexpr bool exceedsTransientTextureLimits(
    std::size_t count,
    std::size_t bytes,
    TransientTextureRetentionLimits limits) {
    return count > limits.maxCount || bytes > limits.maxBytes;
}

// The cache is ordered oldest -> newest. Return the oldest prefix that must
// be released while preserving the newest compatible textures within both
// the count and real-allocation byte limits.
template <typename Iterator, typename ByteSize>
TransientTextureTrimDecision decideTransientTextureTrim(
    Iterator first,
    Iterator last,
    std::size_t currentBytes,
    TransientTextureRetentionLimits limits,
    ByteSize byteSize) {
    TransientTextureTrimDecision result;
    result.beforeCount = static_cast<std::size_t>(last - first);
    result.beforeBytes = currentBytes;
    result.retainedCount = result.beforeCount;
    result.retainedBytes = currentBytes;

    while (first != last &&
           exceedsTransientTextureLimits(
               result.retainedCount, result.retainedBytes, limits)) {
        const std::size_t bytes = byteSize(*first);
        result.releasedBytes = saturatingAdd(result.releasedBytes, bytes);
        result.retainedBytes = bytes > result.retainedBytes
            ? 0
            : result.retainedBytes - bytes;
        ++result.releasedCount;
        --result.retainedCount;
        ++first;
    }
    return result;
}

}  // namespace Detail
}  // namespace Metal
