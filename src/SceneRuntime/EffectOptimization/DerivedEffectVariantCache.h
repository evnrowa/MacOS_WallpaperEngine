#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "EffectSourceIdentity.h"

namespace SceneRuntime::EffectOptimization {

inline constexpr std::string_view kDerivedEffectVariantSchema =
    "scene_macos.derived-effect-variant.v1";
inline constexpr std::string_view kDerivedEffectCacheIdentitySchema =
    "scene_macos.effect-optimizer-cache-identity.v1";
inline constexpr std::string_view kEffectOptimizerKeySchema =
    "scene_macos.effect-candidate-key.v1";

struct DerivedEffectVariantIdentity {
    std::string optimizerKeySchema;
    std::string cacheNamespace;
    std::string registrySha256;
    std::string candidateId;
    std::string candidateRecipeVersion;
    EffectSourceIdentity sourceIdentity;
    std::string comboPropertyClass;
    std::string inputFormat;
    std::string outputFormat;
    std::string colorDomain;
    std::string alphaDomain;
    std::string logicalExtentBucket;
    std::string physicalExtentBucket;
    std::string gpuFamily;
    std::string osCompilerClass;
    std::string loweringAbi;
    std::string shaderCompilerAbi;
    std::string qualityGateVersion;

};

struct DerivedEffectPayload {
    std::string logicalPath;
    std::string bytes;

    bool operator==(const DerivedEffectPayload&) const = default;
};

struct DerivedEffectBuildOutput {
    std::vector<DerivedEffectPayload> files;
    std::string passPlanJson;
};

struct DerivedEffectVariant {
    DerivedEffectVariantIdentity identity;
    std::string cacheKey;
    std::string manifestSha256;
    std::string passPlanJson;
    std::vector<DerivedEffectPayload> files;
    std::filesystem::path entryPath;
};

enum class DerivedCacheResolutionKind {
    Hit,
    Published,
    Rebuilt,
    Fallback,
};

std::string_view toString(DerivedCacheResolutionKind value) noexcept;

enum class DerivedCacheCrashStage {
    None,
    AfterTemporaryDirectory,
    AfterPayloadFiles,
    AfterManifest,
    AfterCompleteMarker,
    BeforeAtomicRename,
};

struct DerivedCacheFailureInjection {
    bool denyWrites = false;
    std::optional<uint64_t> failAfterBytes;
    DerivedCacheCrashStage crashStage = DerivedCacheCrashStage::None;
};

struct DerivedCacheLimits {
    uint64_t maxEntryBytes = 32ULL * 1024ULL * 1024ULL;
    uint64_t maxTotalBytes = 256ULL * 1024ULL * 1024ULL;
    uint64_t maxFileBytes = 16ULL * 1024ULL * 1024ULL;
    uint64_t minFreeBytes = 16ULL * 1024ULL * 1024ULL;
    size_t maxFiles = 128;
    size_t maxEntries = 256;
};

struct DerivedCacheConfig {
    std::filesystem::path root;
    std::string cacheNamespace;
    std::string managedNamespacePrefix = "effect-optimizer-";
    DerivedCacheLimits limits;
    std::chrono::milliseconds lockTimeout{5000};
};

struct DerivedCacheResolution {
    std::optional<DerivedEffectVariant> variant;
    DerivedCacheResolutionKind kind = DerivedCacheResolutionKind::Fallback;
    FallbackReason reason = FallbackReason::CacheMiss;
    std::string detail;
    bool buildAttempted = false;
    bool corruptEntryObserved = false;

    [[nodiscard]] explicit operator bool() const noexcept {
        return variant.has_value();
    }
};

struct DerivedCacheCounters {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t publishes = 0;
    uint64_t rebuilds = 0;
    uint64_t corruptEntries = 0;
    uint64_t fallbacks = 0;
    uint64_t lockTimeouts = 0;
    uint64_t prunedEntries = 0;
    uint64_t prunedBytes = 0;
    uint64_t cleanupFailures = 0;
};

using DerivedEffectBuilder = std::function<std::optional<DerivedEffectBuildOutput>(
    std::string* error)>;

[[nodiscard]] std::string canonicalDerivedEffectIdentityJson(
    const DerivedEffectVariantIdentity& identity);
[[nodiscard]] std::string derivedEffectVariantCacheKey(
    const DerivedEffectVariantIdentity& identity);

class DerivedEffectVariantCache {
  public:
    explicit DerivedEffectVariantCache(DerivedCacheConfig config);

    DerivedEffectVariantCache(const DerivedEffectVariantCache&) = delete;
    DerivedEffectVariantCache& operator=(const DerivedEffectVariantCache&) = delete;

    [[nodiscard]] DerivedCacheResolution lookup(
        const DerivedEffectVariantIdentity& identity);

    [[nodiscard]] DerivedCacheResolution resolve(
        const DerivedEffectVariantIdentity& identity,
        const DerivedEffectBuilder& builder,
        const DerivedCacheFailureInjection& injection = {});

    [[nodiscard]] bool prune(std::string* error = nullptr);
    [[nodiscard]] bool cleanupOldNamespaces(std::string* error = nullptr);
    [[nodiscard]] bool cleanupStaleTemporaryEntries(
        std::chrono::seconds minimumAge,
        std::string* error = nullptr);

    [[nodiscard]] DerivedCacheCounters counters() const noexcept;
    [[nodiscard]] std::string countersJson() const;
    [[nodiscard]] const DerivedCacheConfig& config() const noexcept {
        return config_;
    }

  private:
    struct AtomicCounters {
        std::atomic<uint64_t> hits{0};
        std::atomic<uint64_t> misses{0};
        std::atomic<uint64_t> publishes{0};
        std::atomic<uint64_t> rebuilds{0};
        std::atomic<uint64_t> corruptEntries{0};
        std::atomic<uint64_t> fallbacks{0};
        std::atomic<uint64_t> lockTimeouts{0};
        std::atomic<uint64_t> prunedEntries{0};
        std::atomic<uint64_t> prunedBytes{0};
        std::atomic<uint64_t> cleanupFailures{0};
    };

    DerivedCacheConfig config_;
    mutable std::mutex operationMutex_;
    AtomicCounters counters_;
};

}  // namespace SceneRuntime::EffectOptimization
