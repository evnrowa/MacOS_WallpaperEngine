#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "EffectOptimizationTypes.h"

namespace SceneRuntime::EffectOptimization {

struct EffectIncludeSource {
    std::string logicalPath;
    std::string bytes;
};

struct EffectIncludeIdentity {
    std::string logicalPath;
    std::string sha256;
};

struct EffectSourceIdentity {
    std::string schema;
    std::string primarySourceHash;
    std::vector<EffectIncludeIdentity> orderedIncludes;
    std::string closureHash;
};

struct EffectSourceIdentityResult {
    std::optional<EffectSourceIdentity> identity;
    std::string error;

    [[nodiscard]] explicit operator bool() const noexcept {
        return identity.has_value();
    }
};

[[nodiscard]] std::string sha256Bytes(std::string_view bytes);
[[nodiscard]] std::optional<std::string> sha256File(
    const std::filesystem::path& path,
    std::string* error = nullptr);
[[nodiscard]] bool isLowercaseSha256(std::string_view value) noexcept;
[[nodiscard]] bool isSafeRelativeAssetPath(std::string_view value) noexcept;

[[nodiscard]] EffectSourceIdentityResult buildEffectSourceIdentity(
    std::string_view primarySourceBytes,
    const std::vector<EffectIncludeSource>& orderedIncludes);

[[nodiscard]] std::string canonicalCandidateKeyJson(
    const EffectCandidateKey& key);
[[nodiscard]] std::string candidateKeyDigest(
    const EffectCandidateKey& key);

}  // namespace SceneRuntime::EffectOptimization
