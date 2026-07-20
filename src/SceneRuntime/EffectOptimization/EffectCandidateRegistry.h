#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "EffectOptimizationTypes.h"

namespace SceneRuntime::EffectOptimization {

struct RegistryValidationOptions {
    std::filesystem::path repositoryRoot;
    bool validateReferencedFiles = true;
};

struct EffectCandidateRegistryLoadResult {
    std::optional<EffectCandidateRegistry> registry;
    FallbackReason reason = FallbackReason::RegistryInvalid;
    std::string detail;

    [[nodiscard]] explicit operator bool() const noexcept {
        return registry.has_value();
    }
};

[[nodiscard]] EffectCandidateRegistryLoadResult loadEffectCandidateRegistry(
    std::string_view registryBytes,
    const RegistryValidationOptions& options);

[[nodiscard]] EffectCandidateRegistryLoadResult loadEffectCandidateRegistryFile(
    const std::filesystem::path& registryPath,
    const RegistryValidationOptions& options);

[[nodiscard]] EffectOptimizationDecision resolveEffectCandidate(
    const EffectCandidateRegistry& registry,
    const EffectOptimizationRequest& request);

}  // namespace SceneRuntime::EffectOptimization
