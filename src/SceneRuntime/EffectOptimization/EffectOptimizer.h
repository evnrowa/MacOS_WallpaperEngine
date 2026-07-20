#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "DerivedEffectVariantCache.h"
#include "EffectCandidateRegistry.h"
#include "FrameUniformLiftLowering.h"

namespace SceneRuntime::EffectOptimization {

inline constexpr std::string_view kEffectOptimizationPlanSchema =
    "scene_macos.effect-optimization-plan.v1";
inline constexpr std::string_view kEffectOptimizationDiagnosticsSchema =
    "scene_macos.effect-optimization-diagnostics.v1";
inline constexpr std::string_view kEffectOptimizationSessionSchema =
    "scene_macos.effect-optimization-session.v1";
inline constexpr std::string_view kEffectOptimizationShaderCompilerAbi =
    "glslang-spirv-cross-metal-pso-v1";

enum class ActivationPreference {
    Inherit,
    Enable,
    Disable,
};

std::string_view toString(ActivationPreference value) noexcept;

struct EffectOptimizerActivationInputs {
    // Process-level kill/force switch. Accepted values are parsed by the
    // product boundary; this value object is already normalized.
    ActivationPreference environment = ActivationPreference::Inherit;
    // Product/UI setting. Any explicit Disable wins over every enable source.
    ActivationPreference productSetting = ActivationPreference::Inherit;
    // Value of the candidate-declared activation environment, if present.
    std::optional<std::string> candidateEnvironmentValue;
};

struct EffectOptimizerRuntimeKey {
    std::string inputFormat;
    std::string outputFormat;
    std::string logicalExtentBucket;
    std::string physicalExtentBucket;
    std::string gpuFamily;
    std::string osCompilerClass;
    std::string shaderCompilerAbi =
        std::string(kEffectOptimizationShaderCompilerAbi);
    std::string colorDomain = "linear-render-target-current";
    std::string alphaDomain = "renderer-premultiplied-current";
};

struct EffectOptimizerConfiguration {
    std::filesystem::path registryPath;
    RegistryValidationOptions registryValidation;
    DerivedCacheConfig cache;
    std::filesystem::path diagnosticsPath;
};

struct EffectOptimizerRequest {
    FrameUniformLiftRequest lowering;
    EffectOptimizerRuntimeKey runtime;
    EffectOptimizerActivationInputs activation;
};

struct EffectOptimizationPayload {
    std::string logicalPath;
    std::string bytes;
    std::string sha256;

    bool operator==(const EffectOptimizationPayload&) const = default;
};

struct EffectOptimizationPlan {
    std::string schema = std::string(kEffectOptimizationPlanSchema);
    EffectVariant variant = EffectVariant::Baseline;
    FallbackReason reason = FallbackReason::RequestInvalid;
    std::string detail;
    std::string candidateId;
    std::string registrySha256;
    std::string sourceClosureHash;
    std::string derivedCacheKey;
    std::string planIdentity;
    std::string rollbackId;
    std::string passPlanJson;
    std::string cacheResolution;
    bool committed = false;
    std::vector<EffectOptimizationPayload> payloads;

    [[nodiscard]] bool selected() const noexcept {
        return variant != EffectVariant::Baseline &&
               reason == FallbackReason::ExactKeySelected;
    }
};

struct PreparedEffectOptimization {
    EffectOptimizationPlan plan;
    std::optional<DerivedEffectVariantIdentity> cacheIdentity;
    bool cacheHit = false;

    [[nodiscard]] bool selected() const noexcept {
        return plan.selected();
    }
};

struct EffectOptimizationValidationResult {
    bool shaderCompileSucceeded = true;
    bool pipelineCreationSucceeded = true;
    bool resourceAllocationSucceeded = true;
    bool sceneStillCurrent = true;
    std::string detail;
};

struct EffectOptimizerFailureInjection {
    DerivedCacheFailureInjection cache;
    bool forceLoweringFailure = false;
};

class EffectOptimizationDiagnostics final {
  public:
    explicit EffectOptimizationDiagnostics(std::filesystem::path path);

    // Best-effort local diagnostics. Failure never changes the selected plan.
    void record(const EffectOptimizationPlan& plan, std::string_view phase) noexcept;
    [[nodiscard]] const std::filesystem::path& path() const noexcept {
        return path_;
    }

  private:
    std::filesystem::path path_;
};

class EffectOptimizer final {
  public:
    explicit EffectOptimizer(EffectOptimizerConfiguration configuration);

    [[nodiscard]] PreparedEffectOptimization prepare(
        const EffectOptimizerRequest& request,
        const EffectOptimizerFailureInjection& injection = {});

    // This is the only transition that can publish a committed candidate plan.
    // Any failed gate returns a complete immutable baseline plan instead.
    [[nodiscard]] std::shared_ptr<const EffectOptimizationPlan> finalize(
        const PreparedEffectOptimization& prepared,
        const EffectOptimizationValidationResult& validation);

    [[nodiscard]] const EffectOptimizerConfiguration& configuration() const noexcept {
        return configuration_;
    }

  private:
    [[nodiscard]] EffectOptimizationPlan baseline(
        FallbackReason reason,
        std::string detail,
        std::string candidateId = {},
        std::string registrySha256 = {}) const;

    EffectOptimizerConfiguration configuration_;
    EffectOptimizationDiagnostics diagnostics_;
};

// Stable JSON used by diagnostics, tests, handoff artifacts and release dumps.
[[nodiscard]] std::string effectOptimizationPlanJson(
    const EffectOptimizationPlan& plan);

// Constructs a complete immutable baseline decision for failures that occur
// before EffectOptimizer::prepare can form a lowering request (for example,
// source-scene scan or candidate-load failure).
[[nodiscard]] std::shared_ptr<const EffectOptimizationPlan>
makeCommittedBaselineEffectOptimizationPlan(
    FallbackReason reason,
    std::string detail,
    std::string candidateId = {},
    std::string registrySha256 = {});

}  // namespace SceneRuntime::EffectOptimization
