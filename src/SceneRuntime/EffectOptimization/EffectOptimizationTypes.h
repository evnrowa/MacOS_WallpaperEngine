#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace SceneRuntime::EffectOptimization {

inline constexpr std::string_view kEffectCandidateRegistrySchema =
    "scene_macos.effect-candidate-registry.v1";
inline constexpr int kEffectCandidateRegistryVersion = 1;
inline constexpr std::string_view kEffectSourceHashAlgorithm =
    "sha256(file-bytes)";
inline constexpr std::string_view kEffectSourceClosureSchema =
    "scene_macos.effect-source-closure.v1";

enum class EffectVariant {
    Baseline,
    FrameUniformLift,
    IdentityBypass,
    FramebufferFetch,
    Fused,
    Sparse,
    TileLocal,
};

std::string_view toString(EffectVariant value) noexcept;
std::optional<EffectVariant> parseEffectVariant(std::string_view value) noexcept;

enum class PromotionStatus {
    Discovered,
    Proposed,
    ValidatedLocal,
    Experimental,
    Canary,
    Approved,
    Default,
    Rejected,
};

std::string_view toString(PromotionStatus value) noexcept;
std::optional<PromotionStatus> parsePromotionStatus(std::string_view value) noexcept;

// Promotion is a checked-in evidence state machine, never a runtime learning
// mechanism. Idempotent transitions are accepted so validation tools can be
// rerun; otherwise a candidate advances one state at a time, or any live state
// may be closed as rejected. Rejected is terminal.
bool isLegalPromotionTransition(
    PromotionStatus from,
    PromotionStatus to) noexcept;

// Explicit execution is restricted to states that have crossed the local
// deterministic-validation gate. Default execution is stricter and requires
// both PromotionStatus::Default and enabledByDefault=true in the registry.
bool promotionStatusAllowsExplicitExecution(PromotionStatus value) noexcept;

enum class FallbackReason {
    None,
    ExactKeySelected,
    RegistryMissing,
    RegistrySchemaUnknown,
    RegistryInvalid,
    RegistryHashMismatch,
    RequestInvalid,
    KeyMiss,
    CandidateNotApproved,
    CandidateDefaultOff,
    SourceHashMismatch,
    IncludeClosureMismatch,
    RuntimeKeyMismatch,
    CompileFailure,
    ValidationFailure,
    LoweringPreconditionFailed,
    LoweringOutputInvalid,
    CacheMiss,
    CacheCorrupt,
    CacheIoFailure,
    PipelineFailure,
    ResourceLimit,
    ExplicitlyDisabled,
};

std::string_view toString(FallbackReason value) noexcept;

struct EffectCandidateKey {
    std::string shaderSourceHash;
    std::string comboPropertyClass;
    std::string inputFormat;
    std::string outputFormat;
    std::string extentBucket;
    std::string gpuFamily;
    std::string osCompilerClass;

    bool operator==(const EffectCandidateKey&) const = default;
};

struct EffectActivation {
    std::string environment;
    std::string value;

    bool operator==(const EffectActivation&) const = default;
};

struct EffectEvidenceRef {
    std::string kind;
    std::string path;
    std::string sha256;
};

struct EffectSourceRef {
    std::string kind;
    std::string path;
    std::string sha256;
    std::string representedSourceHash;
};

struct EffectCandidateValue {
    EffectVariant variant = EffectVariant::Baseline;
    PromotionStatus promotionStatus = PromotionStatus::Experimental;
    bool enabledByDefault = false;
    std::string qualityGateVersion;
    std::string rollbackId;
    EffectActivation activation;
    std::vector<EffectEvidenceRef> evidence;
    std::vector<EffectSourceRef> sourcePaths;
};

struct EffectCandidate {
    std::string id;
    EffectCandidateKey key;
    EffectCandidateValue value;
};

struct EffectRejection {
    std::string id;
    std::string reason;
    std::vector<EffectEvidenceRef> evidence;
};

struct EffectCandidateRegistry {
    std::string schema;
    int version = 0;
    EffectVariant defaultVariant = EffectVariant::Baseline;
    std::string cacheNamespace;
    std::string sourceHashAlgorithm;
    std::string registrySha256;
    bool referencedFilesValidated = false;
    std::vector<EffectCandidate> candidates;
    std::vector<EffectRejection> rejections;
};

struct EffectOptimizationRequest {
    EffectCandidateKey key;
    bool compileSucceeded = true;
    bool validationMatched = true;
    bool allowExperimental = false;
};

struct EffectOptimizationDecision {
    EffectVariant variant = EffectVariant::Baseline;
    FallbackReason reason = FallbackReason::RequestInvalid;
    std::string candidateId;
    std::string registrySha256;
    std::string cacheKey;
    std::string rollbackId;
    std::optional<EffectActivation> activation;

    [[nodiscard]] bool selected() const noexcept {
        return variant != EffectVariant::Baseline &&
               reason == FallbackReason::ExactKeySelected;
    }
};

}  // namespace SceneRuntime::EffectOptimization
