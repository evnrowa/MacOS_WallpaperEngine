#include "EffectOptimizationTypes.h"

namespace SceneRuntime::EffectOptimization {

std::string_view toString(EffectVariant value) noexcept {
    switch (value) {
        case EffectVariant::Baseline: return "baseline";
        case EffectVariant::FrameUniformLift: return "frame_uniform_lift";
        case EffectVariant::IdentityBypass: return "identity_bypass";
        case EffectVariant::FramebufferFetch: return "framebuffer_fetch";
        case EffectVariant::Fused: return "fused";
        case EffectVariant::Sparse: return "sparse";
        case EffectVariant::TileLocal: return "tile_local";
    }
    return "baseline";
}

std::optional<EffectVariant> parseEffectVariant(std::string_view value) noexcept {
    if (value == "baseline") return EffectVariant::Baseline;
    if (value == "frame_uniform_lift") return EffectVariant::FrameUniformLift;
    if (value == "identity_bypass") return EffectVariant::IdentityBypass;
    if (value == "framebuffer_fetch") return EffectVariant::FramebufferFetch;
    if (value == "fused") return EffectVariant::Fused;
    if (value == "sparse") return EffectVariant::Sparse;
    if (value == "tile_local") return EffectVariant::TileLocal;
    return std::nullopt;
}

std::string_view toString(PromotionStatus value) noexcept {
    switch (value) {
        case PromotionStatus::Discovered: return "discovered";
        case PromotionStatus::Proposed: return "proposed";
        case PromotionStatus::ValidatedLocal: return "validated_local";
        case PromotionStatus::Experimental: return "experimental";
        case PromotionStatus::Canary: return "canary";
        case PromotionStatus::Approved: return "approved";
        case PromotionStatus::Default: return "default";
        case PromotionStatus::Rejected: return "rejected";
    }
    return "rejected";
}

std::optional<PromotionStatus> parsePromotionStatus(std::string_view value) noexcept {
    if (value == "discovered") return PromotionStatus::Discovered;
    if (value == "proposed") return PromotionStatus::Proposed;
    if (value == "validated_local") return PromotionStatus::ValidatedLocal;
    if (value == "experimental") return PromotionStatus::Experimental;
    if (value == "canary") return PromotionStatus::Canary;
    if (value == "approved") return PromotionStatus::Approved;
    if (value == "default") return PromotionStatus::Default;
    if (value == "rejected") return PromotionStatus::Rejected;
    return std::nullopt;
}

bool isLegalPromotionTransition(
    PromotionStatus from,
    PromotionStatus to) noexcept {
    if (from == to) return true;
    if (from == PromotionStatus::Rejected) return false;
    if (to == PromotionStatus::Rejected) return true;
    switch (from) {
        case PromotionStatus::Discovered:
            return to == PromotionStatus::Proposed;
        case PromotionStatus::Proposed:
            return to == PromotionStatus::ValidatedLocal;
        case PromotionStatus::ValidatedLocal:
            return to == PromotionStatus::Experimental;
        case PromotionStatus::Experimental:
            return to == PromotionStatus::Canary;
        case PromotionStatus::Canary:
            return to == PromotionStatus::Approved;
        case PromotionStatus::Approved:
            return to == PromotionStatus::Default;
        case PromotionStatus::Default:
        case PromotionStatus::Rejected:
            return false;
    }
    return false;
}

bool promotionStatusAllowsExplicitExecution(PromotionStatus value) noexcept {
    switch (value) {
        case PromotionStatus::Experimental:
        case PromotionStatus::Canary:
        case PromotionStatus::Approved:
        case PromotionStatus::Default:
            return true;
        case PromotionStatus::Discovered:
        case PromotionStatus::Proposed:
        case PromotionStatus::ValidatedLocal:
        case PromotionStatus::Rejected:
            return false;
    }
    return false;
}

std::string_view toString(FallbackReason value) noexcept {
    switch (value) {
        case FallbackReason::None: return "none";
        case FallbackReason::ExactKeySelected: return "exact_key_selected";
        case FallbackReason::RegistryMissing: return "registry_missing";
        case FallbackReason::RegistrySchemaUnknown: return "registry_schema_unknown";
        case FallbackReason::RegistryInvalid: return "registry_invalid";
        case FallbackReason::RegistryHashMismatch: return "registry_hash_mismatch";
        case FallbackReason::RequestInvalid: return "request_invalid";
        case FallbackReason::KeyMiss: return "key_miss";
        case FallbackReason::CandidateNotApproved: return "candidate_not_approved";
        case FallbackReason::CandidateDefaultOff: return "candidate_default_off";
        case FallbackReason::SourceHashMismatch: return "source_hash_mismatch";
        case FallbackReason::IncludeClosureMismatch: return "include_closure_mismatch";
        case FallbackReason::RuntimeKeyMismatch: return "runtime_key_mismatch";
        case FallbackReason::CompileFailure: return "compile_failure";
        case FallbackReason::ValidationFailure: return "validation_failure";
        case FallbackReason::LoweringPreconditionFailed: return "lowering_precondition_failed";
        case FallbackReason::LoweringOutputInvalid: return "lowering_output_invalid";
        case FallbackReason::CacheMiss: return "cache_miss";
        case FallbackReason::CacheCorrupt: return "cache_corrupt";
        case FallbackReason::CacheIoFailure: return "cache_io_failure";
        case FallbackReason::PipelineFailure: return "pipeline_failure";
        case FallbackReason::ResourceLimit: return "resource_limit";
        case FallbackReason::ExplicitlyDisabled: return "explicitly_disabled";
    }
    return "request_invalid";
}

}  // namespace SceneRuntime::EffectOptimization
