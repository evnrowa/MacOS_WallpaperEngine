#pragma once

#include <cstdint>

namespace SceneRuntime {

// Pure admission gate for replacing the full-atlas material prime plus N
// footprint blits with one packed material draw.  Runtime still performs its
// own resource/pipeline validation before publishing the private atlas.
enum class PuppetEffectDirectSourceReason : uint8_t {
    None = 0,
    RouteDisabled,
    DirectEmissionDisabled,
    PlanUnavailable,
    UnsupportedPuppetRoute,
    MaterialPassCount,
    MaterialShader,
    MaterialDataflow,
    SourcePlacement,
    SourceUnavailable,
    DestinationUnavailable,
    ClipDependency,
    DeferredFinalDependency,
    MotionDependency,
    SubrectDependency,
};

struct PuppetEffectDirectSourceFacts {
    bool routeEnabled = false;
    bool directEmissionEnabled = false;
    bool planAvailable = false;
    bool textureSpaceFinalRoute = false;
    bool finalSkinning = false;
    bool exactlyOneMaterialPass = false;
    bool supportedMaterialShader = false;
    bool materialDataflowPrimaryOnly = false;
    bool identitySourcePlacement = false;
    bool sourceAvailable = false;
    bool destinationAvailable = false;
    bool hasClipPasses = false;
    bool hasDeferredFinalPass = false;
    bool hasMotionOutput = false;
    bool usesSubrectCanvas = false;
};

struct PuppetEffectDirectSourceDecision {
    bool allowed = false;
    PuppetEffectDirectSourceReason reason =
        PuppetEffectDirectSourceReason::RouteDisabled;
};

[[nodiscard]] inline PuppetEffectDirectSourceDecision
decidePuppetEffectDirectSource(
    const PuppetEffectDirectSourceFacts& facts) noexcept {
    const auto reject = [](PuppetEffectDirectSourceReason reason) {
        return PuppetEffectDirectSourceDecision{false, reason};
    };
    if (!facts.routeEnabled) {
        return reject(PuppetEffectDirectSourceReason::RouteDisabled);
    }
    if (!facts.directEmissionEnabled) {
        return reject(PuppetEffectDirectSourceReason::DirectEmissionDisabled);
    }
    if (!facts.planAvailable) {
        return reject(PuppetEffectDirectSourceReason::PlanUnavailable);
    }
    if (!facts.textureSpaceFinalRoute || !facts.finalSkinning) {
        return reject(PuppetEffectDirectSourceReason::UnsupportedPuppetRoute);
    }
    if (!facts.exactlyOneMaterialPass) {
        return reject(PuppetEffectDirectSourceReason::MaterialPassCount);
    }
    if (!facts.supportedMaterialShader) {
        return reject(PuppetEffectDirectSourceReason::MaterialShader);
    }
    if (!facts.materialDataflowPrimaryOnly) {
        return reject(PuppetEffectDirectSourceReason::MaterialDataflow);
    }
    if (!facts.identitySourcePlacement) {
        return reject(PuppetEffectDirectSourceReason::SourcePlacement);
    }
    if (!facts.sourceAvailable) {
        return reject(PuppetEffectDirectSourceReason::SourceUnavailable);
    }
    if (!facts.destinationAvailable) {
        return reject(PuppetEffectDirectSourceReason::DestinationUnavailable);
    }
    if (facts.hasClipPasses) {
        return reject(PuppetEffectDirectSourceReason::ClipDependency);
    }
    if (facts.hasDeferredFinalPass) {
        return reject(PuppetEffectDirectSourceReason::DeferredFinalDependency);
    }
    if (facts.hasMotionOutput) {
        return reject(PuppetEffectDirectSourceReason::MotionDependency);
    }
    if (facts.usesSubrectCanvas) {
        return reject(PuppetEffectDirectSourceReason::SubrectDependency);
    }
    return {true, PuppetEffectDirectSourceReason::None};
}

[[nodiscard]] inline const char* puppetEffectDirectSourceReasonName(
    PuppetEffectDirectSourceReason reason) noexcept {
    switch (reason) {
        case PuppetEffectDirectSourceReason::None: return "none";
        case PuppetEffectDirectSourceReason::RouteDisabled: return "route_disabled";
        case PuppetEffectDirectSourceReason::DirectEmissionDisabled:
            return "direct_emission_disabled";
        case PuppetEffectDirectSourceReason::PlanUnavailable: return "plan_unavailable";
        case PuppetEffectDirectSourceReason::UnsupportedPuppetRoute:
            return "unsupported_puppet_route";
        case PuppetEffectDirectSourceReason::MaterialPassCount:
            return "material_pass_count";
        case PuppetEffectDirectSourceReason::MaterialShader: return "material_shader";
        case PuppetEffectDirectSourceReason::MaterialDataflow:
            return "material_dataflow";
        case PuppetEffectDirectSourceReason::SourcePlacement:
            return "source_placement";
        case PuppetEffectDirectSourceReason::SourceUnavailable:
            return "source_unavailable";
        case PuppetEffectDirectSourceReason::DestinationUnavailable:
            return "destination_unavailable";
        case PuppetEffectDirectSourceReason::ClipDependency:
            return "clip_dependency";
        case PuppetEffectDirectSourceReason::DeferredFinalDependency:
            return "deferred_final_dependency";
        case PuppetEffectDirectSourceReason::MotionDependency:
            return "motion_dependency";
        case PuppetEffectDirectSourceReason::SubrectDependency:
            return "subrect_dependency";
    }
    return "unknown";
}

}  // namespace SceneRuntime
