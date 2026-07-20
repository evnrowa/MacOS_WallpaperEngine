#include "PuppetEffectDependencyPlan.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <limits>
#include <optional>
#include <string_view>

#include "SceneObject.h"

namespace SceneRuntime {
namespace {

std::string lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

std::string shaderBase(const std::string& value) {
    const size_t slash = value.find_last_of("/\\");
    return lowercase(slash == std::string::npos ? value : value.substr(slash + 1));
}

bool maskPath(const std::string& value) {
    const std::string lower = lowercase(value);
    return lower.starts_with("masks/") || lower.find("_mask") != std::string::npos;
}

PuppetEffectPixelRect rectUnion(const PuppetEffectPixelRect& left,
                                const PuppetEffectPixelRect& right) {
    if (left.empty()) return right;
    if (right.empty()) return left;
    return {
        .minX = std::min(left.minX, right.minX),
        .minY = std::min(left.minY, right.minY),
        .maxX = std::max(left.maxX, right.maxX),
        .maxY = std::max(left.maxY, right.maxY),
    };
}

PuppetEffectPixelRect rectIntersection(const PuppetEffectPixelRect& left,
                                       const PuppetEffectPixelRect& right) {
    PuppetEffectPixelRect result{
        .minX = std::max(left.minX, right.minX),
        .minY = std::max(left.minY, right.minY),
        .maxX = std::min(left.maxX, right.maxX),
        .maxY = std::min(left.maxY, right.maxY),
    };
    return result.empty() ? PuppetEffectPixelRect{} : result;
}

PuppetEffectPixelRect expand(const PuppetEffectPixelRect& input,
                             uint32_t x,
                             uint32_t y,
                             uint32_t width,
                             uint32_t height) {
    if (input.empty()) return {};
    return {
        .minX = static_cast<int32_t>(std::max<int64_t>(
            0, static_cast<int64_t>(input.minX) - x)),
        .minY = static_cast<int32_t>(std::max<int64_t>(
            0, static_cast<int64_t>(input.minY) - y)),
        .maxX = static_cast<int32_t>(std::min<int64_t>(
            width, static_cast<int64_t>(input.maxX) + x)),
        .maxY = static_cast<int32_t>(std::min<int64_t>(
            height, static_cast<int64_t>(input.maxY) + y)),
    };
}

std::optional<PuppetEffectPixelRect> logicalMaskRect(
    const StaticMaskSupport& support,
    uint32_t logicalWidth,
    uint32_t logicalHeight) {
    if (!support.valid) return std::nullopt;
    if (support.empty) return PuppetEffectPixelRect{};
    if (support.contentWidth == 0 || support.contentHeight == 0) {
        return std::nullopt;
    }
    const double sx = static_cast<double>(logicalWidth) / support.contentWidth;
    const double sy = static_cast<double>(logicalHeight) / support.contentHeight;
    const auto clampX = [&](double value) {
        return static_cast<int32_t>(std::clamp(
            value, 0.0, static_cast<double>(logicalWidth)));
    };
    const auto clampY = [&](double value) {
        return static_cast<int32_t>(std::clamp(
            value, 0.0, static_cast<double>(logicalHeight)));
    };
    PuppetEffectPixelRect result{
        .minX = clampX(std::floor(support.minX * sx)),
        .minY = clampY(std::floor(support.minY * sy)),
        .maxX = clampX(std::ceil(support.maxX * sx)),
        .maxY = clampY(std::ceil(support.maxY * sy)),
    };
    if (result.empty()) return std::nullopt;
    return result;
}

bool stageKeyMatches(const PuppetEffectDependencyStage& stage,
                     const ScenePass& pass,
                     size_t passIndex) {
    if (pass.effectInstanceId) {
        return stage.effectInstanceId == *pass.effectInstanceId;
    }
    return stage.effectInstanceId == -static_cast<int>(passIndex) - 2;
}

uint32_t ceilGuard(double value) {
    if (!std::isfinite(value) || value < 0.0 ||
        value > std::numeric_limits<uint32_t>::max()) {
        return std::numeric_limits<uint32_t>::max();
    }
    return static_cast<uint32_t>(std::ceil(value - 1.0e-9));
}

}  // namespace

const char* puppetEffectDependencyReasonName(
    PuppetEffectDependencyReason value) noexcept {
    switch (value) {
        case PuppetEffectDependencyReason::None: return "none";
        case PuppetEffectDependencyReason::InvalidTopologyPlan: return "invalid-topology-plan";
        case PuppetEffectDependencyReason::ReachUnsupported: return "reach-unsupported";
        case PuppetEffectDependencyReason::MaskSupportUnavailable: return "mask-support-unavailable";
        case PuppetEffectDependencyReason::InvalidMaskMapping: return "invalid-mask-mapping";
        case PuppetEffectDependencyReason::FootprintOverflow: return "footprint-overflow";
    }
    return "unknown";
}

PuppetEffectDependencyPlan buildPuppetEffectDependencyPlan(
    const SceneObject& object,
    const PuppetEffectDomainPlan& topologyPlan,
    const EffectChainSampleReach& reach,
    WallpaperEngine::Assets::AssetLocator& assets) {
    PuppetEffectDependencyPlan plan;
    plan.logicalWidth = topologyPlan.logicalWidth;
    plan.logicalHeight = topologyPlan.logicalHeight;
    const auto fail = [&](PuppetEffectDependencyReason reason, std::string detail) {
        plan.supported = false;
        plan.reason = reason;
        plan.detail = std::move(detail);
        return plan;
    };
    if (!topologyPlan.valid || topologyPlan.islands.empty()) {
        return fail(PuppetEffectDependencyReason::InvalidTopologyPlan,
                    "valid topology plan required");
    }
    if (!reach.supported || reach.passes.size() != object.effectPasses.size()) {
        return fail(PuppetEffectDependencyReason::ReachUnsupported,
                    reach.detail.empty() ? "sample reach unsupported" : reach.detail);
    }

    // Effect-instance ids are the authored semantic grouping boundary. This
    // keeps shine's downsample/cast/blur/combine branch together while ordinary
    // one-pass shake/wave/pulse effects remain separate stages.
    for (size_t passIndex = 0; passIndex < object.effectPasses.size(); ++passIndex) {
        const auto& pass = object.effectPasses[passIndex];
        const auto& passReach = reach.passes[passIndex];
        if (!passReach.active || pass.type == PassType::Swap) continue;
        if (plan.stages.empty() ||
            !stageKeyMatches(plan.stages.back(), pass, passIndex)) {
            PuppetEffectDependencyStage stage;
            stage.effectInstanceId = pass.effectInstanceId
                                         ? *pass.effectInstanceId
                                         : -static_cast<int>(passIndex) - 2;
            stage.effectName = pass.effectName.value_or(std::string{});
            plan.stages.push_back(std::move(stage));
        }
        auto& stage = plan.stages.back();
        stage.passIndices.push_back(passIndex);
        stage.primaryReachX += passReach.logicalReachX;
        stage.primaryReachY += passReach.logicalReachY;
        stage.serialSamplerGuardX += passReach.samplerGuardX;
        stage.serialSamplerGuardY += passReach.samplerGuardY;
        stage.branchExpandsSupport = stage.branchExpandsSupport ||
            passReach.reachClass == EffectSampleReachClass::Multirate ||
            passReach.usesNamedTarget;

        std::optional<PuppetEffectPixelRect> passMaskUnion;
        std::optional<PuppetEffectPixelRect> shakeFlow;
        std::optional<PuppetEffectPixelRect> shakeOpacity;
        const bool shake = shaderBase(pass.shaderName) == "shake";
        for (const auto& binding : pass.textures) {
            const std::string name = !binding.name.empty()
                                         ? binding.name
                                         : binding.fallbackName;
            if (name.empty() || !maskPath(name)) continue;
            const bool flow = shake && binding.index == 1;
            stage.localizedByMask = true;
            StaticMaskSupport proof = analyzeStaticMaskSupport(
                name,
                flow ? StaticMaskSupportMode::FlowDeviation
                     : StaticMaskSupportMode::NonZero,
                assets);
            stage.maskProofs.push_back(proof);
            if (!proof.valid) {
                return fail(PuppetEffectDependencyReason::MaskSupportUnavailable,
                            "pass " + std::to_string(passIndex) + " mask " +
                                name + ": " + proof.detail);
            }
            const auto logical = logicalMaskRect(
                proof, plan.logicalWidth, plan.logicalHeight);
            if (!logical && !proof.empty) {
                return fail(PuppetEffectDependencyReason::InvalidMaskMapping,
                            "mask support cannot map to logical domain");
            }
            if (proof.empty) continue;
            if (flow) {
                shakeFlow = shakeFlow ? rectUnion(*shakeFlow, *logical) : *logical;
            } else if (shake && binding.index == 3) {
                shakeOpacity = shakeOpacity
                                   ? rectUnion(*shakeOpacity, *logical)
                                   : *logical;
            } else {
                passMaskUnion = passMaskUnion
                                    ? rectUnion(*passMaskUnion, *logical)
                                    : *logical;
            }
        }
        if (shakeFlow) {
            PuppetEffectPixelRect influence = *shakeFlow;
            if (shakeOpacity) {
                influence = rectIntersection(influence, *shakeOpacity);
            }
            if (!influence.empty()) {
                passMaskUnion = passMaskUnion
                                    ? rectUnion(*passMaskUnion, influence)
                                    : influence;
            }
        }
        if (passReach.usesMask && !passMaskUnion && !shakeFlow &&
            stage.maskProofs.empty()) {
            return fail(PuppetEffectDependencyReason::MaskSupportUnavailable,
                        "pass " + std::to_string(passIndex) +
                            " declares MASK but has no auditable static binding");
        }
        if (passMaskUnion) {
            stage.logicalMaskSupport = rectUnion(
                stage.logicalMaskSupport, *passMaskUnion);
        }
    }

    for (auto& stage : plan.stages) {
        stage.emptyMaskSupport =
            stage.localizedByMask && stage.logicalMaskSupport.empty();
        if (!stage.localizedByMask || stage.emptyMaskSupport) continue;
        uint32_t spreadX = 0;
        uint32_t spreadY = 0;
        if (stage.branchExpandsSupport && stage.passIndices.size() > 1) {
            spreadX = ceilGuard(stage.primaryReachX + stage.serialSamplerGuardX);
            spreadY = ceilGuard(stage.primaryReachY + stage.serialSamplerGuardY);
        }
        stage.logicalInfluenceSupport = expand(
            stage.logicalMaskSupport, spreadX, spreadY,
            plan.logicalWidth, plan.logicalHeight);
    }

    plan.islands.reserve(topologyPlan.islands.size());
    for (const auto& topologyIsland : topologyPlan.islands) {
        PuppetIslandDependencyFootprint island;
        island.islandIndex = topologyIsland.islandIndex;
        island.logicalCore = topologyIsland.logicalCore;
        island.sourceFootprint = topologyIsland.logicalCore;
        uint32_t chainSamplerGuardX = 0;
        uint32_t chainSamplerGuardY = 0;
        for (const auto& passReach : reach.passes) {
            if (!passReach.active) continue;
            chainSamplerGuardX = std::max(chainSamplerGuardX,
                                          passReach.samplerGuardX);
            chainSamplerGuardY = std::max(chainSamplerGuardY,
                                          passReach.samplerGuardY);
        }
        for (size_t reverse = plan.stages.size(); reverse > 0; --reverse) {
            const uint32_t stageIndex = static_cast<uint32_t>(reverse - 1);
            const auto& stage = plan.stages[stageIndex];
            if (stage.serialSamplerGuardX == std::numeric_limits<uint32_t>::max() ||
                stage.serialSamplerGuardY == std::numeric_limits<uint32_t>::max()) {
                return fail(PuppetEffectDependencyReason::FootprintOverflow,
                            "serial sampler guard overflow");
            }
            PuppetEffectPixelRect next = island.sourceFootprint;
            const uint32_t reachX = ceilGuard(stage.primaryReachX);
            const uint32_t reachY = ceilGuard(stage.primaryReachY);
            const uint32_t localGuardX =
                (reachX > 0 || stage.branchExpandsSupport)
                    ? stage.serialSamplerGuardX
                    : 0;
            const uint32_t localGuardY =
                (reachY > 0 || stage.branchExpandsSupport)
                    ? stage.serialSamplerGuardY
                    : 0;
            if (reachX == std::numeric_limits<uint32_t>::max() ||
                reachY == std::numeric_limits<uint32_t>::max()) {
                return fail(PuppetEffectDependencyReason::FootprintOverflow,
                            "primary reach overflow");
            }
            if (stage.branchExpandsSupport && stage.passIndices.size() > 1) {
                // Explicit-target multirate branches (shine/bloom style) do
                // not widen the main image-chain source footprint. Their
                // seed/influence rectangle is a separate named-output domain;
                // the final combine reads the main chain pointwise and the
                // auxiliary branch through independent storage transforms.
                const auto affected = rectIntersection(
                    next, stage.logicalInfluenceSupport.empty()
                              ? stage.logicalMaskSupport
                              : stage.logicalInfluenceSupport);
                if (!affected.empty()) {
                    island.intersectedStageIndices.push_back(stageIndex);
                }
            } else if (!stage.localizedByMask) {
                next = expand(next, reachX + localGuardX,
                              reachY + localGuardY,
                              plan.logicalWidth, plan.logicalHeight);
                island.intersectedStageIndices.push_back(stageIndex);
            } else if (!stage.emptyMaskSupport) {
                const auto affected = rectIntersection(
                    next, stage.logicalInfluenceSupport.empty()
                              ? stage.logicalMaskSupport
                              : stage.logicalInfluenceSupport);
                if (!affected.empty()) {
                    next = rectUnion(
                        next,
                        expand(affected, reachX + localGuardX,
                               reachY + localGuardY,
                               plan.logicalWidth, plan.logicalHeight));
                    island.intersectedStageIndices.push_back(stageIndex);
                }
            }
            island.sourceFootprint = next;
        }
        // Aligned pointwise passes do not compound a full texel of reach per
        // pass. One maximum bilinear gutter isolates the entire serial chain;
        // displaced/multirate branches already include their local tap guards.
        island.sourceFootprint = expand(
            island.sourceFootprint,
            chainSamplerGuardX,
            chainSamplerGuardY,
            plan.logicalWidth,
            plan.logicalHeight);
        std::reverse(island.intersectedStageIndices.begin(),
                     island.intersectedStageIndices.end());
        plan.islands.push_back(std::move(island));
    }

    plan.supported = true;
    plan.reason = PuppetEffectDependencyReason::None;
    plan.detail = "reverse stage propagation with exact static mask support";
    return plan;
}

}  // namespace SceneRuntime
