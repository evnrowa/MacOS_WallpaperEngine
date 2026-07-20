#include "PuppetEffectRuntimePlan.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

#include <nlohmann/json.hpp>

#include "EffectOptimization/EffectSourceIdentity.h"
#include "PuppetAnimationController.h"
#include "SceneObject.h"
#include "SceneRuntime.h"

namespace SceneRuntime {
namespace {

using Json = nlohmann::json;

uint64_t scaledArea(uint64_t area, double scaleX, double scaleY) {
    const long double value = static_cast<long double>(area) *
                              std::max(0.0, scaleX) *
                              std::max(0.0, scaleY);
    if (!std::isfinite(static_cast<double>(value)) ||
        value >= static_cast<long double>(std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(std::ceil(value));
}

double ratio(uint64_t numerator, uint64_t denominator) {
    return denominator == 0
               ? 0.0
               : static_cast<double>(numerator) /
                     static_cast<double>(denominator);
}

std::optional<uint32_t> groupForIsland(
    const PuppetEffectDomainPlan& plan,
    uint32_t islandIndex) {
    for (const auto& group : plan.groups) {
        if (std::find(group.islandIndices.begin(), group.islandIndices.end(),
                      islandIndex) != group.islandIndices.end()) {
            return group.groupIndex;
        }
    }
    return std::nullopt;
}

std::string identityFor(const PuppetEffectRuntimePlan& plan) {
    Json root = {
        {"schema", "scene_macos.puppet-effect-runtime-plan.v2"},
        {"abi", plan.abiVersion},
        {"logicalExtent", {plan.logicalWidth, plan.logicalHeight}},
        {"mesh",
         {
             {"islands", plan.topology.islands.size()},
             {"runs", plan.topology.orderedRuns.size()},
             {"degenerate", plan.topology.degenerateTriangleCount},
         }},
        {"passes", Json::array()},
        {"passDomains", Json::array()},
        {"groups", Json::array()},
        {"masks", Json::array()},
    };
    for (const auto& pass : plan.reach.passes) {
        root["passes"].push_back({
            {"index", pass.passIndex},
            {"active", pass.active},
            {"class", effectSampleReachClassName(pass.reachClass)},
            {"closure", pass.sourceClosureSha256},
            {"scale", {pass.targetScaleX, pass.targetScaleY}},
            {"reach", {pass.logicalReachX, pass.logicalReachY}},
            {"guard", {pass.samplerGuardX, pass.samplerGuardY}},
        });
    }
    for (const auto& domain : plan.passDomains) {
        root["passDomains"].push_back({
            {"index", domain.passIndex},
            {"kind", puppetEffectPassDomainKindName(domain.kind)},
            {"dependencyStage", domain.dependencyStageIndex
                 ? Json(*domain.dependencyStageIndex)
                 : Json(nullptr)},
            {"logicalRect",
             {domain.logicalRect.minX, domain.logicalRect.minY,
              domain.logicalRect.maxX, domain.logicalRect.maxY}},
            {"groups", domain.groupIndices},
            {"scale", {domain.targetScaleX, domain.targetScaleY}},
            {"pixels", {domain.fullPixels, domain.compactPixels}},
        });
    }
    for (const auto& group : plan.compact.groups) {
        root["groups"].push_back({
            {"id", group.groupIndex},
            {"islands", group.islandIndices},
            {"source",
             {group.sourceFootprint.minX, group.sourceFootprint.minY,
              group.sourceFootprint.maxX, group.sourceFootprint.maxY}},
            {"storage",
             {group.storageRect.minX, group.storageRect.minY,
              group.storageRect.maxX, group.storageRect.maxY}},
        });
    }
    for (const auto& stage : plan.dependency.stages) {
        for (const auto& mask : stage.maskProofs) {
            root["masks"].push_back({
                {"logical", mask.logicalName},
                {"sha256", mask.sourceSha256},
                {"support", {mask.minX, mask.minY, mask.maxX, mask.maxY}},
            });
        }
    }
    root["runToGroup"] = plan.orderedRunToGroup;
    return EffectOptimization::sha256Bytes(root.dump());
}

}  // namespace

const char* puppetEffectRuntimePlanReasonName(
    PuppetEffectRuntimePlanReason value) noexcept {
    switch (value) {
        case PuppetEffectRuntimePlanReason::None: return "none";
        case PuppetEffectRuntimePlanReason::NotPuppet: return "not_puppet";
        case PuppetEffectRuntimePlanReason::InvalidExtent: return "invalid_extent";
        case PuppetEffectRuntimePlanReason::InvalidMesh: return "invalid_mesh";
        case PuppetEffectRuntimePlanReason::SingleFullComponent: return "single_full_component";
        case PuppetEffectRuntimePlanReason::SampleReachUnsupported: return "sample_reach_unknown";
        case PuppetEffectRuntimePlanReason::DependencyUnsupported: return "dependency_unknown";
        case PuppetEffectRuntimePlanReason::NamedTargetDependency: return "named_target_dependency";
        case PuppetEffectRuntimePlanReason::PackingFailed: return "packing_failed";
        case PuppetEffectRuntimePlanReason::FullAreaTooSmall: return "full_area_too_small";
        case PuppetEffectRuntimePlanReason::TooFewPasses: return "too_few_passes";
        case PuppetEffectRuntimePlanReason::PackedRatioTooHigh: return "packed_ratio_too_high";
        case PuppetEffectRuntimePlanReason::PixelPassRoiTooLow: return "pixel_pass_roi_too_low";
        case PuppetEffectRuntimePlanReason::PropertyBoundExceeded: return "property_bound_exceeded";
        case PuppetEffectRuntimePlanReason::PlanIdentityMismatch: return "plan_identity_mismatch";
    }
    return "unknown";
}

const char* puppetEffectPassDomainKindName(
    PuppetEffectPassDomainKind value) noexcept {
    switch (value) {
        case PuppetEffectPassDomainKind::Inactive: return "inactive";
        case PuppetEffectPassDomainKind::Swap: return "swap";
        case PuppetEffectPassDomainKind::MainGroups: return "main-groups";
        case PuppetEffectPassDomainKind::AuxiliaryBranch: return "auxiliary-branch";
    }
    return "unknown";
}

std::shared_ptr<const PuppetEffectRuntimePlan> buildPuppetEffectRuntimePlan(
    const SceneObject& object,
    const SceneRuntime& scene,
    WallpaperEngine::Assets::AssetLocator& assets) {
    auto mutablePlan = std::make_shared<PuppetEffectRuntimePlan>();
    auto& plan = *mutablePlan;
    const auto reject = [&](PuppetEffectRuntimePlanReason reason,
                            std::string detail) {
        plan.analyzed = true;
        plan.admitted = false;
        plan.reason = reason;
        plan.detail = std::move(detail);
        plan.planIdentitySha256 = identityFor(plan);
        return std::shared_ptr<const PuppetEffectRuntimePlan>(mutablePlan);
    };

    if (!object.puppetController || !object.puppetController->isValid()) {
        return reject(PuppetEffectRuntimePlanReason::NotPuppet,
                      "parsed Puppet controller unavailable");
    }
    if (!std::isfinite(object.size.x) || !std::isfinite(object.size.y) ||
        object.size.x <= 0.0f || object.size.y <= 0.0f) {
        return reject(PuppetEffectRuntimePlanReason::InvalidExtent,
                      "positive finite authored object extent required");
    }
    plan.logicalWidth = static_cast<uint32_t>(std::lround(object.size.x));
    plan.logicalHeight = static_cast<uint32_t>(std::lround(object.size.y));
    const auto& mesh = object.puppetController->getPuppetMesh();
    plan.topology = buildPuppetEffectDomainPlan(
        mesh, plan.logicalWidth, plan.logicalHeight);
    if (!plan.topology.valid) {
        return reject(PuppetEffectRuntimePlanReason::InvalidMesh,
                      plan.topology.detail);
    }
    if (plan.topology.islands.size() < 2) {
        return reject(PuppetEffectRuntimePlanReason::SingleFullComponent,
                      "fewer than two geometry islands");
    }

    plan.reach = analyzeEffectChainSampleReach(
        object, scene, assets, plan.logicalWidth, plan.logicalHeight);
    if (!plan.reach.supported) {
        return reject(PuppetEffectRuntimePlanReason::SampleReachUnsupported,
                      plan.reach.detail);
    }
    plan.dependency = buildPuppetEffectDependencyPlan(
        object, plan.topology, plan.reach, assets);
    if (!plan.dependency.supported) {
        return reject(PuppetEffectRuntimePlanReason::DependencyUnsupported,
                      plan.dependency.detail);
    }
    std::vector<PuppetEffectPixelRect> footprints;
    footprints.reserve(plan.dependency.islands.size());
    for (const auto& island : plan.dependency.islands) {
        footprints.push_back(island.sourceFootprint);
    }
    plan.compact = repackPuppetEffectDomainPlan(plan.topology, footprints);
    if (!plan.compact.valid) {
        return reject(PuppetEffectRuntimePlanReason::PackingFailed,
                      plan.compact.detail);
    }

    plan.orderedRunToGroup.assign(
        plan.compact.orderedRuns.size(), std::numeric_limits<uint32_t>::max());
    for (const auto& group : plan.compact.groups) {
        for (const uint32_t runIndex : group.orderedRunIndices) {
            if (runIndex >= plan.orderedRunToGroup.size()) {
                return reject(PuppetEffectRuntimePlanReason::InvalidMesh,
                              "group references invalid ordered run");
            }
            plan.orderedRunToGroup[runIndex] = group.groupIndex;
        }
    }
    if (std::find(plan.orderedRunToGroup.begin(),
                  plan.orderedRunToGroup.end(),
                  std::numeric_limits<uint32_t>::max()) !=
        plan.orderedRunToGroup.end()) {
        return reject(PuppetEffectRuntimePlanReason::InvalidMesh,
                      "ordered run has no compact group");
    }

    plan.passDomains.reserve(object.effectPasses.size());
    for (size_t passIndex = 0; passIndex < object.effectPasses.size(); ++passIndex) {
        const ScenePass& pass = object.effectPasses[passIndex];
        const auto& reach = plan.reach.passes.at(passIndex);
        PuppetEffectPassDomain domain;
        domain.passIndex = passIndex;
        domain.targetScaleX = reach.targetScaleX;
        domain.targetScaleY = reach.targetScaleY;
        if (!reach.active) {
            domain.kind = PuppetEffectPassDomainKind::Inactive;
        } else if (pass.type == PassType::Swap) {
            domain.kind = PuppetEffectPassDomainKind::Swap;
        } else {
            domain.kind = PuppetEffectPassDomainKind::MainGroups;
            domain.fullPixels = scaledArea(
                plan.topology.fullArea, reach.targetScaleX, reach.targetScaleY);
            domain.compactPixels = scaledArea(
                plan.compact.groupedFootprintArea,
                reach.targetScaleX, reach.targetScaleY);
            for (uint32_t stageIndex = 0;
                 stageIndex < plan.dependency.stages.size(); ++stageIndex) {
                const auto& stage = plan.dependency.stages[stageIndex];
                const auto found = std::find(
                    stage.passIndices.begin(), stage.passIndices.end(), passIndex);
                if (found == stage.passIndices.end()) continue;
                domain.dependencyStageIndex = stageIndex;
                if (stage.branchExpandsSupport && stage.passIndices.size() > 1 &&
                    passIndex != stage.passIndices.back()) {
                    domain.kind = PuppetEffectPassDomainKind::AuxiliaryBranch;
                    domain.logicalRect = stage.logicalInfluenceSupport.empty()
                                             ? stage.logicalMaskSupport
                                             : stage.logicalInfluenceSupport;
                    std::set<uint32_t> branchGroups;
                    for (const auto& island : plan.dependency.islands) {
                        if (std::find(island.intersectedStageIndices.begin(),
                                      island.intersectedStageIndices.end(),
                                      stageIndex) ==
                            island.intersectedStageIndices.end()) {
                            continue;
                        }
                        if (const auto group = groupForIsland(
                                plan.compact, island.islandIndex)) {
                            branchGroups.insert(*group);
                        }
                    }
                    domain.groupIndices.assign(
                        branchGroups.begin(), branchGroups.end());
                    if (domain.logicalRect.empty() ||
                        domain.groupIndices.empty()) {
                        plan.passDomains.push_back(std::move(domain));
                        return reject(
                            PuppetEffectRuntimePlanReason::NamedTargetDependency,
                            "auxiliary branch has no dependency-safe compact group");
                    }
                    domain.compactPixels = scaledArea(
                        domain.logicalRect.area(),
                        reach.targetScaleX, reach.targetScaleY);
                }
                break;
            }
            if (domain.kind == PuppetEffectPassDomainKind::MainGroups) {
                domain.groupIndices.reserve(plan.compact.groups.size());
                for (const auto& group : plan.compact.groups) {
                    domain.groupIndices.push_back(group.groupIndex);
                }
            }
            ++plan.activeDrawPassCount;
            plan.fullPixelPasses += domain.fullPixels;
            plan.compactPixelPasses += domain.compactPixels;
        }
        plan.passDomains.push_back(std::move(domain));
    }
    plan.savedPixelPasses =
        plan.fullPixelPasses > plan.compactPixelPasses
            ? plan.fullPixelPasses - plan.compactPixelPasses
            : 0;

    if (plan.topology.fullArea < 1'000'000) {
        return reject(PuppetEffectRuntimePlanReason::FullAreaTooSmall,
                      "authored target is below 1 MP");
    }
    if (plan.activeDrawPassCount < 4) {
        return reject(PuppetEffectRuntimePlanReason::TooFewPasses,
                      "fewer than four active effect draws");
    }
    if (ratio(plan.topology.packedArea, plan.topology.fullArea) >
            kPuppetEffectMaxPackedRatio ||
        ratio(plan.compact.packedArea, plan.compact.fullArea) >
            kPuppetEffectMaxPackedRatio) {
        return reject(PuppetEffectRuntimePlanReason::PackedRatioTooHigh,
                      "topology or dependency packed ratio exceeds 0.65");
    }
    if (plan.savedPixelPasses < kPuppetEffectMinSavedPixelPasses) {
        return reject(PuppetEffectRuntimePlanReason::PixelPassRoiTooLow,
                      "analytical savings are below 20 MP-pass");
    }

    plan.analyzed = true;
    plan.admitted = true;
    plan.reason = PuppetEffectRuntimePlanReason::None;
    plan.detail = "immutable load-boundary plan admitted";
    plan.planIdentitySha256 = identityFor(plan);
    return std::shared_ptr<const PuppetEffectRuntimePlan>(mutablePlan);
}

PuppetEffectRuntimeValidation validatePuppetEffectRuntimePlan(
    const PuppetEffectRuntimePlan& plan,
    const SceneObject& object) {
    if (!plan.analyzed || !plan.admitted ||
        plan.planIdentitySha256.size() != 64 ||
        plan.passDomains.size() != object.effectPasses.size()) {
        return {.allowed = false,
                .reason = PuppetEffectRuntimePlanReason::PlanIdentityMismatch,
                .detail = "missing, rejected, or structurally mismatched plan"};
    }
    if (!object.puppetController || !object.puppetController->isValid()) {
        return {.allowed = false,
                .reason = PuppetEffectRuntimePlanReason::PlanIdentityMismatch,
                .detail = "Puppet controller changed after publication"};
    }
    for (size_t passIndex = 0; passIndex < plan.reach.passes.size(); ++passIndex) {
        const auto& proof = plan.reach.passes[passIndex];
        if (passIndex >= object.effectPasses.size()) break;
        const auto& pass = object.effectPasses[passIndex];
        for (const auto& bound : proof.constantBounds) {
            if (!bound.proven) continue;
            const auto current = effectConstantCurrentValue(pass, bound.key);
            if (current.empty() || bound.minimum.empty() || bound.maximum.empty()) {
                return {.allowed = false,
                        .reason = PuppetEffectRuntimePlanReason::PropertyBoundExceeded,
                        .detail = "missing current value for " + bound.key};
            }
            for (size_t component = 0; component < current.size(); ++component) {
                const size_t index = std::min(component, bound.minimum.size() - 1);
                const double value = current[component];
                if (!std::isfinite(value) ||
                    value < bound.minimum[index] - 1.0e-9 ||
                    value > bound.maximum[index] + 1.0e-9) {
                    return {.allowed = false,
                            .reason = PuppetEffectRuntimePlanReason::PropertyBoundExceeded,
                            .detail = "runtime value left admitted bound for " + bound.key};
                }
            }
        }
    }
    return {.allowed = true,
            .reason = PuppetEffectRuntimePlanReason::None,
            .detail = "plan identity and runtime property bounds valid"};
}

}  // namespace SceneRuntime
